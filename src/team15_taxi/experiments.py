"""Team 15 第四步：特征构建、模型比较、消融实验与误差分组。

研究问题：在同一 2024 年 11—12 月测试样本上比较季节性基线、线性回归、
随机森林与梯度提升；拆解滞后与滚动特征增量，并按高峰、周末和区域需求分组。
敏感性分析包括一小时缺口、Poisson 损失与随机种子；每张结果表均记录生成函数。

输入必须是通过独立校验的区域—小时面板；时间分割、节假日和指标统一复用
``evaluation`` 模块，避免成员间使用不同口径。
"""
import argparse
import json
import platform
import time as clock
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

from . import evaluation as base

SEED = 2024
EXTRA_SEEDS = (2025, 2026)
Z, T, Y = 'LocationID', 'pickup_hour', 'pickup_count'
CALENDAR = ['hour', 'dow', 'weekend', 'holiday']   # month excluded: test months unseen in training
PERIODIC = ['lag_24', 'lag_168']
ROLLS = ['roll_mean_24', 'roll_std_24', 'roll_mean_168']
GAP_ROLLS = ['roll_mean_24_g', 'roll_std_24_g', 'roll_mean_168_g']
BASELINES = ['naive_1h', 'naive_2h', 'naive_24h', 'naive_168h']
SEASONAL = ['naive_24h', 'naive_168h']
NEAR_ZERO = 0.1            # train mean pickups/hour below this: listed as near-zero zone
STABLE_SHARE = 0.5         # stable: every full week improves and worst week >= half the overall reduction
GRIDS = {
    'rf': [dict(min_samples_leaf=a, max_features=b) for a, b in product([5, 20], [0.33, 0.66])],
    'gbdt': [dict(learning_rate=a, max_leaf_nodes=b) for a, b in product([0.05, 0.1], [31, 127])],
}
QUICK_GRIDS = {'rf': [dict(min_samples_leaf=10, max_features=0.5)],
               'gbdt': [dict(learning_rate=0.1, max_leaf_nodes=31)]}


# 所有模型只读取第二步构建并由第三步验证的面板，避免旧桥接逻辑改变零值/DST口径。

# ---------- features ----------

def build_features(df, usable):
    """只用目标时点以前的信息构造日历、滞后及滚动特征；缺失覆盖和 DST 标签保持为缺失。

    The panel is a complete, sorted zone x wall-clock grid, so shifting by k rows within a
    zone gives the value k wall-clock hours earlier. Unusable source hours (missing data,
    the two DST labels) stay NaN and are never read as zero. The *_g rolling features and
    lag_2 leave a one-hour gap, for the case where the last hour is not yet complete.
    """
    t = df[T]
    df['hour'] = t.dt.hour
    df['dow'] = t.dt.day_of_week
    df['weekend'] = (df.dow >= 5).astype('int8')
    df['holiday'] = t.dt.date.isin(base.holiday_dates()).astype('int8')
    wide = df.assign(v=df[Y].where(usable)).pivot(index=T, columns=Z, values='v')
    feats = {f'lag_{k}': wide.shift(k) for k in (1, 2, 24, 168)}
    for gap, sfx in ((1, ''), (2, '_g')):
        past = wide.shift(gap)
        feats[f'roll_mean_24{sfx}'] = past.rolling(24, min_periods=20).mean()
        feats[f'roll_std_24{sfx}'] = past.rolling(24, min_periods=20).std()
        feats[f'roll_mean_168{sfx}'] = past.rolling(168, min_periods=150).mean()
    for name, w in feats.items():
        s = w.stack(future_stack=True).rename(name)
        df = df.drop(columns=name, errors='ignore').merge(
            s.reset_index(), on=[T, Z], how='left', validate='one_to_one')
    return df.sort_values([Z, T]).reset_index(drop=True)


def zone_dummies(df, zones):
    cols = [f'zone_{z}' for z in zones]
    d = pd.DataFrame((df[Z].to_numpy()[:, None] == np.asarray(zones)[None, :]).astype('int8'),
                     columns=cols, index=df.index)
    return pd.concat([df, d], axis=1), cols


def config_columns(zone_cols):
    f0 = CALENDAR + zone_cols
    return {'F0': f0,
            'F1a': f0 + PERIODIC,
            'F1b': f0 + PERIODIC + ['lag_1'],
            'F2': f0 + PERIODIC + ['lag_1'] + ROLLS,
            'F2g': f0 + PERIODIC + ['lag_2'] + GAP_ROLLS}


def groups(df, train_mask, peak_hours=base.PEAK_HOURS):
    df['peak_flag'] = base.peak_flag(df[T], peak_hours)
    zone_mean = df.loc[train_mask].groupby(Z)[Y].mean()
    thr = float(zone_mean.median())
    df['demand_group'] = df[Z].map((zone_mean > thr).map({True: 'high', False: 'low'})).fillna('unassigned')
    df['peak_x_demand'] = np.where(df.peak_flag.eq(1), 'peak', 'offpeak') + '_' + df.demand_group
    return df, thr, zone_mean


# ---------- models ----------

def make_model(kind, params, quick, seed=SEED, loss='squared_error'):
    if kind == 'lr':
        return LinearRegression()
    if kind == 'rf':
        return RandomForestRegressor(n_estimators=60 if quick else 300, max_samples=0.25,
                                     n_jobs=-1, random_state=seed, **params)
    return HistGradientBoostingRegressor(loss=loss, max_iter=150 if quick else 500,
                                         min_samples_leaf=20, early_stopping=False,
                                         random_state=seed, **params)


def predict(model, X):
    return np.clip(model.predict(X), 0, None)   # counts cannot be negative


def fit(kind, params, quick, X, y, **kw):
    t0 = clock.time()
    m = make_model(kind, params, quick, **kw).fit(X, y)
    return m, round(clock.time() - t0, 1)


def tune(df, cols, kind, tr, va, quick):
    """Pick parameters on October MAE, using the full F2 feature set.

    The chosen parameters are then shared by every feature configuration, so that
    differences between F0, F1a, F1b, F2 and F2g reflect the features, not the tuning.
    """
    rows = []
    for params in (QUICK_GRIDS if quick else GRIDS)[kind]:
        m, sec = fit(kind, params, quick, df.loc[tr, cols], df.loc[tr, Y])
        mae = float(np.mean(np.abs(predict(m, df.loc[va, cols]) - df.loc[va, Y])))
        rows.append({'model': kind, **params, 'val_MAE': mae, 'fit_seconds': sec})
    best = min(rows, key=lambda r: r['val_MAE'])
    return {k: v for k, v in best.items() if k in (QUICK_GRIDS if quick else GRIDS)[kind][0]}, rows


# ---------- evaluation ----------

def day_bootstrap(ev, a, b, n_boot=2000, seed=SEED):
    """95% intervals for MAE(a)-MAE(b), RMSE(a)-RMSE(b) and 1-MAE(a)/MAE(b).

    Whole test days are resampled, keeping the dependence between hours and zones
    inside a day; dependence between days (e.g. one week apart) is not modelled.
    """
    day = ev[T].dt.normalize()
    agg = pd.DataFrame({'aa': (ev[a] - ev[Y]).abs(), 'ab': (ev[b] - ev[Y]).abs(),
                        'sa': (ev[a] - ev[Y]) ** 2, 'sb': (ev[b] - ev[Y]) ** 2,
                        'n': 1.0}).groupby(day).sum()
    v = agg.to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(v), (n_boot, len(v)))
    s = v[idx].sum(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        dmae = (s[:, 0] - s[:, 1]) / s[:, 4]
        drmse = np.sqrt(s[:, 2] / s[:, 4]) - np.sqrt(s[:, 3] / s[:, 4])
        rel = np.where(s[:, 1] > 0, 1 - s[:, 0] / s[:, 1], np.nan)
    q = lambda x: np.nanpercentile(x, [2.5, 97.5]) if np.isfinite(x).any() else [np.nan] * 2
    return {'dMAE_lo': q(dmae)[0], 'dMAE_hi': q(dmae)[1], 'dRMSE_lo': q(drmse)[0],
            'dRMSE_hi': q(drmse)[1], 'relMAE_lo': q(rel)[0], 'relMAE_hi': q(rel)[1]}


def metrics(ev, m):
    e = ev[m] - ev[Y]
    tot = ev[Y].sum()
    return (float(e.abs().mean()), float(np.sqrt((e ** 2).mean())),
            float(e.abs().sum() / tot) if tot > 0 else np.nan)


def zone_median_reduction(ev, m, ref):
    """Median over zones of 1 - MAE_z(m)/MAE_z(ref); zones with MAE_z(ref)=0 are skipped."""
    a = (ev[m] - ev[Y]).abs().groupby(ev[Z]).mean()
    b = (ev[ref] - ev[Y]).abs().groupby(ev[Z]).mean()
    ok = b > 0
    return float((1 - a[ok] / b[ok]).median()) if ok.any() else np.nan


def compare(ev, model, ref, boot=True):
    mae_m, rmse_m, wape_m = metrics(ev, model)
    mae_r, rmse_r, wape_r = metrics(ev, ref)
    out = {'model': model, 'reference': ref, 'n': len(ev),
           'MAE': mae_m, 'RMSE': rmse_m, 'WAPE': wape_m,
           'MAE_ref': mae_r, 'RMSE_ref': rmse_r, 'WAPE_ref': wape_r,
           'dMAE': mae_m - mae_r, 'dRMSE': rmse_m - rmse_r,
           'relMAE_reduction': 1 - mae_m / mae_r if mae_r > 0 else np.nan,
           'relRMSE_reduction': 1 - rmse_m / rmse_r if rmse_r > 0 else np.nan,
           'zone_median_relMAE': zone_median_reduction(ev, model, ref)}
    if boot:
        out.update(day_bootstrap(ev, model, ref))
    return out


def table_errors(ev, methods):
    """T2a：共同测试样本上各方法的总体误差。"""
    return pd.DataFrame([{'model': m, 'n': len(ev), **dict(zip(('MAE', 'RMSE', 'WAPE'), metrics(ev, m)))}
                         for m in methods])


def table_zone_errors(ev, methods):
    """T8：按曼哈顿区域汇总全部指定模型的测试误差，不筛选区域。"""
    rows = []
    for zone, part in ev.groupby(Z, sort=True):
        for method in methods:
            error = part[method] - part[Y]
            actual_total = float(part[Y].sum())
            rows.append({
                'LocationID': int(zone),
                'model': method,
                'n': len(part),
                'actual_pickups_total': actual_total,
                'MAE': float(error.abs().mean()),
                'RMSE': float(np.sqrt(np.square(error).mean())),
                'WAPE': float(error.abs().sum() / actual_total) if actual_total > 0 else np.nan,
            })
    result = pd.DataFrame(rows)
    result['MAE_rank_within_model'] = result.groupby('model')['MAE'].rank(method='min', ascending=False).astype('int64')
    return result


def table_main(ev):
    """T2b: main comparison and its decomposition.

    rows 1-2: tree models vs seasonal baselines (the RQ as posed);
    rows 3-4: fresher information alone (Naive-1h, LR on F2) vs seasonal baselines;
    rows 5-6: tree models vs Naive-1h and vs LR on F2 (gain from non-linear modelling).
    """
    pairs = ([(m, r) for m in ('rf_F2', 'gbdt_F2') for r in SEASONAL]
             + [(m, r) for m in ('naive_1h', 'lr_F2') for r in SEASONAL]
             + [(m, r) for m in ('rf_F2', 'gbdt_F2') for r in ('naive_1h', 'lr_F2')])
    return pd.DataFrame([compare(ev, m, r) for m, r in pairs])


def table_increment(ev):
    """T3: same model, same parameters, same rows, history added block by block."""
    rows = []
    for kind in ('rf', 'gbdt', 'lr'):
        for a, b, what in (('F1a', 'F0', 'periodic lags'), ('F1b', 'F1a', 'lag_1'),
                           ('F2', 'F1b', 'rolling stats'), ('F2', 'F0', 'all history')):
            rows.append({'step': f'{b}->{a}', 'added': what, **compare(ev, f'{kind}_{a}', f'{kind}_{b}')})
    return pd.DataFrame(rows)


def table_grouped(ev, ml, refs):
    """T4: every pre-specified group is reported, favourable or not."""
    rows = []
    for g in ('peak_flag', 'weekend', 'demand_group', 'peak_x_demand'):
        group_values = ev[g].astype('object').where(ev[g].notna(), 'unassigned')
        for level, part in ev.groupby(group_values, sort=True):
            for b in refs:
                for m in ml:
                    rows.append({'grouping': g, 'group': str(level), 'share': len(part) / len(ev),
                                 **compare(part, m, b)})
    return pd.DataFrame(rows)


def table_stability(ev, ml, refs, overall):
    """T5: weekly and monthly comparison and the pre-set stability rule.

    Only full 7-day weeks enter the rule; partial first/last weeks are listed.
    Stable = the model beats the reference in every full week and the worst full week
    keeps at least STABLE_SHARE of the overall relative reduction.
    """
    hol = base.holiday_dates()
    ev = ev.assign(week=ev[T].dt.to_period('W-SUN').dt.start_time, month=ev[T].dt.strftime('%Y-%m'))
    rows = []
    for unit in ('week', 'month'):
        for key, part in ev.groupby(unit, sort=True):
            days = part[T].dt.date.unique()
            for b in refs:
                for m in ml:
                    rows.append({'unit': unit, 'period': str(min(days)) if unit == 'week' else key,
                                 'n_days': len(days), 'contains_holiday': bool(set(days) & hol),
                                 **compare(part, m, b, boot=False)})
    detail = pd.DataFrame(rows)
    full = detail[detail.unit.eq('week') & detail.n_days.eq(7)]
    summ = []
    for (m, b), g in full.groupby(['model', 'reference']):
        rel_all = overall[(m, b)]
        # 参考模型误差为零时，相对降幅没有定义；保留 NaN 并将稳定性判为未知/不成立。
        finite = g.relMAE_reduction.dropna()
        worst = float(finite.min()) if not finite.empty else np.nan
        worst_week = g.loc[finite.idxmin(), 'period'] if not finite.empty else None
        stable = bool(not finite.empty and (g.dMAE < 0).all() and rel_all > 0
                      and worst >= STABLE_SHARE * rel_all)
        summ.append({'model': m, 'reference': b, 'full_weeks': len(g),
                     'weeks_improved': int((g.dMAE < 0).sum()),
                     'rel_overall': rel_all, 'rel_min': worst,
                     'rel_median': g.relMAE_reduction.median(), 'rel_max': g.relMAE_reduction.max(),
                     'worst_week': worst_week, 'stable': stable})
    return detail, pd.DataFrame(summ)


def table_importance(model, X, y, col_groups, n_repeats=3, max_rows=50_000):
    """T7 (auxiliary, descriptive): MAE increase when one feature group is shuffled."""
    rng = np.random.default_rng(SEED)
    if len(X) > max_rows:
        keep = rng.choice(len(X), max_rows, replace=False)
        X, y = X.iloc[keep], y.iloc[keep]
    base_mae = float(np.mean(np.abs(predict(model, X) - y)))
    rows = []
    for name, cols in col_groups.items():
        inc = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[cols] = Xp[cols].to_numpy()[rng.permutation(len(Xp))]
            inc.append(float(np.mean(np.abs(predict(model, Xp) - y))) - base_mae)
        rows.append({'feature_group': name, 'MAE_increase_mean': np.mean(inc),
                     'MAE_increase_sd': np.std(inc)})
    return pd.DataFrame(rows).sort_values('MAE_increase_mean', ascending=False)


def train_profile(df, train_mask):
    """T0a (background): train-period mean pickups by weekday x hour."""
    p = df.loc[train_mask].groupby(['dow', 'hour'])[Y].mean().unstack('hour')
    p.index = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    return p


def peak_check(df, train_mask, preset=base.PRESET_PEAK_HOURS):
    """T0b: do the preset peak hours match the train-period weekday profile?

    Rule fixed in advance: if fewer than 5 of the 7 preset hours are among the 7 busiest
    non-holiday weekday hours in training, rerun with --peak-hours set to those 7 hours
    and report the change. Test data are never used.
    """
    wk = df.loc[train_mask & (df.dow < 5) & (df.holiday == 0)]
    prof = wk.groupby('hour')[Y].mean().sort_values(ascending=False)
    top = sorted(prof.index[:len(preset)].tolist())
    overlap = len(set(top) & set(preset))
    return pd.DataFrame([{'preset_hours': list(preset), 'train_top_hours': top,
                          'overlap': overlap, 'keep_preset': overlap >= 5}])


def resolve_peak_hours(df, train_mask, preset=base.PRESET_PEAK_HOURS):
    """按预先声明的重合门槛确定分组时段，只读取训练期需求曲线。"""
    audit = peak_check(df, train_mask, preset)
    row = audit.iloc[0]
    selected = tuple(preset if row['keep_preset'] else row['train_top_hours'])
    audit = audit.assign(hours_used=str(list(selected)))
    return selected, audit


def figures(stab, grouped, out, peak_hours=base.PEAK_HOURS):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    made = []
    wk = stab[stab.unit.eq('week') & stab.reference.eq('naive_168h')]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for m, part in wk.groupby('model'):
        ax.plot(part.period, part.relMAE_reduction * 100, marker='o', lw=1.6, label={'rf_F2': 'RF-F2', 'gbdt_F2': 'GBDT-F2'}.get(m, m))
    ax.axhline(0, color='#888', lw=0.8)
    ax.set_ylabel('MAE reduction vs Naive-168h (%)')
    ax.set_xlabel('Test week (first test date)')
    ax.tick_params(axis='x', rotation=45)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / 'Fig1_weekly_reduction_vs_naive168.png', dpi=200)
    made.append('Fig1_weekly_reduction_vs_naive168.png')
    g = grouped[grouped.reference.eq('naive_168h') & grouped.grouping.ne('peak_x_demand')]
    peak_label = f"Peak {list(peak_hours)}h weekday"
    readable = {'peak_flag=0': 'Off-peak', 'peak_flag=1': peak_label, 'weekend=0': 'Weekday',
                'weekend=1': 'Weekend', 'demand_group=high': 'High-demand zones', 'demand_group=low': 'Low-demand zones'}
    labels = [readable.get(x, x) for x in (g.grouping + '=' + g.group).unique()]
    models = list(g.model.unique())
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for i, m in enumerate(models):
        part = g[g.model.eq(m)]
        ax.bar(x + (i - (len(models) - 1) / 2) * 0.8 / len(models),
               part.relMAE_reduction * 100, 0.8 / len(models), label={'rf_F2': 'RF-F2', 'gbdt_F2': 'GBDT-F2'}.get(m, m))
    ax.set_xticks(x, labels, rotation=30, ha='right')
    ax.axhline(0, color='#888', lw=0.8)
    ax.set_ylabel('MAE reduction vs Naive-168h (%)')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / 'Fig2_grouped_reduction_vs_naive168.png', dpi=200)
    made.append('Fig2_grouped_reduction_vs_naive168.png')
    plt.close('all')
    return made


# ---------- pipeline ----------

def run(panel, output, quick=False):
    t0 = clock.time()
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'experiment_manifest.json').unlink(missing_ok=True)
    log = lambda msg: print(f'[{clock.time() - t0:7.0f}s] {msg}', flush=True)

    df = base.load_panel(panel, Z, T, Y)
    df['split'] = base.chronological_split(df, T)
    df['dst_affected'] = df[T].isin(base.dst_labels())
    usable = df[Y].notna() & ~df.dst_affected
    for b, k in (('naive_1h', 1), ('naive_2h', 2), ('naive_24h', 24), ('naive_168h', 168)):
        df[b] = base.seasonal_naive(df, Z, T, Y, k, usable)
    df = build_features(df, usable)
    for b, k in (('naive_1h', 1), ('naive_2h', 2), ('naive_24h', 24), ('naive_168h', 168)):
        if not np.allclose(df[b], df[f'lag_{k}'], equal_nan=True):
            raise AssertionError(f'{b} and lag_{k} disagree')
    log('features built')

    zones = sorted(df[Z].unique())
    df, zone_cols = zone_dummies(df, zones)
    configs = config_columns(zone_cols)
    all_feats = sorted(set(sum(configs.values(), [])))
    complete = df[all_feats].notna().all(axis=1) & df[Y].notna() & ~df.dst_affected
    tr, va, te = (df.index[complete & df.split.eq(s)] for s in ('train', 'val', 'test'))

    # 高峰时段的调整规则只查看训练期分布，验证与测试数据不参与时段选择。
    train_mask = df.split.eq('train') & usable
    peak_hours_used, peak_audit = resolve_peak_hours(df, train_mask, tuple(base.PEAK_HOURS))
    df, thr, zone_mean = groups(df, train_mask, peak_hours_used)
    if quick:
        tr = pd.Index(np.random.default_rng(SEED).choice(tr, min(len(tr), 60_000), replace=False)).sort_values()
    both = tr.union(va)

    tuning, chosen, fitted, fit_log = [], {}, {}, []
    for kind in ('rf', 'gbdt'):
        chosen[kind], rows = tune(df, configs['F2'], kind, tr, va, quick)
        tuning += rows
        log(f'{kind} tuned: {chosen[kind]}')
    for kind in ('rf', 'gbdt', 'lr'):
        for cfg, cols in configs.items():
            m, sec = fit(kind, chosen.get(kind, {}), quick, df.loc[both, cols], df.loc[both, Y])
            df.loc[te, f'{kind}_{cfg}'] = predict(m, df.loc[te, cols])
            fitted[f'{kind}_{cfg}'] = m
            fit_log.append({'model': f'{kind}_{cfg}', 'fit_seconds': sec})
        log(f'{kind}: all configurations fitted')

    # sensitivity: Poisson loss and other seeds, on F2
    m, sec = fit('gbdt', chosen['gbdt'], quick, df.loc[both, configs['F2']], df.loc[both, Y], loss='poisson')
    df.loc[te, 'gbdt_F2_poisson'] = predict(m, df.loc[te, configs['F2']])
    fit_log.append({'model': 'gbdt_F2_poisson', 'fit_seconds': sec})
    for kind in ('rf', 'gbdt'):
        for s in EXTRA_SEEDS:
            m, sec = fit(kind, chosen[kind], quick, df.loc[both, configs['F2']], df.loc[both, Y], seed=s)
            df.loc[te, f'{kind}_F2_seed{s}'] = predict(m, df.loc[te, configs['F2']])
            fit_log.append({'model': f'{kind}_F2_seed{s}', 'fit_seconds': sec})
    log('sensitivity fits done')

    ml_all = [f'{k}_{c}' for k in ('rf', 'gbdt', 'lr') for c in configs]
    extra = ['gbdt_F2_poisson'] + [f'{k}_F2_seed{s}' for k in ('rf', 'gbdt') for s in EXTRA_SEEDS]
    main_ml = ['rf_F2', 'gbdt_F2']
    refs = ['naive_24h', 'naive_168h', 'naive_1h']
    ev = df.loc[te].copy()
    if ev[BASELINES + ml_all + extra].isna().any().any():
        raise AssertionError('Test rows without a forecast')

    tables = {}
    train_mask = df.split.eq('train') & usable
    tables['T0a_train_profile_dow_hour'] = (train_profile(df, train_mask), 'train_profile')
    tables['T0b_peak_hour_check'] = (peak_audit, 'resolve_peak_hours')
    near_zero = zone_mean.index[zone_mean < NEAR_ZERO].tolist()
    sample = pd.DataFrame([
        {'item': 'zones', 'value': len(zones)},
        {'item': f'near-zero zones (train mean < {NEAR_ZERO}/h), kept', 'value': f'{len(near_zero)}: {near_zero}'},
        {'item': 'hour labels per zone', 'value': df[T].nunique()},
        {'item': 'panel rows', 'value': len(df)},
        {'item': 'missing pickup_count', 'value': int(df[Y].isna().sum())},
        {'item': 'DST-affected rows (excluded)', 'value': int(df.dst_affected.sum())},
        *[{'item': f'{s} rows / rows with all features', 'value': f'{int(df.split.eq(s).sum())} / {n}'}
          for s, n in (('train', len(tr)), ('val', len(va)), ('test', len(te)))],
        {'item': 'test days', 'value': ev[T].dt.date.nunique()},
        {'item': 'demand_group threshold (train mean pickups/hour)', 'value': round(thr, 4)},
    ])
    tables['T1_sample_flow'] = (sample, 'run (sample bookkeeping)')
    tables['T2a_errors_all_methods'] = (table_errors(ev, BASELINES + ml_all + extra), 'table_errors')
    tables['T2b_main_and_decomposition'] = (table_main(ev), 'table_main')
    tables['T8_zone_error_analysis'] = (table_zone_errors(
        ev, BASELINES + ['rf_F2', 'gbdt_F2', 'lr_F2']), 'table_zone_errors')
    tables['T3_feature_increment'] = (table_increment(ev), 'table_increment')
    grouped = table_grouped(ev, main_ml, refs)
    tables['T4_grouped_errors'] = (grouped, 'table_grouped')
    overall = {(m, r): compare(ev, m, r, boot=False)['relMAE_reduction'] for m in main_ml for r in refs}
    stab, stab_sum = table_stability(ev, main_ml, refs, overall)
    tables['T5a_stability_week_month'] = (stab, 'table_stability')
    tables['T5b_stability_rule'] = (stab_sum, 'table_stability')
    sens = [compare(ev, m, r) for m, r in
            [('rf_F2g', 'naive_168h'), ('gbdt_F2g', 'naive_168h'), ('lr_F2g', 'naive_168h'),
             ('naive_2h', 'naive_168h'), ('rf_F2g', 'naive_2h'), ('gbdt_F2g', 'naive_2h'),
             ('rf_F2g', 'rf_F2'), ('gbdt_F2g', 'gbdt_F2'),
             ('gbdt_F2_poisson', 'gbdt_F2'), ('gbdt_F2_poisson', 'naive_168h')]]
    tables['T6a_sensitivity'] = (pd.DataFrame(sens), 'run (sensitivity block)')
    seed_rows = []
    for kind in ('rf', 'gbdt'):
        names = [f'{kind}_F2'] + [f'{kind}_F2_seed{s}' for s in EXTRA_SEEDS]
        maes = [metrics(ev, n)[0] for n in names]
        seed_rows.append({'model': f'{kind}_F2', 'seeds': [SEED, *EXTRA_SEEDS], 'MAE_by_seed': maes,
                          'MAE_range': max(maes) - min(maes)})
    tables['T6b_seed_variation'] = (pd.DataFrame(seed_rows), 'run (seed block)')
    tables['T6c_validation_tuning'] = (pd.DataFrame(tuning), 'tune')
    tables['T6d_fit_times'] = (pd.DataFrame(fit_log), 'fit')
    col_groups = {'zone': zone_cols, **{c: [c] for c in CALENDAR + PERIODIC + ['lag_1'] + ROLLS}}
    imp = [table_importance(fitted[m], ev[configs['F2']], ev[Y], col_groups).assign(model=m)
           for m in main_ml]
    tables['T7_permutation_importance_aux'] = (pd.concat(imp), 'table_importance')

    for name, (tbl, _) in tables.items():
        tbl.to_csv(out / f'{name}.csv', index=name.startswith('T0a'))
    keep = [Z, T, 'split', Y, 'peak_flag', 'weekend', 'holiday', 'demand_group'] + BASELINES + ml_all + extra
    ev[keep].to_csv(out / 'test_predictions.csv.gz', index=False)
    figs = figures(stab, grouped, out, peak_hours_used)

    (out / 'experiment_manifest.json').write_text(json.dumps({
        'panel': str(panel), 'quick_mode': quick, 'seed': SEED, 'extra_seeds': list(EXTRA_SEEDS),
        'python': platform.python_version(), 'pandas': pd.__version__,
        'numpy': np.__version__, 'scikit_learn': sklearn.__version__,
        'splits': base.SPLITS,
        'feature_configs': {k: [c for c in v if not c.startswith('zone_')] + ['zone one-hot']
                            for k, v in configs.items()},
        'peak_hours_preset': list(tuple(base.PEAK_HOURS)),
        'peak_hours_weekday': list(peak_hours_used),
        'peak_hour_audit': peak_audit.to_dict(orient='records'), 'demand_group_threshold': thr,
        'stability_rule': f'all full weeks improve and worst full week >= {STABLE_SHARE} x overall reduction',
        'selected_params_shared_across_configs': chosen,
        'tables': {k: {'file': f'{k}.csv', 'generated_by': f} for k, (_, f) in tables.items()},
        'figures': {f: 'figures' for f in figs},
        'protocol': 'tune on Oct with F2; refit Jan-Oct; predict Nov-Dec once; one-step-ahead with '
                    'observed lags; all methods on identical test rows; DST labels excluded',
        'runtime_seconds': round(clock.time() - t0, 1),
        'processed_utc': datetime.now(timezone.utc).isoformat()}, indent=2, default=str),
        encoding='utf-8')
    log('done')
    return tables


def cli(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--panel', required=True, help='已验证面板路径（LocationID、pickup_hour、pickup_count）')
    ap.add_argument('--output-dir', default='results')
    ap.add_argument('--peak-hours', nargs='+', type=int, help='预先确定的工作日高峰小时')
    ap.add_argument('--quick', action='store_true', help='缩小训练和参数网格，仅用于冒烟测试')
    args = ap.parse_args(argv)
    if args.peak_hours:
        if any(hour < 0 or hour > 23 for hour in args.peak_hours):
            ap.error('高峰小时必须介于 0 至 23')
        base.PEAK_HOURS = tuple(sorted(set(args.peak_hours)))
    results = run(args.panel, args.output_dir, args.quick)
    print(results['T2b_main_and_decomposition'][0][['model', 'reference', 'MAE', 'dMAE', 'relMAE_reduction']]
          .to_string(index=False))
    return 0

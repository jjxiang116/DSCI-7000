"""Team 15 | Stage 04: chronological split, seasonal naive baselines, grouped MAE/RMSE.

Input: the zone-hour panel from stage 02/03 (CSV, CSV.GZ or Parquet), one row per
Manhattan Taxi Zone x local wall-clock hour of 2024, with pickup_count
(NaN = data missing, 0 = valid zero demand).
Python 3.10+, pandas>=2.0 (pyarrow only for Parquet). Fails closed on bad input.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

YEAR = 2024
TZ = 'America/New_York'
# Half-open windows [start, end) on local wall-clock labels.
SPLITS = {'train': ('2024-01-01', '2024-10-01'),
          'val': ('2024-10-01', '2024-11-01'),
          'test': ('2024-11-01', '2025-01-01')}
BASELINES = {'naive_1h': 1, 'naive_24h': 24, 'naive_168h': 168}
REFERENCE = 'naive_168h'          # skill = 1 - MAE(model) / MAE(reference)
GROUPINGS = ['all', 'peak_flag', 'weekend', 'demand_group']
# 高峰必须在查看结果前固定，遵循任务书的非节假日工作日早/晚高峰先验定义。
PEAK_HOURS = (7, 8, 9, 16, 17, 18, 19)
PRESET_PEAK_HOURS = PEAK_HOURS


# ---------- loading and validation ----------

def read_table(path):
    path = Path(path)
    if path.suffix == '.parquet':
        return pd.read_parquet(path)
    return pd.read_csv(path)


def integer_values(values, label, *, positive=False):
    """校验区域键等整数列，拒绝缺失、小数、无穷值及非法区域编号。"""
    numeric = pd.to_numeric(values, errors='coerce')
    array = numeric.to_numpy(dtype='float64', na_value=np.nan)
    invalid = numeric.isna().any() or not np.isfinite(array).all() or not np.equal(array, np.floor(array)).all()
    if positive:
        invalid = invalid or (array <= 0).any()
    if invalid:
        raise ValueError(f'{label} 必须为有效的{ "正" if positive else "" }整数')
    return numeric.astype('int64')


def skill_score(values, reference_values):
    """计算相对误差改善率；参考误差为零时返回 NaN，不发出除零警告。"""
    values = np.asarray(values, dtype='float64')
    reference_values = np.asarray(reference_values, dtype='float64')
    ratio = np.full(values.shape, np.nan, dtype='float64')
    valid = np.isfinite(reference_values) & (reference_values != 0)
    np.divide(values, reference_values, out=ratio, where=valid)
    return 1 - ratio


def dst_labels(year=YEAR):
    """返回纽约本地时间中春季不存在和秋季重复的两个小时标签。"""
    hours = pd.date_range(f'{year}-01-01', f'{year}-12-31 23:00', freq='h')
    local = hours.tz_localize(TZ, nonexistent='NaT', ambiguous='NaT')
    return set(hours[local.isna()])


# 兼容项目内既有测试与基线调用；具体实现仍只有一份。
get_dst_labels = dst_labels


def load_panel(path, zone, time, y):
    """先核对文件头，再读取并验证面板的业务键、计数和全年小时覆盖。"""
    path = Path(path)
    if path.suffix == '.parquet':
        import pyarrow.parquet as pq
        available = pq.ParquetFile(path).schema.names
    else:
        available = pd.read_csv(path, nrows=0, keep_default_na=False).columns
    missing = {zone, time, y} - set(available)
    if missing:
        raise ValueError(f'面板缺少必需字段：{sorted(missing)}')

    df = pd.read_parquet(path) if path.suffix == '.parquet' else pd.read_csv(path, keep_default_na=False)
    if df.empty:
        raise ValueError('面板不能为空')
    t = pd.to_datetime(df[time], errors='raise')
    if t.isna().any():
        raise ValueError(f'{time} 含缺失时间')
    if getattr(t.dt, 'tz', None) is not None:
        raise ValueError('面板时间必须是纽约当地无时区时间，不能直接混入带时区时间')
    if not (t == t.dt.floor('h')).all():
        raise ValueError(f'{time} 必须落在整点')
    df[time] = t
    df[zone] = integer_values(df[zone], zone, positive=True)

    raw_target = df[y].replace('', np.nan)
    target = pd.to_numeric(raw_target, errors='coerce')
    if (raw_target.notna() & target.isna()).any():
        raise ValueError(f'{y} 含无法解析的非空值')
    observed = target.dropna().to_numpy(dtype='float64')
    if (not np.isfinite(observed).all() or not np.equal(observed, np.floor(observed)).all()
            or (observed < 0).any()):
        raise ValueError(f'{y} 必须是非负整数；缺失值只允许表示未知覆盖')
    df[y] = target

    if df.duplicated([zone, time]).any():
        raise ValueError('区域—小时组合重复；秋季重复小时不得被重复计数')
    expected = pd.date_range(f'{YEAR}-01-01', f'{YEAR}-12-31 23:00', freq='h')
    per_zone = df.groupby(zone)[time].nunique()
    if per_zone.empty or (per_zone != len(expected)).any() or not df[time].isin(expected).all():
        bad = per_zone[per_zone != len(expected)]
        raise ValueError(f'全年小时索引不完整（每区域应有 {len(expected)} 个标签）；'
                         f'异常区域：{bad.index.tolist()[:10]}')
    return df.sort_values([zone, time]).reset_index(drop=True)


# ---------- split, baselines, groups ----------

def chronological_split(df, time, splits=SPLITS):
    """Label each row train/val/test by time; windows must be ordered and disjoint."""
    bounds = [(k, pd.Timestamp(a), pd.Timestamp(b)) for k, (a, b) in splits.items()]
    for (_, _, end), (_, start, _) in zip(bounds, bounds[1:]):
        if end != start:
            raise ValueError('Split windows must be contiguous and ordered')
    out = pd.Series(pd.NA, index=df.index, dtype='object')
    for name, start, end in bounds:
        out[(df[time] >= start) & (df[time] < end)] = name
    if out.isna().any():
        raise ValueError('Rows outside every split window')
    return out


def seasonal_naive(df, zone, time, y, lag_hours, usable):
    """Forecast for t = observed value at wall-clock t - lag_hours, same zone.

    Only past values flagged `usable` are used (DST-affected source hours drop out);
    the value is real history even when it falls in an earlier split.
    """
    src = df.loc[usable, [zone, time, y]].copy()
    src[time] = src[time] + pd.Timedelta(hours=lag_hours)
    merged = df[[zone, time]].merge(src, on=[zone, time], how='left', validate='one_to_one')
    return merged[y].to_numpy()


def check_against_features(df, name, lag_hours):
    """If stage 03 already wrote lag_24 / lag_168, they must agree with our baseline."""
    col = f'lag_{lag_hours}'
    if col not in df:
        return None
    both = df[name].notna() & df[col].notna()
    diff = int((~np.isclose(df.loc[both, name], df.loc[both, col])).sum())
    if diff:
        raise ValueError(f'{col} from stage 03 disagrees with {name} on {diff} rows')
    return int(both.sum())


def holiday_dates(year=YEAR):
    from pandas.tseries.holiday import USFederalHolidayCalendar
    return set(USFederalHolidayCalendar().holidays(f'{year}-01-01', f'{year}-12-31').date)


def peak_flag(t, peak_hours=PEAK_HOURS):
    """Single definition used by stages 04 and 05: non-holiday weekday, listed hours."""
    weekday = (t.dt.day_of_week < 5) & ~t.dt.date.isin(holiday_dates())
    return (weekday & t.dt.hour.isin(list(peak_hours))).astype('int8')


def default_demand_group(df, zone, y, split):
    """High/low demand zones from TRAIN-period mean hourly pickups vs their median."""
    zone_mean = df.loc[split.eq('train')].groupby(zone)[y].mean()
    threshold = zone_mean.median()
    groups = np.where(zone_mean > threshold, 'high', 'low')
    return df[zone].map(pd.Series(groups, index=zone_mean.index)), float(threshold)


# ---------- evaluation ----------

def mae(e):
    return float(np.mean(np.abs(e)))


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def evaluate(df, y, models, eval_splits, groupings=GROUPINGS, reference=REFERENCE):
    """MAE/RMSE per split x grouping x group x model, all models on the SAME rows."""
    rows = []
    for split in eval_splits:
        part = df[df.split.eq(split) & df.eligible]
        common = part[y].notna() & part[models].notna().all(axis=1)
        part = part[common]
        if part.empty:
            raise ValueError(f'No common evaluation rows in {split}')
        for grouping in groupings:
            if grouping == 'all':
                keys = pd.Series('all', index=part.index)
            else:
                keys = part[grouping].astype('object').where(part[grouping].notna(), 'unassigned')
            for group, g in part.groupby(keys, sort=True):
                for m in models:
                    e = g[m] - g[y]
                    rows.append({'split': split, 'grouping': grouping, 'group': str(group),
                                 'model': m, 'n': len(g), 'MAE': mae(e), 'RMSE': rmse(e)})
    out = pd.DataFrame(rows)
    if reference in models:
        ref = out[out.model.eq(reference)].set_index(['split', 'grouping', 'group'])
        idx = out.set_index(['split', 'grouping', 'group']).index
        ref_mae = ref.MAE.reindex(idx).to_numpy()
        ref_rmse = ref.RMSE.reindex(idx).to_numpy()
        out[f'MAE_skill_vs_{reference}'] = skill_score(out.MAE.to_numpy(), ref_mae)
        out[f'RMSE_skill_vs_{reference}'] = skill_score(out.RMSE.to_numpy(), ref_rmse)
    return out


def attach_predictions(df, files, zone, time):
    """Merge model forecasts (e.g. RF / GBDT) given as zone, time, pred_<model> columns."""
    names = []
    for f in files:
        p = read_table(f)
        parsed_time = pd.to_datetime(p[time], errors='raise')
        if (parsed_time.isna().any() or getattr(parsed_time.dt, 'tz', None) is not None
                or not parsed_time.eq(parsed_time.dt.floor('h')).all()):
            raise ValueError(f'{f}: 预测时间必须是纽约本地无时区整点')
        p[time] = parsed_time
        p[zone] = integer_values(p[zone], zone, positive=True)
        cols = [c for c in p.columns if c.startswith('pred_')]
        if not cols or p.duplicated([zone, time]).any():
            raise ValueError(f'{f}: 需要唯一的区域—小时组合及 pred_* 预测字段')
        clash = set(cols) & (set(df.columns) | set(names))
        if clash:
            raise ValueError(f'{f}: 预测字段重复 {sorted(clash)}')
        for col in cols:
            raw_prediction = p[col].replace('', np.nan)
            prediction = pd.to_numeric(raw_prediction, errors='coerce')
            valid = prediction.dropna().to_numpy(dtype='float64')
            if (raw_prediction.notna() & prediction.isna()).any() or not np.isfinite(valid).all() or (valid < 0).any():
                raise ValueError(f'{f}: {col} 必须是非负有限数值；空值表示该时点无预测')
            p[col] = prediction
        df = df.merge(p[[zone, time] + cols], on=[zone, time], how='left', validate='one_to_one')
        names += cols
    return df, names


# ---------- pipeline ----------

def run(panel, output, predictions=(), zone='LocationID', time='pickup_hour',
        y='pickup_count', eval_splits=('val', 'test'), include_dst=False,
        peak_hours=PEAK_HOURS):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / 'eval_manifest.json'
    manifest.unlink(missing_ok=True)

    df = load_panel(panel, zone, time, y)
    df['split'] = chronological_split(df, time)
    df['dst_affected'] = df[time].isin(dst_labels())
    usable = df[y].notna() & (include_dst | ~df.dst_affected)

    notes = {}
    for name, lag in BASELINES.items():
        df[name] = seasonal_naive(df, zone, time, y, lag, usable)
        notes[f'{name}_rows_checked_against_stage03'] = check_against_features(df, name, lag)

    if 'peak_flag' in df:
        notes['peak_flag'] = 'from stage 03'
    else:
        df['peak_flag'] = peak_flag(df[time], peak_hours)
        notes['peak_flag'] = f'default: non-holiday Mon-Fri, hours {list(peak_hours)}'
    df['weekend'] = (df[time].dt.day_of_week >= 5).astype('int8')
    if 'demand_group' in df:
        notes['demand_group'] = 'from stage 03'
    else:
        df['demand_group'], thr = default_demand_group(df, zone, y, df.split)
        notes['demand_group'] = f'default: zone train-mean > median of zone train-means ({thr:.4g})'

    df, model_cols = attach_predictions(df, predictions, zone, time)
    models = list(BASELINES) + model_cols
    df['eligible'] = include_dst | ~df.dst_affected

    metrics = evaluate(df, y, models, list(eval_splits))
    keep = [zone, time, 'split', y, 'dst_affected', 'peak_flag', 'weekend', 'demand_group'] + models
    df[keep].to_csv(output / 'baseline_predictions.csv.gz', index=False)
    metrics.to_csv(output / 'metrics.csv', index=False)

    counts = {}
    for s in eval_splits:
        part = df[df.split.eq(s)]
        counts[s] = {'rows': len(part),
                     'excluded_dst_hours': int((~part.eligible).sum()),
                     'excluded_missing_target': int((part.eligible & part[y].isna()).sum()),
                     'evaluated_common_rows': int(metrics.query(
                         "split == @s and grouping == 'all'").n.iloc[0]),
                     'model_coverage': {m: float(part.loc[part.eligible, m].notna().mean())
                                        for m in models}}
    manifest.write_text(json.dumps({
        'panel': str(panel), 'predictions': [str(p) for p in predictions],
        'splits': SPLITS, 'eval_splits': list(eval_splits), 'models': models,
        'reference_model': REFERENCE, 'include_dst': include_dst,
        'dst_labels': sorted(str(t) for t in dst_labels()), 'counts': counts,
        'definitions': notes,
        'rule': 'all models evaluated on identical rows; val for tuning, test reported once',
        'processed_utc': datetime.now(timezone.utc).isoformat()}, indent=2), encoding='utf-8')
    return metrics


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--panel', required=True, help='已验证的区域—小时面板文件')
    parser.add_argument('--predictions', nargs='*', default=[], help='包含 pred_<模型名> 列的预测文件')
    parser.add_argument('--output-dir', default='data/eval')
    parser.add_argument('--zone-col', default='LocationID')
    parser.add_argument('--time-col', default='pickup_hour')
    parser.add_argument('--target-col', default='pickup_count')
    parser.add_argument('--eval-splits', nargs='+', default=['val', 'test'], choices=list(SPLITS))
    parser.add_argument('--include-dst', action='store_true', help='将两个夏令时特殊小时纳入评估')
    parser.add_argument('--peak-hours', nargs='+', type=int, default=list(PEAK_HOURS))
    args = parser.parse_args(argv)
    if any(hour < 0 or hour > 23 for hour in args.peak_hours):
        parser.error('高峰小时必须介于 0 至 23')
    metrics = run(args.panel, args.output_dir, args.predictions, args.zone_col, args.time_col,
                  args.target_col, args.eval_splits, args.include_dst, args.peak_hours)
    print(metrics[metrics.grouping.eq('all')].to_string(index=False))
    return 0

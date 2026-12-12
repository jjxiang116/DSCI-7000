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
# Non-holiday weekday peak hours, shared with stage 05.
# Preset was (7, 8, 9, 16, 17, 18, 19). On the real 2024 panel the rule in chapter 3.7
# (stage 05, peak_check) found the 7 busiest training-period weekday hours to be 15-21,
# overlapping the preset in only 4 hours, so the rule replaced the preset with 15-21.
PEAK_HOURS = (15, 16, 17, 18, 19, 20, 21)
PRESET_PEAK_HOURS = (7, 8, 9, 16, 17, 18, 19)


# ---------- loading and validation ----------

def read_table(path):
    path = Path(path)
    if path.suffix == '.parquet':
        return pd.read_parquet(path)
    return pd.read_csv(path)


def dst_labels(year=YEAR):
    """Wall-clock labels that are not one real hour: spring gap and fall repeat."""
    hours = pd.date_range(f'{year}-01-01', f'{year}-12-31 23:00', freq='h')
    local = hours.tz_localize(TZ, nonexistent='NaT', ambiguous='NaT')
    return set(hours[local.isna()])


def load_panel(path, zone, time, y):
    df = read_table(path)
    missing = {zone, time, y} - set(df.columns)
    if missing:
        raise ValueError(f'Panel lacks columns: {sorted(missing)}')
    t = pd.to_datetime(df[time], errors='raise')
    if getattr(t.dt, 'tz', None) is not None:
        raise ValueError('Expected naive local wall-clock hours, got tz-aware timestamps')
    if not (t == t.dt.floor('h')).all():
        raise ValueError(f'{time} must be on the hour')
    df[time] = t
    df[zone] = pd.to_numeric(df[zone], errors='raise').astype('int64')
    df[y] = pd.to_numeric(df[y], errors='coerce')
    if (df[y] < 0).any():
        raise ValueError('Negative pickup_count')
    if df.duplicated([zone, time]).any():
        raise ValueError('Duplicate zone-hour rows (fall-back hour must be one row per zone)')
    expected = pd.date_range(f'{YEAR}-01-01', f'{YEAR}-12-31 23:00', freq='h')
    per_zone = df.groupby(zone)[time].nunique()
    if (per_zone != len(expected)).any() or not df[time].isin(expected).all():
        bad = per_zone[per_zone != len(expected)]
        raise ValueError(f'Incomplete zone-hour grid ({len(expected)} labels expected); '
                         f'zones affected: {bad.index.tolist()[:10]}')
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
    weekday = (t.dt.dayofweek < 5) & ~t.dt.date.isin(holiday_dates())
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
            keys = pd.Series('all', index=part.index) if grouping == 'all' else part[grouping]
            for group, g in part.groupby(keys, sort=True):
                for m in models:
                    e = g[m] - g[y]
                    rows.append({'split': split, 'grouping': grouping, 'group': str(group),
                                 'model': m, 'n': len(g), 'MAE': mae(e), 'RMSE': rmse(e)})
    out = pd.DataFrame(rows)
    if reference in models:
        ref = out[out.model.eq(reference)].set_index(['split', 'grouping', 'group'])
        idx = out.set_index(['split', 'grouping', 'group']).index
        out[f'MAE_skill_vs_{reference}'] = 1 - out.MAE.to_numpy() / ref.MAE.reindex(idx).to_numpy()
        out[f'RMSE_skill_vs_{reference}'] = 1 - out.RMSE.to_numpy() / ref.RMSE.reindex(idx).to_numpy()
    return out


def attach_predictions(df, files, zone, time):
    """Merge model forecasts (e.g. RF / GBDT) given as zone, time, pred_<model> columns."""
    names = []
    for f in files:
        p = read_table(f)
        p[time] = pd.to_datetime(p[time], errors='raise')
        p[zone] = pd.to_numeric(p[zone], errors='raise').astype('int64')
        cols = [c for c in p.columns if c.startswith('pred_')]
        if not cols or p.duplicated([zone, time]).any():
            raise ValueError(f'{f}: need unique zone-hour rows and pred_* columns')
        clash = set(cols) & (set(df.columns) | set(names))
        if clash:
            raise ValueError(f'{f}: duplicate prediction columns {sorted(clash)}')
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
    df['weekend'] = (df[time].dt.dayofweek >= 5).astype('int8')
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


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--panel', required=True, help='zone-hour panel from stage 02/03')
    ap.add_argument('--predictions', nargs='*', default=[],
                    help='files with zone, time and pred_<model> columns')
    ap.add_argument('--output-dir', default='data/eval')
    ap.add_argument('--zone-col', default='LocationID')
    ap.add_argument('--time-col', default='pickup_hour')
    ap.add_argument('--target-col', default='pickup_count')
    ap.add_argument('--eval-splits', nargs='+', default=['val', 'test'],
                    choices=list(SPLITS))
    ap.add_argument('--include-dst', action='store_true',
                    help='also use/evaluate the 2 DST wall-clock hours (not recommended)')
    ap.add_argument('--peak-hours', nargs='+', type=int, default=list(PEAK_HOURS),
                    help='non-holiday weekday peak hours, used only if the panel has no peak_flag')
    a = ap.parse_args()
    m = run(a.panel, a.output_dir, a.predictions, a.zone_col, a.time_col, a.target_col,
            a.eval_splits, a.include_dst, a.peak_hours)
    print(m[m.grouping.eq('all')].to_string(index=False))

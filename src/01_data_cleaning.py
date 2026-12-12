"""Team 15 | Stage 01: TLC 2024 yellow taxi pickup cleaning.
Python 3.10+, pandas, pyarrow (Parquet input). Local wall-clock timestamps.
Default: all 12 months; incomplete inputs fail closed. Output is trip-level.
"""
import argparse
import json
import logging
from pathlib import Path
from datetime import datetime, timezone
from urllib.request import urlretrieve
import pandas as pd

BASE = 'https://d37ci6vzurychx.cloudfront.net/trip-data/'
ZONE_URL = 'https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv'
FIELDS = ['tpep_pickup_datetime', 'PULocationID']


def download(url, path):
    if not path.exists():
        tmp = path.with_suffix(path.suffix + '.part')
        urlretrieve(url, tmp)
        tmp.replace(path)
    return path


def batches(path):
    if path.suffix == '.csv':
        yield from pd.read_csv(path, usecols=FIELDS, chunksize=250_000)
    else:
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=250_000, columns=FIELDS):
            yield batch.to_pandas()


def clean_batch(frame, zones, month):
    t = pd.to_datetime(frame[FIELDS[0]], errors='coerce', format='mixed')
    if getattr(t.dt, 'tz', None) is not None:
        t = t.dt.tz_convert('America/New_York').dt.tz_localize(None)
    ids = pd.to_numeric(frame[FIELDS[1]], errors='coerce')
    start = pd.Timestamp(2024, month, 1)
    end = start + pd.offsets.MonthBegin(1)
    masks = [t.isna(), ~t.between(start, end, inclusive='left'),
             ids.isna() | ~ids.isin(zones.index),
             ~ids.isin(zones.index[zones.Borough.eq('Manhattan')])]
    names = ['invalid_timestamp', 'outside_file_month', 'invalid_zone', 'outside_manhattan']
    keep = pd.Series(True, index=frame.index)
    stats = {'raw_rows': len(frame), 'missing_pickup_raw': int(frame[FIELDS[0]].isna().sum()),
             'missing_zone_raw': int(frame[FIELDS[1]].isna().sum())}
    for name, mask in zip(names, masks):
        stats[name] = int((keep & mask).sum())
        keep &= ~mask
    out = pd.DataFrame({'tpep_pickup_datetime': t[keep], 'PULocationID': ids[keep].astype('int64')})
    out['LocationID'] = out.PULocationID
    out['Borough'] = 'Manhattan'
    out['Zone'] = out.LocationID.map(zones.Zone)
    out['source_month'] = f'2024-{month:02d}'
    stats['retained_rows'] = len(out)
    assert stats['raw_rows'] == stats['retained_rows'] + sum(stats[n] for n in names)
    return out, stats


def run(raw, output, months=range(1, 13), fetch=False):
    raw, output = Path(raw), Path(output)
    raw.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    months = sorted(set(months))
    if not months or any(m not in range(1, 13) for m in months):
        raise ValueError('Months must be 1–12')
    manifest = output / 'manifest.json'
    manifest.unlink(missing_ok=True)
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(output/'cleaning.log', mode='w'), logging.StreamHandler()], force=True)
    zp = raw / 'taxi_zone_lookup.csv'
    if fetch:
        download(ZONE_URL, zp)
    zones = pd.read_csv(zp, usecols=['LocationID', 'Borough', 'Zone'])
    zones.LocationID = pd.to_numeric(zones.LocationID, errors='raise')
    if zones.isna().any().any() or zones.LocationID.duplicated().any() or not (zones.LocationID % 1 == 0).all():
        raise ValueError('Invalid lookup table')
    zones = zones.set_index('LocationID')
    if not zones.Borough.eq('Manhattan').any():
        raise ValueError('No Manhattan zones in lookup')
    sources = []
    for m in months:
        stem = f'yellow_tripdata_2024-{m:02d}'
        path = raw / (stem + '.parquet')
        csv = raw / (stem + '.csv')
        if not path.exists() and csv.exists():
            path = csv
        if fetch and not path.exists():
            download(BASE + stem + '.parquet', path)
        if not path.is_file():
            raise FileNotFoundError(path)
        sources.append((m, path))
    rows = []
    for m, path in sources:
        dest = output / f'manhattan_pickups_2024-{m:02d}.csv.gz'
        tmp = dest.with_suffix('.part')
        totals = {}
        first = True
        with __import__('gzip').open(tmp, 'wt', encoding='utf-8', newline='') as f:
            for frame in batches(path):
                cleaned, counts = clean_batch(frame, zones, m)
                cleaned.to_csv(f, index=False, header=first)
                first = False
                for k, v in counts.items():
                    totals[k] = totals.get(k, 0) + v
        if not totals.get('raw_rows') or not totals.get('retained_rows'):
            tmp.unlink(missing_ok=True)
            raise ValueError(f'Empty or no valid Manhattan pickups: {path}')
        tmp.replace(dest)
        rows.append({'month': f'2024-{m:02d}', 'source_file': path.name, **totals})
        logging.info('%s: %s', path.name, totals)
    pd.DataFrame(rows).to_csv(output/'cleaning_summary.csv', index=False)
    zones.loc[zones.Borough.eq('Manhattan')].reset_index().to_csv(output/'manhattan_zones.csv', index=False)
    manifest.write_text(json.dumps({'year': 2024, 'months_processed': months,
        'all_12_months_processed': months == list(range(1,13)),
        'coverage_verified': False, 'timestamp_basis': 'America/New_York local wall clock; DST fold unresolved',
        'duplicate_policy': 'retain identical pickup time/zone; no unique trip ID',
        'sources': [{'file': p.name, 'bytes': p.stat().st_size, 'url': BASE + f'yellow_tripdata_2024-{m:02d}.parquet' if p.suffix == '.parquet' else None} for m,p in sources],
        'lookup_url': ZONE_URL, 'processed_utc': datetime.now(timezone.utc).isoformat()}, indent=2), encoding='utf-8')
    return pd.DataFrame(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', default='data/raw')
    parser.add_argument('--output-dir', default='data/cleaned')
    parser.add_argument('--download', action='store_true', help='Download missing official files')
    parser.add_argument('--months', nargs='+', type=int, default=list(range(1,13)), help='Subset for testing only')
    args = parser.parse_args()
    run(args.raw_dir, args.output_dir, args.months, args.download)

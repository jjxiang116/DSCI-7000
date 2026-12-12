# -*- coding: utf-8 -*-
"""Team 15 数据处理与基线评价程序。

研究数据：2024 年纽约黄色出租车行程记录。
功能：清洗、区域—小时面板构建、独立验证、基线评价和自动化测试。
运行：python Team15_Member1_All_In_One.py --help
各模块使用独立命名空间，避免同名函数及配置相互覆盖。
"""
import sys
import argparse
import unittest
from pathlib import Path
from types import SimpleNamespace


# 一、数据清洗
def _create_cleaning():
    """Team 15｜成员1：2024 年 TLC 黄色出租车行程级数据清洗。
    本模块输出行程级数据，区域—小时聚合、覆盖判断和补零由后续面板模块完成。
    默认处理全年 12 个月；局部月份仅供测试，不得用作正式全年结果。
    """
    import argparse
    import gzip
    import hashlib
    import json
    import logging
    import shutil
    import sys
    import tempfile
    from datetime import datetime, timezone
    from pathlib import Path
    from urllib.request import urlopen

    import pandas as pd

    YEAR = 2024
    TZ = 'America/New_York'
    BASE = 'https://d37ci6vzurychx.cloudfront.net/trip-data/'
    ZONE_URL = 'https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv'
    FIELDS = ['tpep_pickup_datetime', 'PULocationID']
    OUT_FIELDS = FIELDS + ['LocationID', 'Borough', 'Zone', 'source_month']
    RULES = ['invalid_timestamp', 'outside_file_month', 'invalid_zone', 'outside_manhattan']
    DST_SPRING = pd.Timestamp('2024-03-10 02:00:00')
    DST_FALL = pd.Timestamp('2024-11-03 01:00:00')


    def utc_now():
        """记录实际发生的处理时间，统一使用 UTC。"""
        return datetime.now(timezone.utc).isoformat()


    def sha256_file(path):
        """分块计算文件指纹，不把大型 Parquet 整体读入内存。"""
        digest = hashlib.sha256()
        with Path(path).open('rb') as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b''):
                digest.update(chunk)
        return digest.hexdigest()


    def download(url, path):
        """只下载缺失文件；下载失败不保留半成品，成功后记录来源和时间。"""
        path = Path(path)
        if path.exists():
            return path
        tmp = path.with_name(path.name + '.part')
        receipt = path.with_name(path.name + '.download.json')
        try:
            with urlopen(url, timeout=120) as response, tmp.open('wb') as f:
                shutil.copyfileobj(response, f, length=1024 * 1024)
                headers = response.headers
                expected = headers.get('Content-Length')
                metadata = {'url': url, 'etag': headers.get('ETag'),
                            'last_modified_http': headers.get('Last-Modified')}
            if tmp.stat().st_size == 0 or (expected is not None and tmp.stat().st_size != int(expected)):
                raise IOError(f'下载文件长度异常：{path.name}')
            metadata.update(downloaded_utc=utc_now(), sha256=sha256_file(tmp))
            tmp.replace(path)
            receipt.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
        finally:
            tmp.unlink(missing_ok=True)
        return path


    def inspect_schema(path, required):
        """读取原始字段定义；CSV 没有声明类型，明确按文本读取。"""
        if path.suffix.lower() == '.csv':
            columns = pd.read_csv(path, nrows=0).columns
            schema = {col: 'CSV text (no declared schema)' for col in columns}
        elif path.suffix.lower() == '.parquet':
            import pyarrow as pa
            import pyarrow.parquet as pq
            raw_schema = pq.ParquetFile(path).schema_arrow
            schema = {field.name: str(field.type) for field in raw_schema}
            # Parquet 的时间字段必须是时间或字符串类型；不把数字误解释为纳秒时间戳。
            if FIELDS[0] in required and FIELDS[0] in schema:
                typ = raw_schema.field(FIELDS[0]).type
                if not (pa.types.is_timestamp(typ) or pa.types.is_string(typ) or pa.types.is_large_string(typ)):
                    raise ValueError(f'{path.name}：上车时间字段类型不支持：{typ}')
            if FIELDS[1] in required and FIELDS[1] in schema:
                typ = raw_schema.field(FIELDS[1]).type
                if not (pa.types.is_integer(typ) or pa.types.is_floating(typ) or pa.types.is_string(typ) or pa.types.is_large_string(typ)):
                    raise ValueError(f'{path.name}：区域字段类型不支持：{typ}')
        else:
            raise ValueError(f'不支持的文件格式：{path.name}')
        missing = set(required) - set(schema)
        if missing:
            raise ValueError(f'{path.name} 缺少必需字段：{sorted(missing)}')
        return {col: schema[col] for col in required}


    def source_record(path, month, url, required):
        """保存实际文件指纹及字段类型；没有可信下载记录时不虚构下载日期。"""
        digest = sha256_file(path)
        meta = {}
        receipt = path.with_name(path.name + '.download.json')
        if receipt.is_file():
            candidate = json.loads(receipt.read_text(encoding='utf-8'))
            if candidate.get('sha256') == digest:
                meta = candidate
        schema = inspect_schema(path, required)
        return {'month': month, 'source_file': path.name, 'source_format': path.suffix.lstrip('.'),
                'official_reference_url': url, 'recorded_download_url': meta.get('url'),
                'file_bytes': path.stat().st_size, 'sha256': digest,
                'downloaded_utc': meta.get('downloaded_utc'), 'http_etag': meta.get('etag'),
                'http_last_modified': meta.get('last_modified_http'),
                'raw_field_types': json.dumps(schema, ensure_ascii=False),
                'inspected_utc': utc_now(),
                'download_date_status': 'verified_receipt' if meta.get('downloaded_utc') else 'unknown'}


    def batches(path, batch_size):
        """只读取目标所需两列，分批处理，降低全年数据的内存占用。"""
        if path.suffix.lower() == '.csv':
            yield from pd.read_csv(path, usecols=FIELDS, dtype='string', chunksize=batch_size)
        else:
            import pyarrow.parquet as pq
            for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=FIELDS):
                yield batch.to_pandas()


    def load_zones(path):
        """校验区域对照表：编号必须为唯一整数，行政区和名称不能为空。"""
        cols = ['LocationID', 'Borough', 'Zone']
        # 保留区域表的 Unknown/NA 字面标签；拒绝空白名称。
        zones = pd.read_csv(path, usecols=cols, dtype='string', keep_default_na=False)
        ids = pd.to_numeric(zones['LocationID'], errors='coerce')
        if ids.isna().any() or not ids.mod(1).eq(0).all() or ids.duplicated().any():
            raise ValueError('区域对照表存在无效或重复编号')
        for col in ['Borough', 'Zone']:
            if zones[col].isna().any() or zones[col].str.strip().eq('').any():
                raise ValueError(f'区域对照表 {col} 存在空值')
            zones[col] = zones[col].str.strip()
        zones['LocationID'] = ids.astype('int64')
        zones = zones.set_index('LocationID').sort_index()
        if not zones['Borough'].eq('Manhattan').any():
            raise ValueError('区域对照表不含 Manhattan 区域')
        return zones


    def parse_local_time(values):
        """无时区时间按纽约本地墙钟解释；有统一时区的时间转成纽约本地时间。
        不猜测秋季重复小时的 UTC 时刻。混合时区/偏移无法安全解释时停止运行。
        """
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='In a future version of pandas, parsing datetimes with mixed time zones')
            times = pd.to_datetime(values, errors='coerce', format='mixed')
        if not pd.api.types.is_datetime64_any_dtype(times.dtype):
            raise ValueError('时间字段混合时区或偏移，需先核对数据来源，不可直接猜测本地时间')
        if times.dt.tz is not None:
            times = times.dt.tz_convert(TZ).dt.tz_localize(None)
        return times


    def clean_batch(frame, zones, month):
        """依序剔除四类异常，同一行只计入首次命中的剔除原因。"""
        times = parse_local_time(frame[FIELDS[0]])
        ids = pd.to_numeric(frame[FIELDS[1]], errors='coerce')
        start = pd.Timestamp(YEAR, month, 1)
        end = start + pd.offsets.MonthBegin(1)
        manhattan = zones.index[zones['Borough'].eq('Manhattan')]
        masks = [times.isna(), ~times.between(start, end, inclusive='left'),
                 ids.isna() | ~ids.isin(zones.index), ~ids.isin(manhattan)]
        # 原始字段缺失数允许相互重叠，不属于四类互斥剔除总数。
        stats = {'raw_rows': len(frame), 'missing_pickup_raw': int(frame[FIELDS[0]].isna().sum()),
                 'missing_zone_raw': int(frame[FIELDS[1]].isna().sum())}
        keep = pd.Series(True, index=frame.index)
        for name, mask in zip(RULES, masks):
            mask = mask.fillna(True).astype(bool)
            stats[name] = int((keep & mask).sum())
            keep &= ~mask
        out = pd.DataFrame({FIELDS[0]: times[keep], FIELDS[1]: ids[keep].astype('int64')})
        # 不按相同时间和区域去重：这些记录可能来自不同车辆或订单。
        out['LocationID'] = out['PULocationID']
        out['Borough'] = 'Manhattan'
        out['Zone'] = out['LocationID'].map(zones['Zone'])
        out['source_month'] = f'{YEAR}-{month:02d}'
        stats['retained_rows'] = len(out)
        # 特殊小时只审计，不在本阶段扣除；面板阶段统一标记和排除。
        hours = out[FIELDS[0]].dt.floor('h')
        stats['dst_spring_retained_rows'] = int(hours.eq(DST_SPRING).sum())
        stats['dst_fall_retained_rows'] = int(hours.eq(DST_FALL).sum())
        if stats['raw_rows'] != stats['retained_rows'] + sum(stats[k] for k in RULES):
            raise RuntimeError('清洗记录数不守恒')
        return out[OUT_FIELDS], stats


    def run(raw, output, months=range(1, 13), fetch=False, batch_size=250_000):
        """完整执行清洗；仅在全部月份成功后发布结果及完成清单。"""
        raw, output = Path(raw), Path(output)
        months = sorted(set(months))
        if not months or any(m not in range(1, 13) for m in months) or batch_size < 1:
            raise ValueError('月份必须在 1–12 内，且批大小必须为正整数')
        raw.mkdir(parents=True, exist_ok=True)
        output.mkdir(parents=True, exist_ok=True)
        # 不覆盖旧结果，避免把本次失败与上次成功的文件混合。
        if any(output.iterdir()):
            raise FileExistsError(f'输出目录必须为空：{output}；请选择新目录')
        stage = Path(tempfile.mkdtemp(prefix='.stage_', dir=output))
        logger = logging.getLogger('team15_cleaning')
        logger.setLevel(logging.INFO)
        logger.propagate = False
        handler = logging.FileHandler(stage / 'cleaning.log', encoding='utf-8')
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(handler)
        try:
            started = utc_now()
            zp = raw / 'taxi_zone_lookup.csv'
            if fetch:
                download(ZONE_URL, zp)
            zones = load_zones(zp)
            source_meta = [source_record(zp, 'lookup', ZONE_URL, ['LocationID', 'Borough', 'Zone'])]
            sources = []
            # 先核对所有输入文件，避免处理到年底才发现缺少月份。
            for m in months:
                stem = f'yellow_tripdata_{YEAR}-{m:02d}'
                path = raw / (stem + '.parquet')
                csv_path = raw / (stem + '.csv')
                if not path.is_file() and csv_path.is_file():
                    path = csv_path
                if fetch and not path.is_file():
                    download(BASE + stem + '.parquet', path)
                if not path.is_file():
                    raise FileNotFoundError(f'缺少月份文件：{path}')
                source_meta.append(source_record(path, f'{YEAR}-{m:02d}', BASE + stem + '.parquet', FIELDS))
                sources.append((m, path))
            rows = []
            for m, path in sources:
                totals = {}
                dest = stage / f'manhattan_pickups_{YEAR}-{m:02d}.csv.gz'
                with gzip.open(dest, 'wt', encoding='utf-8', newline='') as f:
                    # 预先写入列名，分批追加时不重复写表头。
                    pd.DataFrame(columns=OUT_FIELDS).to_csv(f, index=False)
                    for frame in batches(path, batch_size):
                        cleaned, counts = clean_batch(frame, zones, m)
                        # 固定时间文本格式，避免不同批次的整点/小数秒格式不一致。
                        stamp = cleaned[FIELDS[0]]
                        cleaned[FIELDS[0]] = stamp.dt.strftime('%Y-%m-%d %H:%M:%S.%f') + stamp.dt.nanosecond.astype(str).str.zfill(3)
                        cleaned.to_csv(f, index=False, header=False)
                        for key, val in counts.items():
                            totals[key] = totals.get(key, 0) + val
                if not totals.get('raw_rows') or not totals.get('retained_rows'):
                    raise ValueError(f'月份为空或无有效曼哈顿行程：{path.name}')
                if totals['raw_rows'] != totals['retained_rows'] + sum(totals[k] for k in RULES):
                    raise RuntimeError(f'月度记录数不守恒：{path.name}')
                rows.append({'month': f'{YEAR}-{m:02d}', 'source_file': path.name, **totals})
                logger.info('%s：%s', path.name, totals)
                print(f'{path.name}：原始 {totals["raw_rows"]}，保留 {totals["retained_rows"]}')
            summary = pd.DataFrame(rows)
            summary.to_csv(stage / 'cleaning_summary.csv', index=False)
            pd.DataFrame(source_meta).to_csv(stage / 'data_source_manifest.csv', index=False)
            manhattan = zones.loc[zones['Borough'].eq('Manhattan')].reset_index()
            manhattan.to_csv(stage / 'manhattan_zones.csv', index=False)
            # 二次核对输入指纹，避免清洗过程中原始文件被替换。
            for record, path in zip(source_meta, [zp] + [p for _, p in sources]):
                if sha256_file(path) != record['sha256']:
                    raise RuntimeError(f'处理期间输入文件发生改变：{path.name}')
            full_year = months == list(range(1, 13))
            logger.info('全部指定月份完成；全年=%s；曼哈顿区域数=%d；覆盖完整性尚未验证', full_year, len(manhattan))
            handler.close()
            logger.removeHandler(handler)
            try:
                from importlib.metadata import version, PackageNotFoundError
                try:
                    arrow_version = version('pyarrow')
                except PackageNotFoundError:
                    arrow_version = None
            except ImportError:
                arrow_version = None
            manifest = {'year': YEAR, 'months_processed': months, 'all_12_months_processed': full_year,
                        'coverage_verified': False, 'timestamp_basis': f'{TZ} local wall clock; DST fold unresolved',
                        'duplicate_policy': 'retain identical pickup time/zone; no unique trip ID',
                        'full_row_duplicate_audit': False,
                        'sources': source_meta, 'lookup_url': ZONE_URL,
                        'manhattan_zone_count': len(manhattan),
                        'counts': {k: int(summary[k].sum()) for k in ['raw_rows', *RULES, 'retained_rows', 'dst_spring_retained_rows', 'dst_fall_retained_rows']},
                        'outputs': {p.name: sha256_file(p) for p in sorted(stage.iterdir())},
                        'python': sys.version.split()[0], 'pandas': pd.__version__, 'pyarrow': arrow_version,
                        'started_utc': started, 'processed_utc': utc_now()}
            (stage / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
            # 完成标志最后发布；下游只有在 manifest.json 存在时才能消费结果。
            for path in sorted(stage.iterdir()):
                if path.name != 'manifest.json':
                    path.replace(output / path.name)
            (stage / 'manifest.json').replace(output / 'manifest.json')
            return summary
        except Exception:
            if handler in logger.handlers:
                logger.exception('清洗失败，未生成成功清单')
                handler.close()
                logger.removeHandler(handler)
            (output / 'manifest.json').unlink(missing_ok=True)
            if (stage / 'cleaning.log').exists():
                shutil.copyfile(stage / 'cleaning.log', output / 'cleaning_failed.log')
            raise
        finally:
            if handler in logger.handlers:
                logger.removeHandler(handler)
                handler.close()
            shutil.rmtree(stage, ignore_errors=True)

    def cli(argv=None):
        parser = argparse.ArgumentParser(description='一、数据清洗')
        parser.add_argument('--raw-dir', default='data/raw', help='原始数据目录')
        parser.add_argument('--output-dir', default='data/cleaned', help='新的空输出目录')
        parser.add_argument('--download', action='store_true', help='下载缺失的官方文件')
        parser.add_argument('--months', nargs='+', type=int, default=list(range(1, 13)), help='指定月份，仅用于局部测试')
        parser.add_argument('--batch-size', type=int, default=250_000, help='每批处理行数')
        args = parser.parse_args(argv)
        run(args.raw_dir, args.output_dir, args.months, args.download, args.batch_size)

    return SimpleNamespace(YEAR=YEAR, TZ=TZ, BASE=BASE, ZONE_URL=ZONE_URL, FIELDS=FIELDS, OUT_FIELDS=OUT_FIELDS, RULES=RULES, DST_SPRING=DST_SPRING, DST_FALL=DST_FALL, utc_now=utc_now, sha256_file=sha256_file, download=download, inspect_schema=inspect_schema, source_record=source_record, batches=batches, load_zones=load_zones, parse_local_time=parse_local_time, clean_batch=clean_batch, run=run, cli=cli)


cleaning = _create_cleaning()


# 二、区域—小时面板构建
def _create_panel():
    """Team 15｜成员1：2024 年曼哈顿区域—小时面板构建。
    输入为第二阶段成功发布的完整清洗目录，输出兼容组内基线评价模块。
    覆盖筛查采用训练期同星期、同钟点的总量中位数；低于其 10% 的小时标为缺失。
    该规则是异常筛查代理，不是原始数据完整性的证明。
    """
    import argparse
    import hashlib
    import json
    import logging
    import shutil
    import sys
    import tempfile
    from datetime import datetime, timezone
    from pathlib import Path

    import numpy as np
    import pandas as pd

    YEAR = 2024
    TZ = 'America/New_York'
    KEYS = ['LocationID', 'pickup_hour']
    RULES = ['invalid_timestamp', 'outside_file_month', 'invalid_zone', 'outside_manhattan']
    DST_SPRING = pd.Timestamp('2024-03-10 02:00:00')
    DST_FALL = pd.Timestamp('2024-11-03 01:00:00')
    SPLITS = {'train': ('2024-01-01', '2024-10-01'),
              'val': ('2024-10-01', '2024-11-01'),
              'test': ('2024-11-01', '2025-01-01')}


    def sha256_file(path):
        """分块读取，避免对大型清洗文件一次性分配内存。"""
        digest = hashlib.sha256()
        with Path(path).open('rb') as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(block)
        return digest.hexdigest()


    def utc_now():
        return datetime.now(timezone.utc).isoformat()


    def integer_series(values, label):
        """不允许小数、无穷值、缺失或无法解析的区域编号/计数。"""
        x = pd.to_numeric(values, errors='coerce')
        if x.isna().any() or not np.isfinite(x.to_numpy(dtype=float)).all() or not x.mod(1).eq(0).all():
            raise ValueError(f'{label} 含非整数或缺失值')
        return x.astype('int64')


    def load_inputs(cleaned_dir):
        """核对第二阶段成功清单、输出指纹、全年月份与逐月数量守恒。"""
        root = Path(cleaned_dir)
        manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
        if (manifest.get('year') != YEAR or manifest.get('all_12_months_processed') is not True
                or manifest.get('months_processed') != list(range(1, 13))):
            raise ValueError('仅接受第二阶段完整 2024 年 12 个月成功清单')
        if manifest.get('timestamp_basis') != f'{TZ} local wall clock; DST fold unresolved':
            raise ValueError('清洗时间口径与面板协议不一致')
        names = ['cleaning_summary.csv', 'manhattan_zones.csv', 'data_source_manifest.csv']
        names += [f'manhattan_pickups_2024-{m:02d}.csv.gz' for m in range(1, 13)]
        for name in names:
            path = root / name
            if not path.is_file() or sha256_file(path) != manifest.get('outputs', {}).get(name):
                raise ValueError(f'输入缺失或文件指纹不匹配：{name}')
        zones = pd.read_csv(root / 'manhattan_zones.csv', dtype={'Borough': 'string', 'Zone': 'string'})
        zones['LocationID'] = integer_series(zones['LocationID'], '区域编号')
        if (zones.empty or zones['LocationID'].duplicated().any() or zones['LocationID'].le(0).any()
                or not zones['Borough'].eq('Manhattan').fillna(False).all()
                or zones['Zone'].isna().any() or zones['Zone'].str.strip().eq('').any()
                or len(zones) != manifest.get('manhattan_zone_count')):
            raise ValueError('曼哈顿区域对照表异常或与清单不一致')
        summary = pd.read_csv(root / 'cleaning_summary.csv', dtype={'month': 'string'})
        months = [f'2024-{m:02d}' for m in range(1, 13)]
        if sorted(summary['month'].tolist()) != months:
            raise ValueError('清洗统计月份缺失或重复')
        summary = summary.set_index('month').sort_index()
        for col in ['raw_rows', *RULES, 'retained_rows', 'dst_spring_retained_rows', 'dst_fall_retained_rows']:
            summary[col] = integer_series(summary[col], col)
            if summary[col].lt(0).any() or int(summary[col].sum()) != manifest.get('counts', {}).get(col):
                raise ValueError(f'清洗统计与清单不一致：{col}')
        if not summary['raw_rows'].eq(summary['retained_rows'] + summary[RULES].sum(axis=1)).all():
            raise ValueError('清洗统计数量不守恒')
        if summary['retained_rows'].le(0).any():
            raise ValueError('存在空月份，不能作为正常零值补齐')
        return manifest, zones.sort_values('LocationID'), summary, names


    def aggregate(root, zones, summary, batch_size, logger):
        """分月、分块计数，再合并小规模区域—小时索引；不按时间和区域去重。"""
        monthly = []
        valid_zones = set(zones['LocationID'])
        for month, row in summary.iterrows():
            path = root / f'manhattan_pickups_{month}.csv.gz'
            pieces, retained, spring, fall = [], 0, 0, 0
            for batch in pd.read_csv(path, usecols=['tpep_pickup_datetime', 'PULocationID', 'LocationID', 'source_month'],
                                     dtype={'tpep_pickup_datetime': 'string', 'source_month': 'string'}, chunksize=batch_size):
                times = pd.to_datetime(batch['tpep_pickup_datetime'], format='%Y-%m-%d %H:%M:%S.%f', errors='raise')
                if times.isna().any() or times.dt.tz is not None:
                    raise ValueError(f'{month}：清洗时间应为非空、无时区的本地时间')
                start = pd.Timestamp(month + '-01')
                end = start + pd.offsets.MonthBegin(1)
                ids = integer_series(batch['LocationID'], 'LocationID')
                pu = integer_series(batch['PULocationID'], 'PULocationID')
                if not (times.ge(start) & times.lt(end)).all() or not batch['source_month'].eq(month).fillna(False).all():
                    raise ValueError(f'{month}：行程与所属月份不一致')
                if not ids.isin(valid_zones).all() or not ids.eq(pu).all():
                    raise ValueError(f'{month}：存在未映射区域或区域编号不一致')
                hours = times.dt.floor('h')
                retained += len(batch)
                spring += int(hours.eq(DST_SPRING).sum())
                fall += int(hours.eq(DST_FALL).sum())
                pieces.append(pd.DataFrame({'LocationID': ids, 'pickup_hour': hours}).groupby(KEYS).size())
            if (retained, spring, fall) != tuple(int(row[c]) for c in ['retained_rows', 'dst_spring_retained_rows', 'dst_fall_retained_rows']):
                raise ValueError(f'{month}：读取计数或 DST 审计数与清洗统计不一致')
            monthly.append(pd.concat(pieces).groupby(level=[0, 1]).sum())
            logger.info('%s 聚合完成，保留行程=%s，DST春=%s，DST秋=%s', month, retained, spring, fall)
        return pd.concat(monthly).groupby(level=[0, 1]).sum()


    def read_known_gaps(path, hours):
        """可选外部覆盖中断证据：仅接受整点、全年内的本地时间及非空原因。"""
        if path is None:
            return {}
        df = pd.read_csv(path, dtype='string')
        t = pd.to_datetime(df['pickup_hour'], format='%Y-%m-%d %H:%M:%S', errors='raise')
        if (t.isna().any() or t.duplicated().any() or not t.isin(hours).all()
                or df['reason'].isna().any() or df['reason'].str.strip().eq('').any()):
            raise ValueError('外部覆盖异常清单存在无效、重复时间或空原因')
        return dict(zip(t, df['reason']))


    def coverage_table(raw_counts, hours, known_gaps, ratio=0.1, reference='train', min_reference=4):
        """按本地小时汇总全曼哈顿总量，筛查覆盖异常。
        默认仅用训练期建立参照，不利用验证/测试分布拟合阈值；全年参照选项用于口径对比。
        春季不存在/秋季重复时标签不参与参照计算。外部确认中断同样不参与。
        """
        cov = pd.DataFrame({'pickup_hour': hours, 'observed_total': raw_counts.groupby('pickup_hour').sum().reindex(hours, fill_value=0).to_numpy()})
        cov['dow'] = cov['pickup_hour'].dt.dayofweek
        cov['hour'] = cov['pickup_hour'].dt.hour
        cov['split'] = pd.cut(cov['pickup_hour'], bins=pd.to_datetime(['2024-01-01', '2024-10-01', '2024-11-01', '2025-01-01']), labels=list(SPLITS), right=False).astype(str)
        cov['dst_affected'] = cov['pickup_hour'].isin([DST_SPRING, DST_FALL])
        cov['known_gap_reason'] = cov['pickup_hour'].map(known_gaps).fillna('')
        ref_mask = ~cov['dst_affected'] & cov['known_gap_reason'].eq('')
        if reference == 'train':
            ref_mask &= cov['split'].eq('train')
        ref = cov.loc[ref_mask].groupby(['dow', 'hour'])['observed_total'].agg(reference_median='median', reference_n='size').reset_index()
        cov = cov.merge(ref, on=['dow', 'hour'], how='left', validate='many_to_one')
        cov['reference_n'] = cov['reference_n'].fillna(0).astype(int)
        cov['threshold'] = ratio * cov['reference_median']
        # 参照不足或中位数为零时不能判定该钟点正常覆盖，保守地标为缺失。
        insufficient = cov['reference_n'].lt(min_reference) | cov['reference_median'].isna() | cov['reference_median'].le(0)
        cov['status'] = np.select([
            cov['pickup_hour'].eq(DST_SPRING), cov['pickup_hour'].eq(DST_FALL),
            cov['known_gap_reason'].ne(''), cov['observed_total'].eq(0), insufficient,
            cov['observed_total'].lt(cov['threshold'])],
            ['dst_nonexistent', 'dst_ambiguous', 'known_gap', 'zero_citywide', 'insufficient_reference', 'low_volume'], default='usable_proxy')
        cov['coverage_flag'] = np.where(cov['dst_affected'], 'dst_excluded', np.where(cov['status'].eq('usable_proxy'), 'usable_proxy', 'missing'))
        return cov


    def build_sample_flow(summary, panel, cov, zones):
        """不同统计单位分别列出；有效目标样本不冒充特征完整或最终共同测试样本。"""
        rows = []
        def add(metric, unit, count, split='all'):
            rows.append({'split': split, 'metric': metric, 'unit': unit, 'count': int(count)})
        for col in ['raw_rows', *RULES, 'retained_rows', 'dst_spring_retained_rows', 'dst_fall_retained_rows']:
            add(col, 'trip', summary[col].sum())
        add('manhattan_zone_count', 'zone', len(zones))
        for split in ['all', *SPLITS]:
            p = panel if split == 'all' else panel[panel['split'].eq(split)]
            c = cov if split == 'all' else cov[cov['split'].eq(split)]
            missing = c['coverage_flag'].eq('missing')
            dst = c['dst_affected']
            add('hour_labels', 'hour_label', len(c), split)
            add('panel_rows', 'zone_hour', len(p), split)
            add('coverage_missing_hours', 'hour_label', missing.sum(), split)
            add('coverage_missing_rows', 'zone_hour', (p['coverage_flag'] == 'missing').sum(), split)
            add('dst_hours', 'hour_label', dst.sum(), split)
            add('dst_rows', 'zone_hour', p['dst_affected'].sum(), split)
            add('valid_target_rows', 'zone_hour', p['pickup_count'].notna().sum(), split)
            add('valid_zero_rows', 'zone_hour', p['pickup_count'].eq(0).sum(), split)
            add('observed_trips_before_mask', 'trip', p['observed_count'].sum(), split)
            add('observed_trips_masked', 'trip', p.loc[p['pickup_count'].isna(), 'observed_count'].sum(), split)
        return pd.DataFrame(rows)


    def run(cleaned_dir, output_dir, ratio=0.1, reference='train', min_reference=4, batch_size=250_000, known_gap_file=None):
        """构建面板，校验数量守恒，成功后发布带指纹的输出；失败保留日志。"""
        if not 0 < ratio < 1 or reference not in ('train', 'full_year') or min_reference < 1 or batch_size < 1:
            raise ValueError('覆盖筛查参数无效')
        root, out = Path(cleaned_dir), Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise FileExistsError('输出目录必须为空，以免覆盖原有结果')
        stage = Path(tempfile.mkdtemp(prefix='.stage_', dir=out))
        logger = logging.getLogger('team15_panel')
        logger.setLevel(logging.INFO)
        logger.propagate = False
        handler = logging.FileHandler(stage / 'panel.log', encoding='utf-8')
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(handler)
        try:
            started = utc_now()
            input_hash = sha256_file(root / 'manifest.json')
            manifest, zones, summary, names = load_inputs(root)
            hours = pd.date_range('2024-01-01', '2024-12-31 23:00:00', freq='h')
            local = hours.tz_localize(TZ, nonexistent='NaT', ambiguous='NaT')
            if set(hours[local.isna()]) != {DST_SPRING, DST_FALL} or len(hours) != 8784:
                raise RuntimeError('2024 年本地小时或 DST 标签与预期不符')
            aggregated = aggregate(root, zones, summary, batch_size, logger)
            # 完整索引必须包括对照表内从未出现行程的区域，不只取观测区域。
            index = pd.MultiIndex.from_product([zones['LocationID'], hours], names=KEYS)
            observed = aggregated.reindex(index, fill_value=0).astype('int64').rename('observed_count')
            if int(observed.sum()) != int(summary['retained_rows'].sum()):
                raise RuntimeError('聚合前后保留行程数不守恒')
            gap_hash = sha256_file(known_gap_file) if known_gap_file else None
            gaps = read_known_gaps(known_gap_file, hours)
            cov = coverage_table(observed, hours, gaps, ratio, reference, min_reference)
            panel = observed.reset_index().merge(cov[['pickup_hour', 'split', 'dst_affected', 'coverage_flag', 'status']], on='pickup_hour', validate='many_to_one')
            # 只有通过覆盖代理筛查的小时才允许补零，其他小时所有区域均缺失。
            panel['pickup_count'] = panel['observed_count'].astype(float).where(panel['coverage_flag'].eq('usable_proxy'))
            panel = panel[[*KEYS, 'pickup_count', 'observed_count', 'split', 'dst_affected', 'coverage_flag', 'status']]
            if len(panel) != len(zones)*len(hours) or panel.duplicated(KEYS).any():
                raise RuntimeError('面板索引不完整或重复')
            if any(panel.loc[panel['split'].eq(s), 'pickup_count'].notna().sum() == 0 for s in SPLITS):
                raise ValueError('存在无有效目标的时间分割，请检查数据覆盖和参照规则')
            flow = build_sample_flow(summary, panel, cov, zones)
            # 再核对输入指纹，确保处理期间未被更改。
            if sha256_file(root / 'manifest.json') != input_hash or any(sha256_file(root / n) != manifest['outputs'][n] for n in names):
                raise RuntimeError('运行期间第二阶段输入发生改变')
            if known_gap_file and sha256_file(known_gap_file) != gap_hash:
                raise RuntimeError('运行期间外部覆盖记录发生改变')
            panel.to_csv(stage / 'zone_hour_panel.csv', index=False, date_format='%Y-%m-%d %H:%M:%S')
            cov.to_csv(stage / 'coverage_flag.csv', index=False, date_format='%Y-%m-%d %H:%M:%S')
            flow.to_csv(stage / 'sample_flow.csv', index=False)
            zones.to_csv(stage / 'manhattan_zones.csv', index=False)
            if known_gap_file:
                shutil.copyfile(known_gap_file, stage / 'known_gaps.csv')
            logger.info('完成：区域=%d，行数=%d，有效目标=%d，覆盖缺失小时=%d；覆盖仅为代理筛查', len(zones), len(panel), panel['pickup_count'].notna().sum(), cov['coverage_flag'].eq('missing').sum())
            handler.close()
            logger.removeHandler(handler)
            meta = {'year': YEAR, 'input_manifest_sha256': input_hash, 'input_dir': str(root.resolve()),
                    'coverage_verified': False, 'coverage_reference': reference, 'coverage_ratio': ratio,
                    'min_reference_hours': min_reference, 'known_gap_sha256': gap_hash,
                    'timestamp_basis': manifest['timestamp_basis'], 'dst_labels': [str(DST_SPRING), str(DST_FALL)],
                    'counts': {'zones': len(zones), 'hour_labels': len(hours), 'panel_rows': len(panel),
                               'retained_trips': int(observed.sum()), 'valid_target_rows': int(panel['pickup_count'].notna().sum()),
                               'coverage_missing_hours': int(cov['coverage_flag'].eq('missing').sum())},
                    'python': sys.version.split()[0], 'pandas': pd.__version__, 'numpy': np.__version__,
                    'started_utc': started, 'completed_utc': utc_now(),
                    'outputs': {p.name: sha256_file(p) for p in stage.iterdir()}}
            (stage / 'panel_manifest.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
            for path in stage.iterdir():
                if path.name != 'panel_manifest.json':
                    path.replace(out / path.name)
            (stage / 'panel_manifest.json').replace(out / 'panel_manifest.json')
            return meta
        except Exception:
            if handler in logger.handlers:
                logger.exception('面板构建失败，未发布成功清单')
                handler.close()
                logger.removeHandler(handler)
            (out / 'panel_manifest.json').unlink(missing_ok=True)
            if (stage / 'panel.log').exists():
                shutil.copyfile(stage / 'panel.log', out / 'panel_failed.log')
            raise
        finally:
            if handler in logger.handlers:
                logger.removeHandler(handler)
                handler.close()
            shutil.rmtree(stage, ignore_errors=True)

    def cli(argv=None):
        parser = argparse.ArgumentParser(description='二、区域—小时面板构建')
        parser.add_argument('--cleaned-dir', default='data/cleaned', help='第二阶段成功清洗目录')
        parser.add_argument('--output-dir', default='data/panel', help='新的空面板目录')
        parser.add_argument('--ratio', type=float, default=0.1, help='覆盖异常阈值比例，默认10%%')
        parser.add_argument('--reference', choices=['train', 'full_year'], default='train', help='参照期；默认训练期，全年参照仅用于口径对比')
        parser.add_argument('--min-reference', type=int, default=4, help='同星期同钟点最少参照小时数')
        parser.add_argument('--batch-size', type=int, default=250_000, help='逐批读取行程数量')
        parser.add_argument('--known-gap-file', help='可选覆盖中断证据 CSV：pickup_hour,reason')
        args = parser.parse_args(argv)
        result = run(args.cleaned_dir, args.output_dir, args.ratio, args.reference, args.min_reference, args.batch_size, args.known_gap_file)
        print(json.dumps(result['counts'], ensure_ascii=False, indent=2))

    return SimpleNamespace(YEAR=YEAR, TZ=TZ, KEYS=KEYS, RULES=RULES, DST_SPRING=DST_SPRING, DST_FALL=DST_FALL, SPLITS=SPLITS, sha256_file=sha256_file, utc_now=utc_now, integer_series=integer_series, load_inputs=load_inputs, aggregate=aggregate, read_known_gaps=read_known_gaps, coverage_table=coverage_table, build_sample_flow=build_sample_flow, run=run, cli=cli)


panel = _create_panel()


# 三、独立数据验证
def _create_validator():
    """Team 15｜独立检查面板文件、覆盖规则、样本数量及基线输入接口。
    验证的是数据与约定的一致性，不代表原始 TLC 数据覆盖已获得独立证明。
    """
    import argparse
    import hashlib
    import json
    from datetime import datetime, timezone
    from pathlib import Path

    import numpy as np
    import pandas as pd

    KEYS = ['LocationID', 'pickup_hour']
    RULES = ['invalid_timestamp', 'outside_file_month', 'invalid_zone', 'outside_manhattan']


    def require(condition, message):
        """显式抛出异常，不依赖可被 Python -O 关闭的 assert。"""
        if not bool(condition):
            raise ValueError(message)


    def sha256_file(path):
        digest = hashlib.sha256()
        with Path(path).open('rb') as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b''):
                digest.update(chunk)
        return digest.hexdigest()


    def equal_number(a, b):
        """允许同位置 NaN；数值比较采用很小的浮点容差。"""
        return np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=1e-10, atol=1e-10, equal_nan=True)


    def integer_column(s):
        return s.notna().all() and np.isfinite(s.to_numpy(dtype=float)).all() and s.mod(1).eq(0).all()


    def validate(panel_dir, cleaned_dir):
        root, source = Path(panel_dir), Path(cleaned_dir)
        m = json.loads((root / 'panel_manifest.json').read_text(encoding='utf-8'))
        clean = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
        require(m['year'] == 2024 and clean['year'] == 2024 and clean['months_processed'] == list(range(1, 13)) and clean['all_12_months_processed'] is True, '全年清单错误')
        require(m['input_manifest_sha256'] == sha256_file(source / 'manifest.json'), '上游清单指纹改变')
        require(m['coverage_verified'] is False, '不能声称真实覆盖已证实')
        require(m['coverage_reference'] in ('train', 'full_year') and 0 < m['coverage_ratio'] < 1 and m['min_reference_hours'] >= 1, '覆盖参数异常')
        required = {'zone_hour_panel.csv', 'coverage_flag.csv', 'sample_flow.csv', 'manhattan_zones.csv', 'panel.log'}
        require(required.issubset(m['outputs']), '输出清单缺文件')
        for name, digest in m['outputs'].items():
            require(sha256_file(root / name) == digest, f'面板输出指纹错误：{name}')
        for name in ['cleaning_summary.csv', 'manhattan_zones.csv', 'data_source_manifest.csv'] + [f'manhattan_pickups_2024-{i:02d}.csv.gz' for i in range(1, 13)]:
            require(sha256_file(source / name) == clean['outputs'][name], f'上游输出指纹错误：{name}')
        # 独立构建全年本地小时索引，校验两个 DST 标签，而不是把 UTC 小时当作本地小时。
        hours = pd.date_range('2024-01-01', '2024-12-31 23:00:00', freq='h')
        local = hours.tz_localize('America/New_York', ambiguous='NaT', nonexistent='NaT')
        dst = hours[local.isna()]
        require(len(hours) == 8784 and list(map(str, dst)) == m['dst_labels'], 'DST 标签不一致')
        zones = pd.read_csv(source / 'manhattan_zones.csv')
        saved_zones = pd.read_csv(root / 'manhattan_zones.csv')
        require(integer_column(zones['LocationID']) and zones['LocationID'].gt(0).all() and not zones['LocationID'].duplicated().any() and zones['Borough'].eq('Manhattan').all(), '区域表错误')
        require(saved_zones.sort_values('LocationID').reset_index(drop=True).equals(zones.sort_values('LocationID').reset_index(drop=True)), '区域映射被改变')
        p = pd.read_csv(root / 'zone_hour_panel.csv', parse_dates=['pickup_hour'])
        c = pd.read_csv(root / 'coverage_flag.csv', parse_dates=['pickup_hour'], keep_default_na=False, na_values={'reference_median':[''], 'threshold':['']})
        require(integer_column(p['LocationID']) and not p.duplicated(KEYS).any(), '区域—小时键非法或重复')
        expected = pd.MultiIndex.from_product([sorted(zones['LocationID']), hours], names=KEYS)
        p = p.set_index(KEYS).sort_index()
        require(p.index.equals(expected), '完整区域—小时索引错误')
        require(pd.DatetimeIndex(c['pickup_hour']).equals(hours), '覆盖表小时索引错误')
        c = c.set_index('pickup_hour')
        require(integer_column(p['observed_count']) and p['observed_count'].ge(0).all(), '观测量非非负整数')
        total = p['observed_count'].groupby(level='pickup_hour').sum()
        require(equal_number(total, c['observed_total']), '覆盖表与面板观测总量不一致')
        # 从上游清洗统计核对每月行程数及 DST 行程数，不把掩蔽后的目标和原始记录混淆。
        summary = pd.read_csv(source / 'cleaning_summary.csv').set_index('month').sort_index()
        require(list(summary.index) == [f'2024-{i:02d}' for i in range(1, 13)], '清洗统计月份错误')
        require(summary['raw_rows'].eq(summary['retained_rows'] + summary[RULES].sum(axis=1)).all(), '清洗数量不守恒')
        require(equal_number(total.groupby(total.index.strftime('%Y-%m')).sum(), summary['retained_rows']), '每月聚合数量不守恒')
        require(int(total.loc[dst[0]]) == summary['dst_spring_retained_rows'].sum() and int(total.loc[dst[1]]) == summary['dst_fall_retained_rows'].sum(), 'DST 行程审计不守恒')
        for col in ['raw_rows', *RULES, 'retained_rows', 'dst_spring_retained_rows', 'dst_fall_retained_rows']:
            require(int(summary[col].sum()) == clean['counts'][col], f'清洗清单计数不一致：{col}')
        # 独立按每个星期/钟点组合计算参照期中位数和样本数。
        gap_reasons = {}
        if m['known_gap_sha256'] is not None:
            require(sha256_file(root/'known_gaps.csv') == m['known_gap_sha256'], '外部覆盖清单指纹错误')
            gaps = pd.read_csv(root/'known_gaps.csv', parse_dates=['pickup_hour'])
            require(not gaps['pickup_hour'].duplicated().any() and gaps['pickup_hour'].isin(hours).all() and gaps['reason'].notna().all(), '外部覆盖清单无效')
            gap_reasons = dict(zip(gaps['pickup_hour'], gaps['reason']))
        expected_reasons = pd.Series([gap_reasons.get(t, '') for t in hours], index=hours)
        require(c['known_gap_reason'].tolist() == expected_reasons.tolist(), '外部覆盖原因未正确传递')
        ref = total[~total.index.isin(dst) & ~total.index.isin(gap_reasons)]
        if m['coverage_reference'] == 'train':
            ref = ref[ref.index < pd.Timestamp('2024-10-01')]
        groups = ref.groupby([ref.index.dayofweek, ref.index.hour])
        medians, ns = groups.median().to_dict(), groups.size().to_dict()
        med = np.array([medians.get((t.dayofweek, t.hour), np.nan) for t in hours])
        n = np.array([ns.get((t.dayofweek, t.hour), 0) for t in hours])
        threshold = med * m['coverage_ratio']
        require(equal_number(med, c['reference_median']) and equal_number(n, c['reference_n']) and equal_number(threshold, c['threshold']), '覆盖参照/阈值不正确')
        require(equal_number(hours.dayofweek, c['dow']) and equal_number(hours.hour, c['hour']), '星期或小时字段不一致')
        statuses = []
        # 逐小时重新判定优先级，独立复核覆盖表与所有区域的目标值。
        for i, t in enumerate(hours):
            if t == dst[0]: status = 'dst_nonexistent'
            elif t == dst[1]: status = 'dst_ambiguous'
            elif t in gap_reasons: status = 'known_gap'
            elif total.loc[t] == 0: status = 'zero_citywide'
            elif n[i] < m['min_reference_hours'] or not np.isfinite(med[i]) or med[i] <= 0: status = 'insufficient_reference'
            elif total.loc[t] < threshold[i]: status = 'low_volume'
            else: status = 'usable_proxy'
            statuses.append(status)
        require(c['status'].tolist() == statuses, '覆盖状态不正确')
        flags = np.where(hours.isin(dst), 'dst_excluded', np.where(np.array(statuses)=='usable_proxy', 'usable_proxy', 'missing'))
        splits = np.where(hours < pd.Timestamp('2024-10-01'), 'train', np.where(hours < pd.Timestamp('2024-11-01'), 'val', 'test'))
        require(c['coverage_flag'].tolist()==flags.tolist() and c['split'].tolist()==splits.tolist(), '覆盖/划分标记错误')
        require(c['dst_affected'].tolist()==hours.isin(dst).tolist(), '覆盖表 DST 错误')
        t = p.index.get_level_values('pickup_hour')
        for col in ['status', 'coverage_flag', 'split', 'dst_affected']:
            require(p[col].tolist()==c[col].reindex(t).tolist(), f'面板标记与覆盖表不同：{col}')
        expected_target = p['observed_count'].where(p['coverage_flag'].eq('usable_proxy'))
        require(equal_number(p['pickup_count'], expected_target), '零值/缺失值或目标计数不正确')
        # 独立核验样本流程表所有指标的单位及数值。
        expected_flow = {}
        for col in ['raw_rows', *RULES, 'retained_rows', 'dst_spring_retained_rows', 'dst_fall_retained_rows']:
            expected_flow[('all', col, 'trip')] = int(summary[col].sum())
        expected_flow[('all', 'manhattan_zone_count', 'zone')] = len(zones)
        for split in ['all', 'train', 'val', 'test']:
            pp = p if split=='all' else p[p['split'].eq(split)]
            cc = c if split=='all' else c[c['split'].eq(split)]
            metrics = {'hour_labels':('hour_label', len(cc)), 'panel_rows':('zone_hour', len(pp)),
                       'coverage_missing_hours':('hour_label', cc['coverage_flag'].eq('missing').sum()),
                       'coverage_missing_rows':('zone_hour', pp['coverage_flag'].eq('missing').sum()),
                       'dst_hours':('hour_label', cc['dst_affected'].sum()), 'dst_rows':('zone_hour', pp['dst_affected'].sum()),
                       'valid_target_rows':('zone_hour', pp['pickup_count'].notna().sum()), 'valid_zero_rows':('zone_hour', pp['pickup_count'].eq(0).sum()),
                       'observed_trips_before_mask':('trip', pp['observed_count'].sum()), 'observed_trips_masked':('trip', pp.loc[pp['pickup_count'].isna(), 'observed_count'].sum())}
            require(metrics['panel_rows'][1] == metrics['valid_target_rows'][1]+metrics['coverage_missing_rows'][1]+metrics['dst_rows'][1], '样本分解不守恒')
            require(metrics['valid_target_rows'][1] > 0, '时间分割无可用目标')
            for name, (unit, count) in metrics.items(): expected_flow[(split, name, unit)] = int(count)
        flow = pd.read_csv(root/'sample_flow.csv')
        require(integer_column(flow['count']) and flow['count'].ge(0).all() and not flow.duplicated(['split', 'metric', 'unit']).any(), '样本流程表有重复或非法计数')
        require(flow.set_index(['split', 'metric', 'unit'])['count'].to_dict() == expected_flow, '样本流程表数值或单位不一致')
        counts = {'zones':len(zones), 'hour_labels':len(hours), 'panel_rows':len(p), 'retained_trips':int(total.sum()), 'valid_target_rows':int(p['pickup_count'].notna().sum()), 'coverage_missing_hours':int(c['coverage_flag'].eq('missing').sum())}
        require(counts == m['counts'], '面板清单计数错误')
        return {'status':'PASS', 'checked_utc':datetime.now(timezone.utc).isoformat(), 'panel_manifest_sha256':sha256_file(root/'panel_manifest.json'), 'checks':['输入输出指纹', '完整区域小时索引', '逐月与DST计数守恒', '覆盖参照及标记', '目标零值与缺失', '样本流程表', '时间分割'], 'counts':counts, 'coverage_verified':False, 'scope':'面板一致性验证；不独立证明真实数据覆盖；不验证特征完整或共同测试样本'}

    def cli(argv=None):
        parser = argparse.ArgumentParser(description='三、独立数据验证')
        parser.add_argument('--panel-dir', default='data/panel')
        parser.add_argument('--cleaned-dir', default='data/cleaned')
        parser.add_argument('--report', default='data/validation_report.json', help='独立报告路径，禁止覆盖已有报告')
        args = parser.parse_args(argv)
        report = Path(args.report)
        if report.exists():
            raise FileExistsError('验证报告已存在，请更换路径')
        result = validate(args.panel_dir, args.cleaned_dir)
        report.parent.mkdir(parents=True, exist_ok=True)
        with report.open('x', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(json.dumps(result, ensure_ascii=False, indent=2))

    return SimpleNamespace(KEYS=KEYS, RULES=RULES, require=require, sha256_file=sha256_file, equal_number=equal_number, integer_column=integer_column, validate=validate, cli=cli)


validator = _create_validator()


# 四、基线与评价
def _create_baseline():
    """
    区域—小时面板的季节性基线与评价。

    输入：来自第二/三阶段的区域-小时面板数据（CSV / CSV.GZ / Parquet），
          每行对应一个曼哈顿出租车区域 × 2024年本地时间整点，包含 pickup_count 字段。
          NaN 表示目标缺失，0 表示有效的零上车量。
    """

    import json
    from datetime import datetime, timezone
    from pathlib import Path

    import numpy as np
    import pandas as pd


    # 运行配置

    PANEL_PATH = 'data/panel/zone_hour_panel.csv'

    # 默认列表为空，只评估基线；有模型预测文件时取消对应行的注释。
    PREDICTION_FILES = [
        # 'data/predictions/rf_pred.csv',
        # 'data/predictions/gbdt_pred.csv',
    ]

    OUTPUT_DIR = 'data/eval'

    ZONE_COL = 'LocationID'  # 区域键：对应 TLC 区域对照表中的 LocationID。
    TIME_COL = 'pickup_hour'  # 目标小时键：纽约本地整点时间，不携带时区。
    TARGET_COL = 'pickup_count'  # 真实目标值：该区域在目标小时内的上车次数。

    # 验证期用于模型选择，测试期用于最终报告；本脚本本身不负责调参。
    EVAL_SPLITS = ['val', 'test']

    # 默认排除夏令时特殊时间标签作为历史来源或评估目标。
    INCLUDE_DST = False

    # 高峰时段（非节假日工作日），与第五阶段共用
    PEAK_HOURS = (7, 8, 9, 16, 17, 18, 19)


    # 全局常量

    YEAR = 2024
    TIMEZONE = 'America/New_York'

    # 时间分割窗口，左闭右开 [start, end)
    SPLITS = {
        'train': ('2024-01-01', '2024-10-01'),
        'val':   ('2024-10-01', '2024-11-01'),
        'test':  ('2024-11-01', '2025-01-01'),
    }

    # 季节性朴素基线：名称 -> 滞后小时数
    BASELINES = {
        'naive_1h': 1,
        'naive_24h': 24,
        'naive_168h': 168,
    }

    # 当前仅以周季节性基线为相对误差降幅的参照。
    REFERENCE_MODEL = 'naive_168h'

    # 分别报告总体、高峰标记、周末标记和区域需求等级的误差。
    GROUPINGS = ['all', 'peak_flag', 'weekend', 'demand_group']


    # 数据加载与校验

    def read_table(path):
        """根据文件后缀选择读取方式"""
        path = Path(path)
        if path.suffix == '.parquet':
            return pd.read_parquet(path)
        return pd.read_csv(path)


    def get_dst_labels(year=YEAR):
        """
        找出夏令时切换导致的"不存在"或"重复"的本地时间标签。
        春季拨快会跳过一个小时，秋季拨慢会重复一个小时。
        """
        # 建立全年无时区的本地整点标签序列，保留特殊小时的位置。
        hours = pd.date_range(f'{year}-01-01', f'{year}-12-31 23:00', freq='h')
        # 尝试关联纽约时区，将不存在或无法唯一确定的小时标记为 NaT。
        localized = hours.tz_localize(TIMEZONE, nonexistent='NaT', ambiguous='NaT')
        # 返回特殊时间标签集合；2024 年对应 3 月 10 日 02:00 和 11 月 3 日 01:00。
        return set(hours[localized.isna()])


    def load_panel(path, zone_col, time_col, target_col):
        """
        加载面板数据并做基本校验：
        - 必须包含指定列
        - 时间列必须是整点、无时区
        - 目标列不能有负值
        - 不能有重复的区域-小时行
        - 每个区域必须覆盖全年所有小时
        """
        df = read_table(path)

        required_cols = {zone_col, time_col, target_col}
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(f'面板数据缺少以下列: {sorted(missing_cols)}')

        # 时间解析失败时直接报错，避免错误时间悄悄进入评估。
        t = pd.to_datetime(df[time_col], errors='raise')
        # 拒绝带时区的输入，保持与上游本地时间标签接口一致。
        if getattr(t.dt, 'tz', None) is not None:
            raise ValueError('时间列应为无时区的本地时间，但检测到了时区信息')
        # 检查分钟、秒及更小时间单位是否均为零。
        if not (t == t.dt.floor('h')).all():
            raise ValueError(f'{time_col} 列必须精确到整点')
        df[time_col] = t

        df[zone_col] = pd.to_numeric(df[zone_col], errors='raise').astype('int64')

        # 不能转换为数值的目标值会变为 NaN；有效零值仍保留。
        df[target_col] = pd.to_numeric(df[target_col], errors='coerce')
        if (df[target_col] < 0).any():
            raise ValueError('pickup_count 不能为负数')

        # 只检查面板键是否重复，不对原始行程进行去重。
        if df.duplicated([zone_col, time_col]).any():
            raise ValueError('存在重复的区域-小时行（秋季夏令时回拨的小时也应只保留一行）')

        # 生成完整本地时间标签网格，春季不存在的标签也须保留占位。
        expected_hours = pd.date_range(f'{YEAR}-01-01', f'{YEAR}-12-31 23:00', freq='h')
        per_zone_count = df.groupby(zone_col)[time_col].nunique()
        if (per_zone_count != len(expected_hours)).any() or not df[time_col].isin(expected_hours).all():
            bad_zones = per_zone_count[per_zone_count != len(expected_hours)]
            raise ValueError(
                f'区域-小时网格不完整（期望 {len(expected_hours)} 个时间标签）；'
                f'受影响的区域: {bad_zones.index.tolist()[:10]}'
            )

        return df.sort_values([zone_col, time_col]).reset_index(drop=True)


    # 分割、基线、分组

    def chronological_split(df, time_col, splits=SPLITS):
        """
        按时间将每行标记为 train / val / test。
        窗口必须连续且不重叠。
        """
        bounds = [(name, pd.Timestamp(start), pd.Timestamp(end))
                  for name, (start, end) in splits.items()]

        # 校验窗口连续性
        for (_, _, prev_end), (_, next_start, _) in zip(bounds, bounds[1:]):
            if prev_end != next_start:
                raise ValueError('分割窗口必须连续且有序')

        split_labels = pd.Series(pd.NA, index=df.index, dtype='object')
        for name, start, end in bounds:
            mask = (df[time_col] >= start) & (df[time_col] < end)
            split_labels[mask] = name

        # 未分配到任何窗口的时间行不能进入后续流程。
        if split_labels.isna().any():
            raise ValueError('存在不属于任何分割窗口的行')

        return split_labels


    def seasonal_naive_forecast(df, zone_col, time_col, target_col, lag_hours, usable_mask):
        """
        季节性朴素预测：用 lag_hours 小时前的实际观测值作为当前时刻的预测。

        只使用 usable_mask 标记为可用的历史数据（受夏令时影响的源时刻会被排除）。
        即使历史值落在不同的分割中，也视为真实历史。
        """
        source = df.loc[usable_mask, [zone_col, time_col, target_col]].copy()
        # 将历史观测的键平移到其对应的目标小时；采用本地标签差而非 UTC 实际经过时长。
        source[time_col] = source[time_col] + pd.Timedelta(hours=lag_hours)

        merged = df[[zone_col, time_col]].merge(
            source, on=[zone_col, time_col], how='left', validate='one_to_one'
        )
        # 返回与目标面板行顺序一致的预测数组；无可用历史时保留 NaN。
        return merged[target_col].to_numpy()


    def check_against_stage03_features(df, baseline_name, lag_hours):
        """
        如果第三阶段已经生成了 lag_24 / lag_168 等特征列，
        检查它们与我们的基线预测是否一致。
        """
        feature_col = f'lag_{lag_hours}'
        # 若上游未提供该特征，则跳过一致性比较。
        if feature_col not in df.columns:
            return None

        both_valid = df[baseline_name].notna() & df[feature_col].notna()
        mismatch_count = int((~np.isclose(df.loc[both_valid, baseline_name],
                                          df.loc[both_valid, feature_col])).sum())
        if mismatch_count > 0:
            raise ValueError(
                f'第三阶段的 {feature_col} 与 {baseline_name} 在 {mismatch_count} 行上不一致'
            )
        # 记录实际比较的行数；该检查不核对两列缺失位置是否完全一致。
        return int(both_valid.sum())


    def get_holiday_dates(year=YEAR):
        """获取美国联邦假日日期集合"""
        from pandas.tseries.holiday import USFederalHolidayCalendar
        cal = USFederalHolidayCalendar()
        return set(cal.holidays(f'{year}-01-01', f'{year}-12-31').date)


    def compute_peak_flag(time_series, peak_hours=PEAK_HOURS):
        """
        高峰时段标记：非节假日的工作日 + 指定小时。
        第四、五阶段共用同一定义。
        """
        is_weekday = time_series.dt.dayofweek < 5
        is_not_holiday = ~time_series.dt.date.isin(get_holiday_dates())
        is_peak_hour = time_series.dt.hour.isin(list(peak_hours))
        return (is_weekday & is_not_holiday & is_peak_hour).astype('int8')


    def compute_demand_group(df, zone_col, target_col, split_col):
        """
        根据训练集期间各区域的平均小时接客量，
        以中位数为阈值划分为高需求 / 低需求区域。
        """
        # 只使用训练期确定需求等级，避免验证期和测试期信息进入阈值。
        train_mask = split_col.eq('train')
        zone_mean = df.loc[train_mask].groupby(zone_col)[target_col].mean()
        threshold = zone_mean.median()

        # 严格大于阈值为高需求，其余为低需求（当前代码也会将无法比较的 NaN 归入低需求）。
        labels = np.where(zone_mean > threshold, 'high', 'low')
        zone_to_group = pd.Series(labels, index=zone_mean.index)

        return df[zone_col].map(zone_to_group), float(threshold)


    # 评估指标

    def calc_mae(errors):
        """平均绝对误差"""
        return float(np.mean(np.abs(errors)))


    def calc_rmse(errors):
        """均方根误差"""
        return float(np.sqrt(np.mean(np.square(errors))))


    def evaluate_models(df, target_col, model_names, eval_splits,
                        groupings=GROUPINGS, reference=REFERENCE_MODEL):
        """
        对每个 split × 分组维度 × 分组值 × 模型，计算 MAE 和 RMSE。
        所有模型在相同的行上评估，保证公平比较。
        """
        result_rows = []

        for split_name in eval_splits:
            part = df[df.split.eq(split_name) & df.eligible]

            common_mask = part[target_col].notna() & part[model_names].notna().all(axis=1)
            part = part[common_mask]

            # 共同有效样本为空时停止计算，避免生成无意义的误差指标。
            if part.empty:
                raise ValueError(f'分割 "{split_name}" 中没有可评估的行')

            for grouping in groupings:
                if grouping == 'all':
                    group_keys = pd.Series('all', index=part.index)
                else:
                    group_keys = part[grouping]

                for group_val, group_df in part.groupby(group_keys, sort=True):
                    for model in model_names:
                        errors = group_df[model] - group_df[target_col]
                        result_rows.append({
                            'split': split_name,
                            'grouping': grouping,
                            'group': str(group_val),
                            'model': model,
                            # 保存共同有效样本行数，单位为区域—小时。
                            'n': len(group_df),
                            'MAE': calc_mae(errors),
                            'RMSE': calc_rmse(errors),
                        })

        metrics_df = pd.DataFrame(result_rows)

        if reference in model_names:
            # 以分割、分组维度和分组值为键提取参考基线指标。
            ref_metrics = metrics_df[metrics_df.model.eq(reference)].set_index(
                ['split', 'grouping', 'group']
            )
            # 按结果表的键重新对齐参考误差，避免不同组之间错误比较。
            idx = metrics_df.set_index(['split', 'grouping', 'group']).index
            ref_mae = ref_metrics['MAE'].reindex(idx).to_numpy()
            ref_rmse = ref_metrics['RMSE'].reindex(idx).to_numpy()

            # 相对误差降幅为 1 − 模型误差 / 参考误差；参考误差为零时可能出现非有限值。
            metrics_df[f'MAE_skill_vs_{reference}'] = 1 - metrics_df['MAE'].to_numpy() / ref_mae
            metrics_df[f'RMSE_skill_vs_{reference}'] = 1 - metrics_df['RMSE'].to_numpy() / ref_rmse

        return metrics_df


    def attach_external_predictions(df, pred_files, zone_col, time_col):
        """
        合并外部模型的预测结果（如随机森林、GBDT 等）。
        每个文件需包含 zone_col, time_col 和 pred_<模型名> 列。
        """
        all_pred_cols = []

        for filepath in pred_files:
            # 逐个读取外部模型已生成的预测结果，本模块不训练模型。
            pred_df = read_table(filepath)
            pred_df[time_col] = pd.to_datetime(pred_df[time_col], errors='raise')
            pred_df[zone_col] = pd.to_numeric(pred_df[zone_col], errors='raise').astype('int64')

            pred_cols = [c for c in pred_df.columns if c.startswith('pred_')]
            if not pred_cols:
                raise ValueError(f'{filepath}: 没有找到 pred_* 列')
            # 同一外部文件内一个区域—小时只能对应一行预测。
            if pred_df.duplicated([zone_col, time_col]).any():
                raise ValueError(f'{filepath}: 存在重复的区域-小时行')

            existing_cols = set(df.columns) | set(all_pred_cols)
            clash = set(pred_cols) & existing_cols
            if clash:
                raise ValueError(f'{filepath}: 预测列名冲突 {sorted(clash)}')

            # 以区域和目标小时为联合键进行左连接，保留原面板行；未匹配预测为缺失。
            df = df.merge(
                pred_df[[zone_col, time_col] + pred_cols],
                on=[zone_col, time_col],
                how='left',
                validate='one_to_one'
            )
            all_pred_cols.extend(pred_cols)

        return df, all_pred_cols


    # 主流程

    def run(panel_path, output_dir, prediction_files=None,
            zone_col='LocationID', time_col='pickup_hour', target_col='pickup_count',
            eval_splits=None, include_dst=False, peak_hours=PEAK_HOURS):
        """
        主评估流程：
        1. 加载并校验面板数据
        2. 按时间分割
        3. 生成季节性朴素基线
        4. 合并外部模型预测
        5. 分组评估并输出结果
        """
        if prediction_files is None:
            prediction_files = []
        if eval_splits is None:
            eval_splits = ['val', 'test']

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        manifest_path = output_dir / 'eval_manifest.json'
        # 删除上次评估清单，防止旧清单被误认作本次运行记录。
        manifest_path.unlink(missing_ok=True)

        # --- 加载数据 ---
        print(f'[信息] 正在加载面板数据: {panel_path}')
        df = load_panel(panel_path, zone_col, time_col, target_col)
        print(f'[信息] 面板数据加载完成，共 {len(df)} 行')

        df['split'] = chronological_split(df, time_col)

        df['dst_affected'] = df[time_col].isin(get_dst_labels())
        # 历史来源必须有真实观测，并按配置排除夏令时特殊标签。
        usable_mask = df[target_col].notna() & (include_dst | ~df['dst_affected'])

        notes = {}

        # --- 生成基线预测 ---
        print('[信息] 正在生成季节性朴素基线...')
        for name, lag in BASELINES.items():
            df[name] = seasonal_naive_forecast(df, zone_col, time_col, target_col, lag, usable_mask)
            # 如果上游已经提供同阶滞后特征，则检查共同非空值是否一致。
            checked = check_against_stage03_features(df, name, lag)
            notes[f'{name}_与第三阶段特征对比行数'] = checked
            print(f'  - {name} (滞后 {lag}h) 完成')

        # --- 分组标记 ---
        # 若上游提供高峰标签，则直接沿用；否则根据默认规则生成。
        if 'peak_flag' in df.columns:
            notes['peak_flag'] = '来自第三阶段'
        else:
            df['peak_flag'] = compute_peak_flag(df[time_col], peak_hours)
            notes['peak_flag'] = f'默认定义: 非节假日周一至周五, 小时 {list(peak_hours)}'

        df['weekend'] = (df[time_col].dt.dayofweek >= 5).astype('int8')

        # 优先沿用上游需求分组；没有时才按训练期重新计算。
        if 'demand_group' in df.columns:
            notes['demand_group'] = '来自第三阶段'
        else:
            df['demand_group'], threshold = compute_demand_group(df, zone_col, target_col, df['split'])
            notes['demand_group'] = (
                f'默认定义: 区域训练期均值 > 所有区域训练期均值的中位数 ({threshold:.4g})'
            )

        # --- 合并外部预测 ---
        if prediction_files:
            print(f'[信息] 正在合并 {len(prediction_files)} 个外部预测文件...')
            df, external_model_cols = attach_external_predictions(
                df, prediction_files, zone_col, time_col
            )
        else:
            external_model_cols = []
            print('[信息] 无外部预测文件，仅评估基线模型')

        all_models = list(BASELINES.keys()) + external_model_cols
        # 先标记目标小时是否符合夏令时规则；目标及预测缺失在评价函数中进一步排除。
        df['eligible'] = include_dst | ~df['dst_affected']

        # --- 评估 ---
        print('[信息] 正在计算评估指标...')
        metrics = evaluate_models(df, target_col, all_models, eval_splits)

        # --- 保存结果 ---
        # 保留联合键、真实目标、分组标签以及预测列，以便追溯。
        keep_cols = [zone_col, time_col, 'split', target_col,
                     'dst_affected', 'peak_flag', 'weekend', 'demand_group'] + all_models
        # 保存全年面板的预测明细，使用 gzip 压缩；不只包含最终评价行。
        df[keep_cols].to_csv(output_dir / 'baseline_predictions.csv.gz', index=False)
        metrics.to_csv(output_dir / 'metrics.csv', index=False)
        print(f'[信息] 结果已保存到: {output_dir}')

        # 逐个分割记录样本数、排除情况和各模型预测覆盖率。
        counts = {}
        for split_name in eval_splits:
            part = df[df.split.eq(split_name)]
            counts[split_name] = {
                '总行数': len(part),
                # 此处实际统计被排除的区域—小时行数，而非去重后的小时数。
                '排除的夏令时小时数': int((~part['eligible']).sum()),
                # 仅统计通过夏令时规则但真实目标缺失的行。
                '排除的目标缺失行数': int((part['eligible'] & part[target_col].isna()).sum()),
                # 从总体指标表读取所有模型共同有效的实际样本数。
                '实际评估行数': int(
                    metrics.query("split == @split_name and grouping == 'all'")['n'].iloc[0]
                ),
                # 各模型非空预测行占通过夏令时规则的行数的比例；并非共同样本比例。
                '各模型覆盖率': {
                    m: float(part.loc[part['eligible'], m].notna().mean())
                    for m in all_models
                },
            }

        manifest_data = {
            'panel_path': str(panel_path),
            'prediction_files': [str(p) for p in prediction_files],
            'splits': SPLITS,
            'eval_splits': eval_splits,
            'models': all_models,
            'reference_model': REFERENCE_MODEL,
            'include_dst': include_dst,
            'dst_labels': sorted(str(t) for t in get_dst_labels()),
            'counts': counts,
            'definitions': notes,
            'rule': '所有模型在相同行上评估；val 用于调参，test 只报告一次',
            'processed_utc': datetime.now(timezone.utc).isoformat(),
        }
        manifest_path.write_text(
            json.dumps(manifest_data, indent=2, ensure_ascii=False),
            encoding='utf-8'
        )

        return metrics


    # main


    def cli(argv=None):
        parser = argparse.ArgumentParser(description='四、基线与评价')
        parser.add_argument('--panel-path', default=PANEL_PATH, help='区域—小时面板路径')
        parser.add_argument('--output-dir', default=OUTPUT_DIR, help='新的空评价目录')
        parser.add_argument('--prediction-files', nargs='*', default=PREDICTION_FILES, help='可选外部模型预测文件')
        parser.add_argument('--eval-splits', nargs='+', choices=['train', 'val', 'test'], default=EVAL_SPLITS, help='评价时间分割')
        parser.add_argument('--include-dst', action='store_true', help='是否允许特殊小时（默认排除）')
        args = parser.parse_args(argv)
        if Path(args.output_dir).exists() and any(Path(args.output_dir).iterdir()):
            raise FileExistsError('评价输出目录必须为空，请选择新目录')
        result = run(args.panel_path, args.output_dir, prediction_files=args.prediction_files, eval_splits=args.eval_splits, include_dst=args.include_dst)
        print(result[result.grouping.eq('all')].to_string(index=False))

    return SimpleNamespace(PANEL_PATH=PANEL_PATH, PREDICTION_FILES=PREDICTION_FILES, OUTPUT_DIR=OUTPUT_DIR, ZONE_COL=ZONE_COL, TIME_COL=TIME_COL, TARGET_COL=TARGET_COL, EVAL_SPLITS=EVAL_SPLITS, INCLUDE_DST=INCLUDE_DST, PEAK_HOURS=PEAK_HOURS, YEAR=YEAR, TIMEZONE=TIMEZONE, SPLITS=SPLITS, BASELINES=BASELINES, REFERENCE_MODEL=REFERENCE_MODEL, GROUPINGS=GROUPINGS, read_table=read_table, get_dst_labels=get_dst_labels, load_panel=load_panel, chronological_split=chronological_split, seasonal_naive_forecast=seasonal_naive_forecast, check_against_stage03_features=check_against_stage03_features, get_holiday_dates=get_holiday_dates, compute_peak_flag=compute_peak_flag, compute_demand_group=compute_demand_group, calc_mae=calc_mae, calc_rmse=calc_rmse, evaluate_models=evaluate_models, attach_external_predictions=attach_external_predictions, run=run, cli=cli)


baseline = _create_baseline()


# 五、清洗自动化测试（人工数据）
"""成员1清洗模块自测。全部输入均为人工构造，不是 TLC 真实数据。"""
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd


class CleaningTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.raw = self.root / 'raw'
        self.raw.mkdir()
        pd.DataFrame({'LocationID': [1, 2, 3], 'Borough': ['Manhattan', 'Queens', 'Manhattan'],
                      'Zone': ['A', 'B', 'C']}).to_csv(self.raw / 'taxi_zone_lookup.csv', index=False)
        self.zones = cleaning.load_zones(self.raw / 'taxi_zone_lookup.csv')

    def tearDown(self):
        self.tmp.cleanup()

    def write_month(self, month, rows):
        path = self.raw / f'yellow_tripdata_2024-{month:02d}.csv'
        pd.DataFrame(rows, columns=cleaning.FIELDS).to_csv(path, index=False)
        return path

    def test_lookup_literal_na(self):
        # 模拟公开区域表中的未知区域标签，不将 NA 文本误认成空值。
        pd.DataFrame({'LocationID':[1, 264, 265], 'Borough':['Manhattan', 'Unknown', 'Unknown'],
                      'Zone':['A', 'NV', 'NA']}).to_csv(self.raw/'taxi_zone_lookup.csv', index=False)
        zones=cleaning.load_zones(self.raw/'taxi_zone_lookup.csv')
        self.assertEqual(zones.loc[265, 'Zone'], 'NA')
        rows=pd.DataFrame({'tpep_pickup_datetime':['2024-01-01']*3, 'PULocationID':[1, 264, 265]})
        _, stats=cleaning.clean_batch(rows, zones, 1)
        self.assertEqual(stats['outside_manhattan'], 2)
        self.assertEqual(stats['retained_rows'], 1)
        pd.DataFrame({'LocationID':[1], 'Borough':['Manhattan'], 'Zone':['']}).to_csv(self.raw/'taxi_zone_lookup.csv', index=False)
        with self.assertRaises(ValueError):
            cleaning.load_zones(self.raw/'taxi_zone_lookup.csv')

    def test_01_four_exclusive_rules_and_duplicates(self):
        # 同一行同时有时间和区域错误，只统计第一个原因；重复时间区域保留。
        rows = [('bad', None), ('2023-12-31 23:59:59', 999), ('2024-01-01', 999),
                ('2024-01-01', None), ('2024-01-01', 1.5), ('2024-01-01', 2),
                ('2024-01-01', 1), ('2024-01-01', 1), ('2024-01-31 23:59:59', 3),
                ('2024-02-01', 1)]
        self.write_month(1, rows)
        out = self.root / 'out'
        result = cleaning.run(self.raw, out, [1], batch_size=2).iloc[0]
        self.assertEqual([int(result[k]) for k in cleaning.RULES], [1, 2, 3, 1])
        self.assertEqual(int(result.retained_rows), 3)
        self.assertEqual(int(result.raw_rows), 10)
        trips = pd.read_csv(out / 'manhattan_pickups_2024-01.csv.gz')
        self.assertEqual(list(trips.columns), cleaning.OUT_FIELDS)
        self.assertEqual(len(trips), 3)
        self.assertEqual(int(trips.duplicated(['tpep_pickup_datetime', 'PULocationID']).sum()), 1)
        self.assertTrue((out / 'cleaning.log').exists())
        self.assertFalse(json.loads((out / 'manifest.json').read_text())['all_12_months_processed'])
        meta = pd.read_csv(out / 'data_source_manifest.csv')
        self.assertTrue(meta.downloaded_utc.isna().all())
        self.assertTrue(meta.sha256.str.len().eq(64).all())

    def test_02_full_year_and_dst_audit(self):
        # 12个月的小样本验证流程完整性，不代表实际全年数据。
        for m in range(1, 13):
            rows = [(f'2024-{m:02d}-01 00:00:00', 1)]
            if m == 3:
                rows.extend([('2024-03-10 02:15:00', 1), ('2024-03-10 03:15:00', 1)])
            if m == 11:
                rows.extend([('2024-11-03 01:10:00', 1), ('2024-11-03 01:10:00', 1)])
            self.write_month(m, rows)
        out = self.root / 'out'
        result = cleaning.run(self.raw, out, batch_size=1)
        manifest = json.loads((out / 'manifest.json').read_text())
        self.assertTrue(manifest['all_12_months_processed'])
        self.assertFalse(manifest['coverage_verified'])
        self.assertEqual(len(result), 12)
        self.assertEqual(result.retained_rows.sum(), 16)
        self.assertEqual(result.dst_spring_retained_rows.sum(), 1)
        self.assertEqual(result.dst_fall_retained_rows.sum(), 2)
        self.assertEqual(manifest['manhattan_zone_count'], 2)
        self.assertEqual(len(pd.read_csv(out / 'data_source_manifest.csv')), 13)
        for name, digest in manifest['outputs'].items():
            self.assertEqual(cleaning.sha256_file(out / name), digest)

    def test_03_missing_month_no_success_manifest(self):
        self.write_month(1, [('2024-01-01', 1)])
        out = self.root / 'out'
        with self.assertRaises(FileNotFoundError):
            cleaning.run(self.raw, out)
        self.assertFalse((out / 'manifest.json').exists())
        self.assertTrue((out / 'cleaning_failed.log').exists())

    def test_04_missing_fields(self):
        path = self.raw / 'yellow_tripdata_2024-01.csv'
        pd.DataFrame({'wrong': [1]}).to_csv(path, index=False)
        with self.assertRaises(ValueError):
            cleaning.run(self.raw, self.root / 'out', [1])
        self.assertFalse((self.root / 'out' / 'manifest.json').exists())

    def test_05_duplicate_lookup_rejected(self):
        pd.DataFrame({'LocationID': [1, 1], 'Borough': ['Manhattan']*2, 'Zone': ['A', 'B']}).to_csv(self.raw / 'taxi_zone_lookup.csv', index=False)
        with self.assertRaises(ValueError):
            cleaning.load_zones(self.raw / 'taxi_zone_lookup.csv')

    def test_06_existing_output_not_overwritten(self):
        out = self.root / 'out'
        out.mkdir()
        (out / 'old.txt').write_text('old')
        with self.assertRaises(FileExistsError):
            cleaning.run(self.raw, out, [1])
        self.assertEqual((out / 'old.txt').read_text(), 'old')

    def test_07_aware_timestamps_convert_to_local(self):
        t = pd.Series(pd.to_datetime(['2024-11-03 05:30:00', '2024-11-03 06:30:00'], utc=True))
        converted = cleaning.parse_local_time(t)
        self.assertTrue(converted.eq(pd.Timestamp('2024-11-03 01:30:00')).all())
        self.assertIsNone(converted.dt.tz)

    def test_08_parquet_if_available(self):
        try:
            import pyarrow
        except ImportError:
            self.skipTest('当前测试环境未安装 pyarrow；需在正式运行环境补测')
        path = self.raw / 'yellow_tripdata_2024-01.parquet'
        pd.DataFrame({'tpep_pickup_datetime': pd.to_datetime(['2024-01-01 00:00:00']), 'PULocationID':[1]}).to_parquet(path, index=False)
        out = self.root / 'out'
        result = cleaning.run(self.raw, out, [1])
        self.assertEqual(int(result.retained_rows.sum()), 1)
        self.assertIn('timestamp', pd.read_csv(out / 'data_source_manifest.csv').iloc[1].raw_field_types)

    def test_09_empty_month_rejected(self):
        self.write_month(1, [('2024-01-01', 2)])
        out = self.root / 'out'
        with self.assertRaises(ValueError):
            cleaning.run(self.raw, out, [1])
        self.assertFalse((out / 'manifest.json').exists())


# 六、面板自动化测试（人工数据）
"""人工构造全年小规模数据，测试第二阶段→面板→验证→原基线接口。
所有行程均为测试夹具，不是 TLC 原始记录，不得进入论文结果表。
"""
import json
from pathlib import Path
import tempfile
import unittest
import shutil

import pandas as pd

cleaner = cleaning


class PanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 全年小时齐全的人工数据；区域3没有行程但必须保留在面板。
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        raw = cls.root/'raw'
        raw.mkdir()
        pd.DataFrame({'LocationID':[1, 2, 3, 4], 'Borough':['Manhattan']*3+['Queens'], 'Zone':['A', 'B', 'C', 'D']}).to_csv(raw/'taxi_zone_lookup.csv', index=False)
        cls.low = pd.Timestamp('2024-11-05 10:00:00')
        cls.zero = pd.Timestamp('2024-11-06 10:00:00')
        cls.known = pd.Timestamp('2024-11-07 10:00:00')
        cls.boundary = pd.Timestamp('2024-11-12 10:00:00')
        hours = pd.date_range('2024-01-01', '2024-12-31 23:00:00', freq='h')
        for month in range(1, 13):
            rows = []
            for t in hours[hours.month==month]:
                # 典型总量20左右，人工注入低量、零量、DST与已知中断。
                if t == cls.zero: continue
                count = 1 if t==cls.low else (2 if t==cls.boundary else 20)
                for j in range(count):
                    zone = 2 if j%4==0 and t not in (cls.low, cls.boundary) else 1
                    rows.append((str(t+pd.Timedelta(minutes=3)), zone))
            if month==1:
                rows += [('bad', 1), ('2024-02-01 00:00:00', 1), ('2024-01-02 00:00:00', 999), ('2024-01-02 00:00:00', 4)]
            pd.DataFrame(rows, columns=['tpep_pickup_datetime', 'PULocationID']).to_csv(raw/f'yellow_tripdata_2024-{month:02d}.csv', index=False)
        cls.cleaned = cls.root/'cleaned'
        cleaner.run(raw, cls.cleaned, batch_size=20000)
        cls.gaps = cls.root/'gaps.csv'
        pd.DataFrame({'pickup_hour':[str(cls.known)], 'reason':['人工注入的覆盖中断']}).to_csv(cls.gaps, index=False)
        cls.output = cls.root/'panel'
        cls.meta = panel.run(cls.cleaned, cls.output, batch_size=20000, known_gap_file=cls.gaps)
        cls.p = pd.read_csv(cls.output/'zone_hour_panel.csv', parse_dates=['pickup_hour']).set_index(['LocationID', 'pickup_hour'])
        cls.c = pd.read_csv(cls.output/'coverage_flag.csv', parse_dates=['pickup_hour']).set_index('pickup_hour')

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_01_full_grid(self):
        self.assertEqual(len(self.p), 3*8784)
        self.assertTrue(self.p.index.is_unique)
        self.assertEqual(set(self.p.index.get_level_values(0)), {1, 2, 3})
        self.assertEqual(self.p['split'].value_counts().to_dict(), {'train':3*6576, 'val':3*744, 'test':3*1464})

    def test_02_zero_missing_threshold(self):
        normal = pd.Timestamp('2024-11-04 10:00:00')
        self.assertEqual(self.p.loc[(3, normal), 'pickup_count'], 0)
        self.assertEqual(self.p.loc[(1, normal), 'pickup_count'], 15)
        for t, status in [(self.low, 'low_volume'), (self.zero, 'zero_citywide'), (self.known, 'known_gap')]:
            self.assertEqual(self.c.loc[t, 'status'], status)
            self.assertTrue(self.p.xs(t, level='pickup_hour')['pickup_count'].isna().all())
        self.assertEqual(self.c.loc[self.boundary, 'threshold'], 2)
        self.assertEqual(self.c.loc[self.boundary, 'status'], 'usable_proxy')
        self.assertEqual(self.p.loc[(1, self.boundary), 'pickup_count'], 2)

    def test_03_dst(self):
        for t, status in [(panel.DST_SPRING, 'dst_nonexistent'), (panel.DST_FALL, 'dst_ambiguous')]:
            self.assertEqual(self.c.loc[t, 'status'], status)
            self.assertTrue(self.p.xs(t, level='pickup_hour')['pickup_count'].isna().all())
            self.assertEqual(self.p.xs(t, level='pickup_hour')['observed_count'].sum(), 20)
        self.assertEqual(set(baseline.get_dst_labels()), {panel.DST_SPRING, panel.DST_FALL})

    def test_04_independent_validation(self):
        result = validator.validate(self.output, self.cleaned)
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual(result['counts']['coverage_missing_hours'], 3)
        self.assertEqual(result['counts']['valid_target_rows'], 3*(8784-5))
        self.assertFalse(result['coverage_verified'])

    def test_05_baseline_integration(self):
        # 使用构造面板检验验证集和测试集的基线接口。
        eval_dir = self.root/'eval'
        metrics = baseline.run(self.output/'zone_hour_panel.csv', eval_dir)
        self.assertEqual(set(metrics['model']), {'naive_1h', 'naive_24h', 'naive_168h'})
        self.assertEqual(set(metrics['split']), {'val', 'test'})
        for split in ['val', 'test']:
            n = metrics[(metrics['split']==split)&(metrics['grouping']=='all')]['n']
            self.assertGreater(n.min(), 0)
            self.assertEqual(n.nunique(), 1)
        pred = pd.read_csv(eval_dir/'baseline_predictions.csv.gz', parse_dates=['pickup_hour']).set_index(['LocationID', 'pickup_hour'])
        for t in [self.zero, self.low, panel.DST_FALL]:
            for lag in [1, 24, 168]:
                self.assertTrue(pd.isna(pred.loc[(1, t+pd.Timedelta(hours=lag)), f'naive_{lag}h']))

    def test_06_training_reference_no_future_fit(self):
        # 改变测试期全部观测量，不应改变训练期拟合的参照中位数。
        raw = self.p['observed_count'].copy()
        t = raw.index.get_level_values('pickup_hour')
        raw.loc[t>=pd.Timestamp('2024-11-01')] *= 100
        updated = panel.coverage_table(raw, pd.DatetimeIndex(self.c.index), {self.known:'人工注入的覆盖中断'})
        self.assertTrue(updated['reference_median'].eq(self.c['reference_median'].to_numpy()).all())
        # 核验全年参照模式及其标记。
        full = panel.coverage_table(raw, pd.DatetimeIndex(self.c.index), {}, reference='full_year')
        self.assertGreater(full['reference_n'].max(), updated['reference_n'].max())

    def test_07_insufficient_reference(self):
        cov = panel.coverage_table(self.p['observed_count'], pd.DatetimeIndex(self.c.index), {}, min_reference=100)
        normal = cov.loc[cov['pickup_hour'].eq(pd.Timestamp('2024-11-04 10:00:00')), 'status'].iloc[0]
        self.assertEqual(normal, 'insufficient_reference')

    def test_08_incomplete_or_tampered_input(self):
        bad = self.root/'bad_input'
        bad.mkdir()
        (bad/'manifest.json').write_text(json.dumps({'year':2024, 'all_12_months_processed':False, 'months_processed':[1]}))
        with self.assertRaisesRegex(ValueError, '完整'):
            panel.run(bad, self.root/'bad_output')
        self.assertFalse((self.root/'bad_output/panel_manifest.json').exists())
        bad2 = self.root/'tampered'
        shutil.copytree(self.cleaned, bad2)
        with (bad2/'cleaning_summary.csv').open('a') as f: f.write('\n')
        with self.assertRaisesRegex(ValueError, '指纹'):
            panel.load_inputs(bad2)

    def test_09_output_protection_and_validation_failure(self):
        with self.assertRaises(FileExistsError): panel.run(self.cleaned, self.output)
        tampered = self.root/'tampered_panel'
        shutil.copytree(self.output, tampered)
        # 先检查文件指纹；再模拟指纹被同步改写，独立验证仍须发现目标数值错误。
        path = tampered/'zone_hour_panel.csv'
        p = pd.read_csv(path)
        p.loc[0, 'pickup_count'] = -1
        p.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, '指纹'): validator.validate(tampered, self.cleaned)
        mp = tampered/'panel_manifest.json'
        meta = json.loads(mp.read_text())
        meta['outputs'][path.name] = panel.sha256_file(path)
        mp.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, '目标计数'): validator.validate(tampered, self.cleaned)


# 七、内嵌原数据字典
DATA_DICTIONARY_BYTES = '\ufefffile,field,type,definition,role\r\nzone_hour_panel.csv,LocationID,整数,TLC区域对照表的唯一编号；与PULocationID一致,区域键\r\nzone_hour_panel.csv,pickup_hour,本地时间文本,纽约无时区整点标签；全年8784个标签,时间键\r\nzone_hour_panel.csv,pickup_count,非负整数或空,通过覆盖代理筛查时取observed_count；其他情况为空,预测目标\r\nzone_hour_panel.csv,observed_count,非负整数,清洗后行程计数，掩蔽前保留；不可作为当前目标的模型输入,审计\r\n两表共有,split,字符串,train=1–9月；val=10月；test=11–12月,时间划分\r\n两表共有,dst_affected,布尔,春季不存在及秋季重复小时为True,DST标记\r\n两表共有,coverage_flag,字符串,usable_proxy/missing/dst_excluded,覆盖筛查状态\r\n两表共有,status,字符串,dst_nonexistent/dst_ambiguous/known_gap/zero_citywide/insufficient_reference/low_volume/usable_proxy,细分原因\r\ncoverage_flag.csv,pickup_hour,本地时间文本,纽约无时区整点标签，每小时唯一,时间键\r\ncoverage_flag.csv,observed_total,非负整数,该小时所有曼哈顿区域observed_count之和,覆盖参照\r\ncoverage_flag.csv,dow,整数,星期几，周一0至周日6,参照分组\r\ncoverage_flag.csv,hour,整数,本地钟点0–23,参照分组\r\ncoverage_flag.csv,known_gap_reason,字符串或空,外部覆盖异常证据原因,审计\r\ncoverage_flag.csv,reference_median,数值或空,指定参照期同星期同钟点总量中位数,筛查参照\r\ncoverage_flag.csv,reference_n,非负整数,计算该中位数的参照小时数,筛查参照\r\ncoverage_flag.csv,threshold,数值或空,参照中位数乘以阈值比例，默认0.1,筛查阈值\r\nsample_flow.csv,split,字符串,all/train/val/test,汇总分割\r\nsample_flow.csv,metric,字符串,统计项目名称,样本流程\r\nsample_flow.csv,unit,字符串,trip/zone/hour_label/zone_hour,统计单位\r\nsample_flow.csv,count,非负整数,由实际运行计算，不以人工数据替代正式统计,统计值\r\nmanhattan_zones.csv,LocationID,整数,官方区域编号,区域键\r\nmanhattan_zones.csv,Borough,字符串,Manhattan,行政区\r\nmanhattan_zones.csv,Zone,字符串,官方区域名称,审计\r\n'.encode("utf-8")


# 八、全年自动运行与打包
def _create_pipeline():
    """全年数据处理入口：串联清洗、面板构建和独立验证，保存运行记录。"""
    import argparse
    import json
    import os
    import shutil
    import subprocess
    import sys
    import tempfile
    import zipfile
    from datetime import datetime, timezone
    from pathlib import Path

    SCRIPT = Path(__file__).resolve()
    ROOT = SCRIPT.parent


    def now():
        """记录实际 UTC 时间，不使用预设日期。"""
        return datetime.now(timezone.utc).isoformat()


    def run(args):
        # 先确认正式 Parquet 依赖，防止在缺库情况下进入全年清洗。
        import pandas as pd
        import numpy as np
        import pyarrow
        raw = Path(args.raw_dir).expanduser().resolve()
        raw.mkdir(parents=True, exist_ok=True)
        runs = Path(args.runs_dir).expanduser().resolve()
        runs.mkdir(parents=True, exist_ok=True)
        # 每次生成新目录，旧成功成果及失败记录都不会被覆盖。
        out = Path(tempfile.mkdtemp(prefix='TLC2024_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_', dir=runs))
        log = out/'run_log.txt'
        status = out/'stage04_status.json'
        state = {'status':'RUNNING', 'started_utc':now(), 'raw_dir':str(raw), 'run_dir':str(out),
                 'reference':args.reference, 'ratio':0.1, 'min_reference_hours':4,
                 'coverage_verified':False, 'steps':{}, 'python':sys.version.split()[0],
                 'pandas':pd.__version__, 'numpy':np.__version__, 'pyarrow':pyarrow.__version__}

        def save():
            # 状态文件原子替换，只有验证和打包完成才标记 PASS。
            tmp = status.with_suffix('.tmp')
            tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
            tmp.replace(status)

        def say(msg):
            print(msg, flush=True)
            with log.open('a', encoding='utf-8') as f:
                f.write(f'{now()} {msg}\n')

        def step(name, command, separate_log=None):
            # 实时记录子进程输出，同时显示在终端，异常退出立即停止后续阶段。
            state['steps'][name]={'status':'RUNNING', 'command':[str(x) for x in command], 'started_utc':now()}
            save()
            say(f'开始 {name}：{command}')
            with (separate_log or log).open('a', encoding='utf-8') as f:
                with subprocess.Popen([str(x) for x in command], cwd=ROOT, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
                                      env={**os.environ, 'PYTHONUNBUFFERED':'1', 'PYTHONIOENCODING':'utf-8'}) as proc:
                    for line in proc.stdout:
                        print(line, end='', flush=True)
                        f.write(line); f.flush()
                    code=proc.wait()
            state['steps'][name].update(status='PASS' if code==0 else 'FAIL', exit_code=code, completed_utc=now())
            save()
            if code: raise RuntimeError(f'{name}失败，退出码 {code}；请查看 {log}')

        save()
        say(f'本次运行目录：{out}')
        try:
            # 正式输入仅允许官方月度 Parquet；禁止旧代码的 CSV 回退误用人工数据。
            for m in range(1, 13):
                stem=f'yellow_tripdata_2024-{m:02d}'
                p=raw/(stem+'.parquet')
                if not p.is_file() and (raw/(stem+'.csv')).exists():
                    raise ValueError(f'发现可能触发 CSV 回退的文件：{stem}.csv，请移出原始数据目录')
                if args.no_download and not p.is_file():
                    raise FileNotFoundError(p)
            if args.no_download and not (raw/'taxi_zone_lookup.csv').is_file():
                raise FileNotFoundError(raw/'taxi_zone_lookup.csv')
            if args.known_gap_file and not Path(args.known_gap_file).expanduser().is_file():
                raise FileNotFoundError(args.known_gap_file)
            # 磁盘检查为提示，不把预估大小当作实际数据统计。
            free=shutil.disk_usage(out).free
            say(f'运行目录所在磁盘剩余 {free/1024**3:.2f} GiB（建议预留至少 15 GiB）')
            step('人工清洗自测（非正式统计）', [sys.executable, SCRIPT, 'test-cleaning'], out/'synthetic_tests.log')
            step('人工面板自测（非正式统计）', [sys.executable, SCRIPT, 'test-panel'], out/'synthetic_tests.log')
            with (out/'environment.txt').open('w', encoding='utf-8') as f:
                subprocess.run([sys.executable, '-m', 'pip', 'freeze'], stdout=f, check=True)
            cmd=[sys.executable, SCRIPT, 'clean', '--raw-dir', raw, '--output-dir', out/'cleaned']
            if not args.no_download: cmd.append('--download')
            step('真实数据清洗', cmd)
            manifest=json.loads((out/'cleaned/manifest.json').read_text(encoding='utf-8'))
            # 再次核对来源清单，确保没有把 CSV 夹具当作正式月度输入。
            months=[x for x in manifest['sources'] if x['month']!='lookup']
            if (not manifest['all_12_months_processed'] or sorted(x['month'] for x in months)!=[f'2024-{i:02d}' for i in range(1, 13)]
                    or any(x['source_format']!='parquet' for x in months)):
                raise ValueError('正式输入不是全年 12 个月 Parquet')
            state['source_download_receipts_verified']=sum(x['download_date_status']=='verified_receipt' for x in manifest['sources'])
            save()
            cmd=[sys.executable, SCRIPT, 'panel', '--cleaned-dir', out/'cleaned', '--output-dir', out/'panel',
                 '--reference', args.reference, '--ratio', '0.1', '--min-reference', '4']
            if args.known_gap_file: cmd += ['--known-gap-file', Path(args.known_gap_file).expanduser().resolve()]
            step('真实面板构建', cmd)
            step('独立验证', [sys.executable, SCRIPT, 'validate', '--cleaned-dir', out/'cleaned',
                             '--panel-dir', out/'panel', '--report', out/'validation_report.json'])
            report=json.loads((out/'validation_report.json').read_text(encoding='utf-8'))
            if report['status']!='PASS': raise RuntimeError('独立验证未通过')
            state['counts']=report['counts']
            say('独立验证通过。下面打包可分享的面板及统计证据；原始及逐月清洗数据仍保留在本机。')
            # 先打包，再标记成功，压缩包不包含原始行程或人工测试输出目录。
            paths=[out/'cleaned'/n for n in ['cleaning_summary.csv', 'data_source_manifest.csv', 'manhattan_zones.csv', 'cleaning.log', 'manifest.json']]
            paths += [p for p in (out/'panel').iterdir() if p.is_file()]
            paths += [out/'validation_report.json', out/'environment.txt', log, out/'synthetic_tests.log']
            bundle=out/'Team15_Stage04_Results.zip'
            pending=bundle.with_suffix('.zip.part')
            with zipfile.ZipFile(pending, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
                for p in paths: z.write(p, p.relative_to(out))
                # 字典内嵌在合并代码中，独立运行不需要额外 CSV 文件。
                z.writestr('data_dictionary.csv', DATA_DICTIONARY_BYTES)
                state.update(status='PASS', completed_utc=now(), result_zip=str(bundle),
                             scope='全年 Parquet 清洗及面板一致性验证；不证明官方覆盖完整性；不验证特征完整样本或共同测试索引')
                z.writestr('stage04_status.json', json.dumps(state, ensure_ascii=False, indent=2))
            with zipfile.ZipFile(pending) as z:
                if z.testzip() is not None: raise RuntimeError('结果压缩包校验失败')
            pending.replace(bundle)
            save()
            print(f'结果包已生成：{bundle}', flush=True)
        except BaseException as e:
            (out/'Team15_Stage04_Results.zip.part').unlink(missing_ok=True)
            state.update(status='FAIL', completed_utc=now(), error=str(e))
            save()
            say(f'运行未完成：{e}；失败目录不能作为正式交付。')
            raise

    def cli(argv=None):
        parser=argparse.ArgumentParser(description='八、全年自动运行与打包')
        parser.add_argument('--raw-dir', default=str(ROOT/'data/raw'), help='官方原始文件目录')
        parser.add_argument('--runs-dir', default=str(ROOT/'runs'), help='每次独立运行的输出根目录')
        parser.add_argument('--no-download', action='store_true', help='已有12个月Parquet和区域表时使用')
        parser.add_argument('--reference', choices=['train', 'full_year'], default='train', help='覆盖参照期；默认训练期，全年参照仅用于口径对比')
        parser.add_argument('--known-gap-file', help='可选：有依据的覆盖中断CSV')
        run(parser.parse_args(argv))

    return SimpleNamespace(SCRIPT=SCRIPT, ROOT=ROOT, now=now, run=run, cli=cli)


pipeline = _create_pipeline()


# 九、统一入口
def run_tests(classes):
    """执行指定人工测试；有失败时返回非零状态，阻止正式运行。"""
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls) for cls in classes)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def main(argv=None):
    """默认运行全年流程；也可以单独执行清洗、面板、验证、基线或测试。"""
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = {
        'all': (pipeline.cli, '全年真实数据运行（默认）'),
        'clean': (cleaning.cli, '按月清洗'),
        'panel': (panel.cli, '区域—小时面板'),
        'validate': (validator.cli, '独立验证'),
        'baseline': (baseline.cli, '基线评价及外部预测合并'),
        'test': (lambda args: run_tests([CleaningTests, PanelTests]), '全部19项人工测试'),
        'test-cleaning': (lambda args: run_tests([CleaningTests]), '清洗人工测试'),
        'test-panel': (lambda args: run_tests([PanelTests]), '面板人工测试'),
    }
    if argv and argv[0] in ('-h', '--help'):
        print(__doc__)
        for name, (_, description) in commands.items():
            print(f'  {name:15s} {description}')
        print('各子命令参数：python Team15_Member1_All_In_One.py <子命令> --help')
        return 0
    if argv and argv[0] in commands:
        command = argv.pop(0)
    elif not argv or argv[0].startswith('-'):
        command = 'all'
    else:
        raise SystemExit(f'未知子命令：{argv[0]}，请使用 --help')
    if command.startswith('test') and argv:
        raise SystemExit('测试子命令不接受额外参数')
    result = commands[command][0](argv)
    return result if isinstance(result, int) else 0


if __name__ == '__main__':
    sys.exit(main())

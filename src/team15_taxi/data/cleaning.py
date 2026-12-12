"""Team 15 数据阶段：官方行程清洗与来源记录。"""

from types import SimpleNamespace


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

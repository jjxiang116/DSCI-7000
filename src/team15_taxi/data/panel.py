"""Team 15 数据阶段：曼哈顿区域小时面板构建。"""

from types import SimpleNamespace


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
        cov['dow'] = cov['pickup_hour'].dt.day_of_week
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
            panel = panel.merge(zones[['LocationID', 'Zone']], on='LocationID', how='left', validate='many_to_one')
            panel['datetime'] = panel['pickup_hour']
            # 只有通过覆盖代理筛查的小时才允许补零，其他小时所有区域均缺失。
            panel['pickup_count'] = panel['observed_count'].astype(float).where(panel['coverage_flag'].eq('usable_proxy'))
            panel = panel[['datetime', 'LocationID', 'Zone', 'pickup_hour', 'pickup_count', 'observed_count', 'split', 'dst_affected', 'coverage_flag', 'status']]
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

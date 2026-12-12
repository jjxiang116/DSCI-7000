"""Team 15 数据阶段：面板与数据质量独立验证。"""

from types import SimpleNamespace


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
        p = pd.read_csv(root / 'zone_hour_panel.csv', parse_dates=['datetime', 'pickup_hour'], dtype={'Zone':'string'})
        c = pd.read_csv(root / 'coverage_flag.csv', parse_dates=['pickup_hour'], keep_default_na=False, na_values={'reference_median':[''], 'threshold':['']})
        require(p['datetime'].equals(p['pickup_hour']), 'datetime 必须与 pickup_hour 完全一致')
        zone_names = zones.set_index('LocationID')['Zone']
        require(p['Zone'].notna().all() and p['Zone'].equals(p['LocationID'].map(zone_names).astype('string')), '面板 Zone 与官方区域映射不一致')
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
        groups = ref.groupby([ref.index.day_of_week, ref.index.hour])
        medians, ns = groups.median().to_dict(), groups.size().to_dict()
        med = np.array([medians.get((t.day_of_week, t.hour), np.nan) for t in hours])
        n = np.array([ns.get((t.day_of_week, t.hour), 0) for t in hours])
        threshold = med * m['coverage_ratio']
        require(equal_number(med, c['reference_median']) and equal_number(n, c['reference_n']) and equal_number(threshold, c['threshold']), '覆盖参照/阈值不正确')
        require(equal_number(hours.day_of_week, c['dow']) and equal_number(hours.hour, c['hour']), '星期或小时字段不一致')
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
        return {'status':'PASS', 'checked_utc':datetime.now(timezone.utc).isoformat(), 'panel_manifest_sha256':sha256_file(root/'panel_manifest.json'), 'checks':['输入输出指纹', 'datetime与pickup_hour完全一致', 'Zone官方区域映射一致', '完整区域小时索引', '逐月与DST计数守恒', '覆盖参照及标记', '目标零值与缺失', '样本流程表', '时间分割'], 'counts':counts, 'coverage_verified':False, 'scope':'面板一致性验证；不独立证明真实数据覆盖；不验证特征完整或共同测试样本'}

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

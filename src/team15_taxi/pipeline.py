# -*- coding: utf-8 -*-
"""Team 15 2024 年黄色出租车需求预测的统一业务流水线。

业务执行顺序：数据清洗 → 区域小时面板 → 独立验证 → 模型实验与统一评估。
所有阶段由 ``team15-taxi`` / ``python -m team15_taxi`` 唯一入口调度。
"""
import sys
import argparse
import unittest
from pathlib import Path
from types import SimpleNamespace


# 一、数据清洗
from .data.cleaning import cleaning




# 二、区域—小时面板构建
from .data.panel import panel




# 三、独立数据验证
from .data.validator import validator




# 四、基线与评价
from . import evaluation as baseline
from . import eda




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
        cls.p = pd.read_csv(cls.output/'zone_hour_panel.csv', parse_dates=['datetime', 'pickup_hour']).set_index(['LocationID', 'pickup_hour'])
        cls.panel_export = pd.read_csv(cls.output/'zone_hour_panel.csv', parse_dates=['datetime', 'pickup_hour'])
        cls.c = pd.read_csv(cls.output/'coverage_flag.csv', parse_dates=['pickup_hour']).set_index('pickup_hour')

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_01_full_grid(self):
        self.assertEqual(list(self.panel_export.columns[:4]), ['datetime', 'LocationID', 'Zone', 'pickup_hour'])
        self.assertTrue(self.panel_export['datetime'].equals(self.panel_export['pickup_hour']))
        self.assertEqual(self.panel_export['Zone'].tolist(), self.panel_export['LocationID'].map({1:'A', 2:'B', 3:'C'}).tolist())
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
        meta = json.loads(mp.read_text(encoding='utf-8'))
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

    # 包源码位于 src/team15_taxi；默认数据目录相对仓库根目录解析。
    ROOT = Path(__file__).resolve().parents[2]
    ENTRY = [sys.executable, '-m', 'team15_taxi']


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
        status = out/'run_status.json'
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
            # 正式数据处理前先跑完整测试集；合成夹具绝不进入正式研究统计。
            step('自动化测试：清洗、面板、数据契约与特征时序', [*ENTRY, 'test'], out/'synthetic_tests.log')
            # 使用标准库记录实际安装版本，不依赖虚拟环境是否包含 pip 命令。
            from importlib.metadata import distributions
            installed = sorted(
                (dist.metadata.get('Name', '').strip(), dist.version)
                for dist in distributions()
                if dist.metadata.get('Name')
            )
            with (out/'environment.txt').open('w', encoding='utf-8') as f:
                for name, version in installed:
                    f.write(f'{name}=={version}\n')
            cmd=[*ENTRY, 'clean', '--raw-dir', raw, '--output-dir', out/'cleaned']
            if not args.no_download: cmd.append('--download')
            # 第一步：只保留官方字段，按月校验并清洗黄色出租车行程。
            step('第一步：清洗官方行程数据', cmd)
            manifest=json.loads((out/'cleaned/manifest.json').read_text(encoding='utf-8'))
            # 再次核对来源清单，确保没有把 CSV 夹具当作正式月度输入。
            months=[x for x in manifest['sources'] if x['month']!='lookup']
            if (not manifest['all_12_months_processed'] or sorted(x['month'] for x in months)!=[f'2024-{i:02d}' for i in range(1, 13)]
                    or any(x['source_format']!='parquet' for x in months)):
                raise ValueError('正式输入不是全年 12 个月 Parquet')
            state['source_download_receipts_verified']=sum(x['download_date_status']=='verified_receipt' for x in manifest['sources'])
            save()
            cmd=[*ENTRY, 'panel', '--cleaned-dir', out/'cleaned', '--output-dir', out/'panel',
                 '--reference', args.reference, '--ratio', '0.1', '--min-reference', '4']
            if args.known_gap_file: cmd += ['--known-gap-file', Path(args.known_gap_file).expanduser().resolve()]
            # 第二步：匹配 Manhattan 区域，补齐完整小时索引并审计零值/DST/覆盖异常。
            step('第二步：构建区域小时面板', cmd)
            # 第三步：重新核验上游来源、行数守恒和面板唯一键。
            step('第三步：独立验证面板', [*ENTRY, 'validate', '--cleaned-dir', out/'cleaned',
                             '--panel-dir', out/'panel', '--report', out/'validation_report.json'])
            report=json.loads((out/'validation_report.json').read_text(encoding='utf-8'))
            if report['status']!='PASS': raise RuntimeError('独立验证未通过')
            state['counts']=report['counts']
            # 第四步：从通过验证的面板生成 RQ1 描述统计与核心图表。
            step('第四步：描述统计与时空探索分析', [*ENTRY, 'eda',
                 '--panel', out/'panel'/'zone_hour_panel.csv', '--output-dir', out/'eda'])
            # 第五步只读同一份已验证面板；各模型及消融实验共用预测样本。
            step('第五步：模型实验与统一评估', [*ENTRY, 'experiment',
                 '--panel', out/'panel'/'zone_hour_panel.csv', '--output-dir', out/'experiments'])
            say('探索分析和模型实验完成。打包面板、场景结果和可追溯质量证据；原始及逐月清洗数据仍保留在本机。')
            # 打包可交付分析结果，但不包含原始行程或人工测试临时目录。
            paths=[out/'cleaned'/n for n in ['cleaning_summary.csv', 'data_source_manifest.csv', 'manhattan_zones.csv', 'cleaning.log', 'manifest.json']]
            paths += [p for p in (out/'panel').iterdir() if p.is_file()]
            paths += [p for p in (out/'eda').rglob('*') if p.is_file()]
            paths += [p for p in (out/'experiments').rglob('*') if p.is_file()]
            paths += [out/'validation_report.json', out/'environment.txt', log, out/'synthetic_tests.log']
            bundle=out/'Team15_2024_Analysis_Results.zip'
            pending=bundle.with_suffix('.zip.part')
            with zipfile.ZipFile(pending, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
                for p in paths: z.write(p, p.relative_to(out))
                # 字典内嵌在合并代码中，独立运行不需要额外 CSV 文件。
                z.write(ROOT/'deliverables/07_appendix/data_dictionary.csv', 'data_dictionary.csv')
                state.update(status='PASS', completed_utc=now(), result_zip=str(bundle),
                             scope='全年 Parquet 清洗、面板核验与模型共同测试集评估；覆盖异常仅为代理筛查，不证明官方源完整性')
                z.writestr('run_status.json', json.dumps(state, ensure_ascii=False, indent=2))
            with zipfile.ZipFile(pending) as z:
                if z.testzip() is not None: raise RuntimeError('结果压缩包校验失败')
            pending.replace(bundle)
            save()
            print(f'结果包已生成：{bundle}', flush=True)
        except BaseException as e:
            (out/'Team15_2024_Analysis_Results.zip.part').unlink(missing_ok=True)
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

    return SimpleNamespace(ROOT=ROOT, now=now, run=run, cli=cli)


pipeline = _create_pipeline()


def experiments_cli(argv=None):
    """延迟加载模型阶段，保持数据清洗命令不依赖模型模块初始化。"""
    from .experiments import cli
    return cli(argv)


# 九、统一入口
def run_tests(classes):
    """执行指定人工测试；有失败时返回非零状态，阻止正式运行。"""
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls) for cls in classes)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def run_all_tests():
    """通过唯一 CLI 入口运行内嵌测试和仓库中的数据契约测试。"""
    result = run_tests([CleaningTests, PanelTests])
    if result:
        return result
    tests_dir = pipeline.ROOT / 'tests'
    if not tests_dir.is_dir():
        return 0
    import subprocess
    return subprocess.call(
        [sys.executable, '-m', 'unittest', 'discover', '-s', str(tests_dir), '-v'],
        cwd=pipeline.ROOT,
    )


def dispatch(argv=None):
    """由 package 唯一入口调度年度流程或单独重跑一个阶段。"""
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = {
        'all': (pipeline.cli, '第一步清洗 → 第二步面板 → 第三步验证 → 第四步建模评估（默认）'),
        'clean': (cleaning.cli, '第一步：按月清洗官方行程数据'),
        'panel': (panel.cli, '第二步：构建区域—小时面板'),
        'validate': (validator.cli, '第三步：独立验证面板及数据质量'),
        'baseline': (baseline.cli, '复用统一评价模块计算季节性基线'),
        'eda': (eda.cli, '第四步：生成 RQ1 描述统计和时空图表'),
        'experiment': (lambda args: experiments_cli(args), '第五步：训练模型并统一评估'),
        'test': (lambda args: run_all_tests(), '全部数据清洗、面板、输入契约与特征时序测试'),
        'test-cleaning': (lambda args: run_tests([CleaningTests]), '清洗自动化测试'),
        'test-panel': (lambda args: run_tests([PanelTests]), '面板自动化测试'),
    }
    if argv and argv[0] in ('-h', '--help'):
        print(__doc__)
        for name, (_, description) in commands.items():
            print(f'  {name:15s} {description}')
        print('各子命令参数：python -m team15_taxi <子命令> --help')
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

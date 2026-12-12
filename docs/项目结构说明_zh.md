# Team 15 项目目录与文件说明

## 根目录

```text
.
├── README.md
├── pyproject.toml
├── uv.lock
├── Team15_DSCI7000_五人小组任务分工.docx    （本地任务书；按原仓库规则不进入版本控制）
├── data/
│   └── raw/                                  （运行时下载的年度源文件；Git 忽略）
├── docs/
│   ├── 项目启动说明_zh.md
│   └── 项目结构说明_zh.md
├── src/
│   ├── team15_taxi/
│   ├── resources/
│   └── utils/
├── tests/
├── runs/                                     （每次运行独立输出；Git 忽略）
└── deliverables/
    ├── 00_admin/
    ├── 01_data/
    ├── 02_eda/
    ├── 03_models/
    ├── 04_models/
    ├── 05_evaluation/
    ├── 06_paper/
    └── 07_appendix/
```

## 配置和项目入口

| 路径 | 用途 |
|---|---|
| `README.md` | 项目目标、依赖安装、统一启动方式和业务流程概览。 |
| `pyproject.toml` | 包元信息、Python 版本、运行依赖、唯一 CLI 命令及测试配置。 |
| `uv.lock` | 固定可复现的依赖版本及其解析结果。 |
| `.gitignore` | 排除虚拟环境、原始行程、逐次运行输出等不应默认提交的文件。 |
| `Team15_DSCI7000_五人小组任务分工.docx` | 原始业务任务书；当前规则将其排除在版本控制之外。 |

## Python 源码

| 路径 | 用途 |
|---|---|
| `src/team15_taxi/__init__.py` | 包版本信息。 |
| `src/team15_taxi/main.py` | 唯一命令行业务入口，调用总流程调度函数。 |
| `src/team15_taxi/__main__.py` | 支持 `python -m team15_taxi`，转交给同一个入口。 |
| `src/team15_taxi/pipeline.py` | `all` 流程及子命令调度；负责运行测试、下载/清洗、面板、独立核验、RQ1、模型评估和结果 ZIP 打包。 |
| `src/team15_taxi/data/__init__.py` | 数据处理子包说明。 |
| `src/team15_taxi/data/cleaning.py` | 按月读取官方 TLC 数据、核对字段、过滤错误记录、匹配曼哈顿区域，并记录来源指纹及数量守恒。 |
| `src/team15_taxi/data/panel.py` | 聚合区域—小时计数、建立完整时间索引、审计零值/DST/覆盖状态、输出面板与样本流程。 |
| `src/team15_taxi/data/validator.py` | 独立复核清洗输入、面板键、指纹、时间索引、覆盖标志和样本流。 |
| `src/team15_taxi/evaluation.py` | 时间切分、历史基线、节假日/高峰标记、外部预测合并、统一指标与共同样本筛选。 |
| `src/team15_taxi/eda.py` | RQ1 的整体和区域描述统计、24 小时/工作日与周末/月度曲线、区域排行图及中文结果摘要。高峰分类复用训练期判定规则。 |
| `src/team15_taxi/experiments.py` | 时间及滞后特征、线性回归/随机森林/梯度提升训练、验证集调参、测试对比、特征增量、分组与周月稳定性、敏感性、置换重要性和区域误差。 |
| `src/resources/data_dictionary_trip_records_yellow.pdf` | NYC TLC 黄色出租车字段字典参考。 |
| `src/resources/taxi_zone_lookup.csv` | 随源码提供的区域参考表；正式流程会下载并核验当次源数据目录中的官方区域表。 |
| `src/utils/__init__.py` | 原有辅助包占位；当前业务实现由 `team15_taxi` 包负责。 |

## 测试

| 路径 | 用途 |
|---|---|
| `tests/test_data_contracts.py` | 校验输入字段、计数和预测合法性，检查缺失分组、时间滞后无未来泄漏、零基线误差和高峰选择规则。 |
| `tests/test_eda.py` | 使用全年小型合成面板检查 EDA 必需表格、四张图、DST 排除以及区域误差汇总。 |
| `src/team15_taxi/pipeline.py` 内的测试类 | 通过唯一 CLI 的 `test` 命令运行清洗、面板、DST、覆盖筛查、指纹和阶段交接测试；人工构造样本不进入正式研究结果。 |

## `deliverables/` 结果目录

| 路径 | 交付内容 |
|---|---|
| `deliverables/00_admin/` | DOCX 业务要求与实现文件、结果验收口径对照，以及按任务书逐项核对文件与指标的复核记录。 |
| `deliverables/01_data/cleaning_summary.csv` | 2024 年逐月原始行数、过滤原因计数和保留记录数。 |
| `deliverables/01_data/data_source_manifest.csv` | 13 个来源文件的字段、字节数、下载凭据状态及 SHA-256。 |
| `deliverables/01_data/zone_lookup.csv` | 纳入的官方 Manhattan 区域编号及名称。 |
| `deliverables/01_data/zone_hour_panel.csv` | 69 区域 × 8,784 小时的完整年度分析面板。 |
| `deliverables/01_data/coverage_flag.csv`、`sample_flow.csv` | 小时覆盖状态与分割后的样本数量追踪。 |
| `deliverables/01_data/panel_manifest.json`、`validation_report.json` | 面板生成参数/指纹及独立核验结果。 |
| `deliverables/02_eda/` | RQ1 统计 CSV、训练期高峰规则审计、中文结果摘要及 `figures/` 中四张图。 |
| `deliverables/03_models/` | 全方法总体指标、主模型比较和 100,671 行共同测试预测（压缩 CSV）。 |
| `deliverables/04_models/` | 特征增量/消融结果、验证调参、拟合时间与完整模型配置。 |
| `deliverables/05_evaluation/` | 峰/非峰、高/低需求分组，逐区域误差，周/月稳定性、敏感性、种子变化、置换重要性和两张评估图。 |
| `deliverables/06_paper/` | 由本次统计表支持的方法与结果/讨论初稿。 |
| `deliverables/07_appendix/Team15_2024_Analysis_Results.zip` | 完整的面板、来源、质量核验、探索统计、模型结果、图表及运行环境归档。 |
| `deliverables/07_appendix/data_dictionary.csv` | 面板和核验文件字段说明。 |
| `deliverables/07_appendix/environment.txt` | 正式运行时记录的已安装包版本。 |
| `deliverables/07_appendix/交付结果索引_zh.md` | 快速定位场景结果及归档内容。 |

`data/raw/`、`runs/`、`.venv/` 为运行数据/环境目录，不作为代码交付内容。`data/raw/` 和 `runs/` 被 `.gitignore` 排除；`deliverables/` 保存本次分析快照。原始年度出租车行程不包含在结果 ZIP 内，完整重跑需从官方来源下载。

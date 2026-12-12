# Team 15｜曼哈顿黄色出租车小时级上车量预测

本项目研究对象为 2024 年 NYC 黄色出租车已记录的上车行程，按 TLC Taxi Zone 与纽约当地小时聚合，比较季节性基线、随机森林和梯度提升模型。它不代表 Uber、Lyft、绿色出租车或全部潜在交通需求。数据字段、时间边界、过滤规则和验收口径以仓库中的小组任务书为准。

## Vercel 部署入口

`pyproject.toml` 将 `app:app` 配置为 Vercel Python Runtime 入口。部署服务只需 FastAPI，提供服务信息接口 `/` 与健康检查 `/health`；研究面板仍通过分析流水线和交付文件使用，不会由此 API 对外提供。分析流水线依赖作为 `analysis` 可选项，不进入 Vercel Function；`vercel.json` 同时排除本地虚拟环境、缓存及研究数据文件。

## 环境安装

需要 Python 3.10 或更高版本。仓库提供 `uv.lock`，建议按锁文件安装：

```bash
uv sync --extra analysis
uv run --extra analysis team15-taxi --help
```

数据分析命令行只有一个业务入口；以下为等价启动形式：

```bash
uv run --extra analysis team15-taxi --help
uv run --extra analysis python -m team15_taxi --help
```

## 完整流程

完整流程会从 NYC TLC 官方源下载缺失的 2024 年月度 Parquet 行程文件与区域对照表，并运行模型分析：

```bash
uv run --extra analysis team15-taxi all --raw-dir data/raw --runs-dir runs
```

若已提前下载全部官方 Parquet 与 `taxi_zone_lookup.csv`，可追加 `--no-download`，让流程仅检查本地文件。

正式步骤前先运行清洗与面板自动化测试；测试夹具只用于验证程序，不进入研究结果。完整业务流程依次为：

1. 清洗官方行程，核验 12 个月来源、字段和数量守恒，输出来源指纹与逐月质量记录。
2. 按官方 Taxi Zone 匹配 Manhattan 区域，构建完整的区域 × 本地小时面板，并记录零值、覆盖异常和夏令时标签。
3. 独立核验上游/输出指纹、数量守恒、面板完整性和时间切分。
4. 在通过验证的面板上完成 RQ1 描述统计、时段/星期/月度/区域分析，导出统计表和四张图。
5. 在共同有效样本上训练及比较前一小时/日/周基线、线性回归、随机森林和梯度提升，生成总体及区域误差、消融实验、测试预测与图表。

每次完整运行都写入独立 `runs/` 子目录；仅当全部阶段完成且 ZIP 校验通过时才标记成功。原始月文件不会写入交付 ZIP。高峰判定先检查预设时段与训练期七个最高工作日小时的重合度；重合少于 5 小时则依任务书预先规定的规则改用训练期时段，并记录审计表，验证期和测试期不参与选择。覆盖异常检测是基于历史同星期、同时段总量的代理筛查，不等于对源数据真实完整性的证明；春季缺失小时与秋季重复小时按任务书进行审计并从目标样本中排除。

## 单独运行阶段

```bash
uv run --extra analysis team15-taxi test
uv run --extra analysis team15-taxi clean --help
uv run --extra analysis team15-taxi panel --help
uv run --extra analysis team15-taxi validate --help
uv run --extra analysis team15-taxi baseline --help
uv run --extra analysis team15-taxi eda --help
uv run --extra analysis team15-taxi experiment --help
```

`all` 的正式结果要求完整的全年官方 Parquet 数据与区域对照表。仓库不包含原始行程数据；程序不会把其他数据集、合成测试样本或不完整月份当作正式研究结果。

## 包结构

- `src/team15_taxi/main.py`：唯一命令行入口。
- `src/team15_taxi/pipeline.py`：清洗、区域小时面板、独立验证与完整流程编排。
- `src/team15_taxi/evaluation.py`：共同时间切分、季节性基线与统一指标实现。
- `src/team15_taxi/experiments.py`：时间特征、滞后特征、模型实验、分组分析与图表。
- `src/team15_taxi/eda.py`：RQ1 描述统计、时空分析和四张核心图表。
- `src/team15_taxi/__main__.py`：模块启动适配层。

## 中文项目文档与分析交付

- [项目启动说明](docs/项目启动说明_zh.md)
- [项目结构说明](docs/项目结构说明_zh.md)
- [业务场景与实现对照](deliverables/00_admin/业务场景实现与验收对照_zh.md)
- [结果与讨论初稿](deliverables/06_paper/研究方法与结果讨论初稿_zh.md)
- [分场景结果索引](deliverables/07_appendix/交付结果索引_zh.md)

# 业务场景与代码、结果对应表

本文件把小组任务书中的统一口径、成员模块及 RQ1–RQ5 对应到仓库实现和已交付结果。所有模型测试统计均来自 2024 年 11—12 月共同测试样本；场景分组按训练期规则确定，数字可由对应 CSV 和代码重算。

| 场景 | 业务问题与处理规则 | 主要代码 | 对应结果 |
|---|---|---|---|
| 数据源与过滤（成员1） | 下载全年12个月黄色出租车 Parquet 与区域表；校验字段和月份；以本地上车时间、PULocationID 关联官方 LocationID；按 Borough=Manhattan 筛选；逐月记录过滤原因、来源指纹和数量守恒。 | `src/team15_taxi/data/cleaning.py`；统一执行见 `pipeline.py` | `deliverables/01_data/cleaning_summary.csv`、`data_source_manifest.csv`、`zone_lookup.csv`；完整证据在结果 ZIP 的 `cleaned/`。 |
| 区域小时面板、零值与 DST（成员1） | 对每个入选区域建立全年小时索引。通过覆盖代理筛查的无记录小时记为有效零；已知中断、覆盖异常及夏令时特殊标签保持缺失。春季不存在小时、秋季歧义小时不得静默并入普通小时。 | `src/team15_taxi/data/panel.py` | `01_data/zone_hour_panel.csv`、`coverage_flag.csv`、`sample_flow.csv`、`panel_manifest.json`。 |
| 面板独立核验（全组） | 重新检查输入/输出指纹、区域小时键唯一及完整、逐月记录数、DST数量、覆盖阈值、零/缺失规则和样本流程；核验通过不代表外部源完整性已被证明。 | `src/team15_taxi/data/validator.py` | `01_data/validation_report.json`。 |
| RQ1 时空描述（成员2） | 计算总量、均值、中位数、标准差、最大值、零值率；比较24小时、工作日/周末/联邦节假日、月度和区域差异；按所有区域输出完整统计，不仅列举头部区域。每图附单位、标题、来源。 | `src/team15_taxi/eda.py` | `02_eda/` 下6张统计表、4张核心图、`RQ1_results_zh.md` 和高峰审计。 |
| 高峰规则（成员2、5协作） | 预设非节假日工作日小时 `[7, 8, 9, 16, 17, 18, 19]`。按事先声明的规则，若其与训练期上车量最高的7小时重合少于5个，则使用训练期最高7小时。当前训练数据选出 `[15, 16, 17, 18, 19, 20, 21]`，重合4小时；不使用验证期或测试期选时段。 | `experiments.py` 的 `peak_check`、`resolve_peak_hours`；RQ1 由 `eda.py` 调用同一判定函数 | `02_eda/peak_hour_audit.csv`、结果归档 `experiments/T0b_peak_hour_check.csv`。 |
| RQ2 季节性基线与随机森林（成员3） | 预测同一区域下一小时上车数；统一比较 naive-1h、naive-24h、naive-168h、线性回归与 RF。模型输入包括小时、星期、节假日、区域独热编码及历史数据；测试集不是随机抽样。 | `src/team15_taxi/evaluation.py`、`src/team15_taxi/experiments.py` | `03_models/overall_model_metrics.csv`、`main_model_comparison.csv`、`test_predictions.csv.gz`、`04_models/experiment_config.json`。 |
| RQ3 梯度提升与特征消融（成员4） | 对照 F0 时间/区域特征、F1 周期滞后、逐时滞后和 F2 滚动统计，其他算法、数据切分和评价样本保持一致。滚动特征先移位；验证集选参；另测 `lag_2`/错开滚动、Poisson 损失及随机种子。 | `src/team15_taxi/experiments.py` 的 `build_features`、`config_columns`、`tune`、`table_increment` | `04_models/feature_increment.csv`、`validation_tuning.csv`、`fit_times.csv`；逐样本预测含于 `03_models/test_predictions.csv.gz`。 |
| RQ4 共同比较、分组与区域误差（成员5） | 检查每种模型的共同样本，报告 MAE/RMSE/WAPE、峰/非峰、高/低需求组及逐区域误差。高/低需求阈值从训练期各区平均小时上车量的中位数得出，不用测试数据划分。 | `evaluation.py`、`experiments.py` 的 `evaluate`、`table_grouped`、`table_zone_errors` | `05_evaluation/group_error_analysis.csv`、`zone_error_analysis.csv`、`weekly_monthly_stability.csv`、`stability_summary.csv`。 |
| RQ5 特征解释与应用边界（成员5） | 使用置换重要性描述特征对模型误差的关联贡献，不作因果解释；检查周/月稳定性和参数敏感性；结论限定于黄色出租车已记录上车量。 | `src/team15_taxi/experiments.py` 的 `table_importance`、`table_stability`；结果讨论见 `06_paper/` | `05_evaluation/permutation_importance.csv`、`sensitivity_analysis.csv`、`seed_variation.csv`、评估图及中文结果讨论。 |
| 可复现性与团队交叉审核（全组） | 记录参数、随机种子、软件版本、下载凭据、输入输出指纹、分割边界和预测文件；统计表与结论回指到代码输出。引用、APA格式、文献审核及课程声明仍由全组完成。 | `pipeline.py`、各模块清单文件及测试 | `07_appendix/Team15_2024_Analysis_Results.zip`、`environment.txt`、`data_dictionary.csv`。 |

## 本次全年数据检查摘要

- 2024 全年官方 Parquet 文件 12 份，区域查找表 1 份；运行状态及来源文件收据记录在完整归档中。
- 共 69 个 Manhattan Taxi Zone，每区 8,784 个本地小时标签，面板合计 606,096 行；有效目标 605,958 行，138 行对应两个 DST 标签（每个标签每区一行）。
- 清洗并聚合后保留 36,401,708 条上车记录。独立面板核验结果为 `PASS`；覆盖代理未发现普通低量缺失小时，但这不是对 TLC 源完整性的独立证明。
- 共同测试样本为 100,671 条区域—小时记录。RF-F2 与 GBDT-F2 的模型预测及对比来自原已完成运行；新增区域误差表和修正后的时间分组表由同一份预测重新汇总，没有重新拟合模型。

## 解释限制

1. `observed_count` 是审核计数，不得绕开 `pickup_count` 的覆盖状态作为模型标签。
2. 当前一步滚动预测会在每个目标小时使用此前已经观察到的上车量；这与无后续观测的多步预测不同。
3. 覆盖阈值是基于历史总量的代理筛查，不能证实数据源没有系统性漏报。
4. 区域误差和置换重要性描述关联与误差表现，不用于因果推断。
5. 课程任务书要求团队自行填写的 AI 辅助说明、成员确认、APA引用及论文终稿审核，需按实际情况和课程要求完成；交付文件不代替这些团队责任。

# Team 15 结果文件索引

完整证据归档：`Team15_2024_Analysis_Results.zip`。其中包含原始运行保存的清洗质量记录、面板、覆盖表、验证结果、模型预测、模型实验表、图表、字段字典、软件环境及运行日志；新增 RQ1 输出和 T8 区域误差表也已纳入。

## 按场景定位

| 文件夹 | 内容 | 重点文件 |
|---|---|---|
| `00_admin/` | 业务场景与实现/验收要求映射、DOCX 逐项交付复核 | `业务场景实现与验收对照_zh.md`、`DOCX逐项交付复核_zh.md` |
| `01_data/` | 清洗、源文件清单、区域表、完整分析主面板、覆盖状态、样本流、核验报告 | `zone_hour_panel.csv`、`cleaning_summary.csv`、`validation_report.json` |
| `02_eda/` | RQ1 整体/区域/时段/月度统计、训练期高峰规则审计及四图 | `RQ1_results_zh.md`、`peak_hour_audit.csv`、`figures/` |
| `03_models/` | 总体模型指标、主模型比较、所有方法的共同测试预测 | `overall_model_metrics.csv`、`main_model_comparison.csv`、`test_predictions.csv.gz` |
| `04_models/` | 时间/区域与历史特征增量、验证调参、拟合时间、配置清单 | `feature_increment.csv`、`experiment_config.json` |
| `05_evaluation/` | 峰/非峰及需求组误差、周月稳定性、敏感性、随机种子、置换重要性、区域误差 | `group_error_analysis.csv`、`zone_error_analysis.csv`、`permutation_importance.csv` |
| `06_paper/` | 方法、RQ1—RQ5 数值和讨论初稿 | `研究方法与结果讨论初稿_zh.md` |
| `07_appendix/` | 全量结果 ZIP、字段字典、运行依赖版本与本索引 | `Team15_2024_Analysis_Results.zip`、`data_dictionary.csv`、`environment.txt` |

## 文件说明

- `01_data/zone_hour_panel.csv` 为全年 606,096 行完整区域—小时面板；`pickup_count` 对覆盖可用的小时保存目标计数，不能把其他空值当作零。
- `03_models/test_predictions.csv.gz` 为同一共同测试样本上基线、线性回归、随机森林和梯度提升等模型的逐区域逐小时预测文件，共 100,671 行。
- `05_evaluation/zone_error_analysis.csv` 按模型和 LocationID 列出 MAE、RMSE、WAPE、有效样本数和模型内误差排序，共 69 区域 × 7 配置。
- 高峰时段审计显示初始预设与训练期前七小时仅重合4小时，依任务书规则改用 `[15, 16, 17, 18, 19, 20, 21]`；测试预测本身不变，相关分组结果已根据新时段重算。
- 完整 ZIP 不包含原始 Parquet 行程；使用 `docs/项目启动说明_zh.md` 的步骤可以从官方来源重建数据和分析。

## 数据与结论边界

正式运行核验状态为 `PASS`，共同测试样本为 100,671 条区域—小时记录，研究区为 69 个 Manhattan 区域。`coverage_verified=false` 表示程序只核对了覆盖代理和文件/数量一致性，不宣称证明 NYC TLC 上游数据绝无漏报。预测指标描述的是已记录黄色出租车上车量的一步滚动预测误差。

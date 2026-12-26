# 结果分析

只消费已记录的运行产物，不在此重新定义正式计分规则。新分析保留原始运行 ID、输入摘要和程序版本。

- `statistics/`：[既有公开数值核查](statistics/check_observation_math.py)，只针对指定的历史快照。
- `tables/`：[公开表格归档](tables/archive_benchmark_tables.py)，不执行模型。
- `notebooks/`、`figures/`：探索与绘图代码的预留位置。正式图表应从指定记录重新生成，不能把未经审查的中间输出当成结论。

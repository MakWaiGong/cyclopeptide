# 分析与图表

分析程序引用已封存的提交或独立评价结果，不修改正式计分口径。`statistics/`、`visualization/`、`reports/`、`notebooks/` 分别放统计、绘图、报告生成和探索代码。中间产物放当次 `runs/<run_id>/artifacts/`，经核查的结论归 [docs/results/](../docs/results/)。

已有[公开表格归档](tables/archive_benchmark_tables.py)和[统计回放](statistics/check_observation_math.py)只核查指定的历史材料，不执行模型。

`bridges/` 中的跨模块内存诊断同时依赖 RingWeave 的数据类型和评测协议，需显式提供两个包的导入路径。它不是通用评测、正式基准或模型成绩；公共评测包不导入此桥接层。

> **历史说明，不作为操作入口。** 以下为迁移前的 `runs/README.md`，文内命令与状态仅描述原版本。请使用[现行首页](../../README.md)和[路径映射](moved-paths.tsv)。

# 运行产物

每次实验使用唯一 `run_id`，建议 `YYYYMMDD-HHMMSS_<experiment>_seed<seed>`。实际运行时创建 `config.yaml`、`metadata.json`、`logs/`、`candidates/`、`lineage/` 和 `metrics/`。

记录代码/源码/权重/数据/化学规则库版本、随机种子、父子关系、失败、耗时与计算预算。相同 run_id 关联 `checkpoints/trained/` 中的权重，不重复复制。运行产物不进 Git，重要原始结果须单独备份。当前没有已运行实验。

# 从哪里运行

以下相对路径以工程根为准。不要从旧 `run/`、缓存或审查快照里导入源文件。

| 工作 | 实际入口 |
| --- | --- |
| 查询方法、数据、任务、权重与运行 | [目录 API](../../api/README.md)，从工程根 `from cyclopeptide import lab` |
| 核对科研任务与实验角色 | [任务表](../../benchmarks/registry.yaml) · [方法表](../../methods/registry.yaml) · [实验表](../../experiments/registry.csv) |
| RingWeave 联合路径；默认仅预检 | [train_joint.py](../../methods/ringweave/scripts/train_joint.py) · [Linux 启动器](../../methods/ringweave/scripts/train_joint.sh) |
| 固定图对照与数据加载 | [train_chiral.py](../../methods/ringweave/scripts/train_chiral.py) · [读取约定](../../methods/ringweave/docs/real-data-loading.md) |
| 方法专属数据与诊断 | [prepare_joint_data.py](../../methods/ringweave/scripts/prepare_joint_data.py) · [train_joint_denovo.py](../../methods/ringweave/scripts/train_joint_denovo.py) · [evaluate_joint.py](../../methods/ringweave/scripts/evaluate_joint.py) |
| 统一台账、公开表复核、划分诊断 | [evaluate.py](../../evaluation/scripts/evaluate.py) |
| 公开结果回放与归档核对 | [benchmark.py](../../evaluation/scripts/benchmark.py) · [评价说明](../../evaluation/README.md) |
| 已发表数据核查、表格归档及统计回放 | [核查](../../evaluation/scripts/audit_published_scores.py) · [归档](../../analysis/tables/archive_benchmark_tables.py) · [统计](../../analysis/statistics/check_observation_math.py) |
| 数值演示（非项目训练） | [monitor_demo.py](../../evaluation/scripts/monitor_demo.py) |
| 工程接口检查 / 全量合成回归 | [check_workspace.py](../../tools/verification/check_workspace.py)，只看接口加 `--layout` |
| 外部源码获取工具，仅授权后使用 | [fetch_baseline_sources.py](../../tools/maintenance/fetch_baseline_sources.py) |
| 离线核对子模块指针，不下载源码 | [verify_baseline_sources.py](../../tools/verification/verify_baseline_sources.py) 加 `--pins-only` |

原根 `scripts/` 脚本保留文件名：模型程序归 `methods/ringweave/scripts/`，数值评测归 `evaluation/scripts/`，来源核验归 `tools/verification/`，获取工具归 `tools/maintenance/`。旧 `configs/evaluation/` 示例、`tests/fixtures/` 分别迁至 `evaluation/protocols/examples/` 和 `evaluation/tests/fixtures/`。

[源码入口和已安装命令的区别](source-entry.md) · [全量映射](moved-paths.tsv)

分类组织不意味着存在额外的独立生成、权重导出、数据下载或正式评测程序。旧资料里的 `scripts/` 指迁移前的工程根，不能直接照抄。

# 独立评价

从工程根运行 [evaluate.py](scripts/evaluate.py)。本包不导入 RingWeave 或第三方模型。`audit-splits` 调用共享的数据检查；已发布的补表、数值回放和合成示例都不代表本项目模型取得真实成绩。

```sh
python -B evaluation/scripts/evaluate.py --help
python -B evaluation/scripts/evaluate.py task-id --task evaluation/protocols/examples/comparison.example.json
python -B evaluation/scripts/evaluate.py ledger --plan evaluation/protocols/examples/example.plan.json --records evaluation/tests/fixtures/example.records.json
```

以上不需要下载、GPU 或权重。协议见[对照与回放](protocols/evaluation-comparison.md)、[历史离线口径](protocols/evaluation-v1.md)、[集合台账](protocols/ensemble-ledger.md)。`src/metrics` 负责数学计算，`validators` 负责输入与证据检查，`aggregation` 负责配对和汇总，`reporting` 负责存档、报告和数值演示。冻结的历史报告和发布表仍在原有位置。

[基准任务](../benchmarks/README.md)规定检验条件，本目录实现计分与复核。新评测使用独立的 `runs/<run_id>/`，阶段为 `evaluation`；需要全新路径的入口写未创建的 `outputs/` 子目录。旧 `runs/evaluation/` 仅供追溯。重放旧报告需匹配原代码，不能回写历史哈希使其表面通过。

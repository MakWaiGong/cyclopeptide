# 基准任务：先约定检验标准

| 模块 | 负责的决定 |
| --- | --- |
| `benchmarks/` | 在什么数据、输入范围和预算下，按什么规则比较？ |
| [experiments/](../experiments/README.md) | 哪些方法和变体参加？谁是参照？ |
| [evaluation/](../evaluation/README.md) | 如何核查提交并按冻结规则计算、汇总和复核？ |

[任务登记表](registry.yaml)当前只登记 `demo-events`，引用既有合成示例，不能作为正式成绩。任务标识用于检索，不替代冻结摘要或使用许可。

从工程根离线查看示例任务身份：

```sh
python -B evaluation/scripts/evaluate.py task-id --task evaluation/protocols/examples/comparison.example.json
```

新增任务先读[任务目录](tasks/README.md)和[提交格式约定](schemas/README.md)。变更输入、划分、预算、主要终点或失败分母须登记新版本；不能覆盖历史任务，也不能把测试真值随方法输入分发。

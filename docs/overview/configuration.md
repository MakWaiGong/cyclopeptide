# 参数归属

- 方法自己的模型、训练、生成和搜索参数放 `methods/ringweave/configs/`；现有入口仍按其命令行参数工作，目录存在不代表已支持读取 YAML。
- 外部方法的参数放 `methods/<directory>/configs/`，目录名查[方法表](../../methods/registry.yaml)，不改上游默认文件。通用数据规则放 `data_pipeline/configs/`。
- [基准任务](../../benchmarks/README.md)规定输入、预算和终点，`evaluation/protocols/` 维护计分约定，可用的合成示例在 [examples/](../../evaluation/protocols/examples/)。
- 横向对照的参数覆盖、靶链与界面等任务声明放 `experiments/<experiment>/configs/`。只引用 `data/` 资产，不复制原件。不可把真实配体接触或测试真值放进模型输入。
- 不提交凭据或机器专属绝对路径。结果目录应记录最终实际配置，而非仅保存指向可变默认参数的路径。

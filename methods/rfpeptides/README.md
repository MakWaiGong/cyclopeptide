# RFpeptides

## 选型角色

纳入主比较：共同天然残基、头尾单环与指定靶点/界面任务；完整流水线依赖另行准备。

## 源码与证据

- 上游：https://github.com/RosettaCommons/RFdiffusion
- 固定 commit：`86507b6538f51fce57b5a72477165f03999ed7ae`
- 源码位置：`third_party/rfdiffusion/`
- 源码许可：BSD-3-Clause；保留上游及文件内第三方通知。
- 论文：https://doi.org/10.1038/s41589-025-01929-w
- 详细评审：`docs/baselines/reviews/workflows.md`、`workflows.json`

## 已定位入口（未执行）

- `examples/design_macrocyclic_binder.sh`：靶点PDB、长度区间、hotspot、cyclic及cyc_chains条件的骨架生成示例
- `scripts/run_inference.py`：示例调用的Hydra推理入口；本轮未执行
- `examples/design_macrocyclic_monomer.sh`：无靶点monomer对照入口；不是指定界面binder任务

## 运行前条件与阻塞

- ProteinMPNN, predictor, Rosetta and matching checkpoints are separate dependencies; this is not a complete executable paper pipeline

本轮仅获取源码，未安装环境、未获取权重/数据、未运行模型；源码存在不代表复现或科学效果通过。上游源码保持不改，后续修复需独立授权并记录派生版本。

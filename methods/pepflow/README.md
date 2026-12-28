# PepFlow — target-conditioned multi-modal (Li et al., ICML 2024)

## 选型角色

仅线性/多模态源码参考；重复参数与划分冲突未解除，不进入首批可执行主基线。

## 源码与证据

- 上游：https://github.com/Ced3-han/PepFlowww
- 固定 commit：`16e0d267c2dbd96cdacbe5ac07c4dada0d61169b`
- 源码位置：`third_party/pepflow_multimodal/`
- 源码许可：MIT；保留上游及文件内第三方通知。
- 论文：https://arxiv.org/abs/2406.00735
- 详细评审：`docs/baselines/reviews/generators.md`、`generators.json`

## 已定位入口（未执行）

- `models_con/inference.py`：加载FlowModel并采样/重建，静态CLI缺陷见limitations，不能照跑
- `models_con/sample.py`：sample_for_data_bb helper；不是README等同可用CLI保证
- `models_con/flow_model.py`：FlowModel模型定义；由README.md:57与inference.py:30定位

## 运行前条件与阻塞

- models_con/inference.py:48,52-53 duplicate --num_samples declarations; future execution blocked until a separately authorized fix
- paper B.1 peptide-sequence clustering vs README.md:55 receptor-sequence clustering; resolve split provenance before evaluation

本轮仅获取源码，未安装环境、未获取权重/数据、未运行模型；源码存在不代表复现或科学效果通过。上游源码保持不改，后续修复需独立授权并记录派生版本。

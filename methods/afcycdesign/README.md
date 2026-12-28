# AfCycDesign（原版 ColabDesign 实现）

## 选型角色

补充/共享依赖：原论文binder依赖已知motif移植；不与无motif主任务混排。

## 源码与证据

- 上游：https://github.com/sokrypton/ColabDesign
- 固定 commit：`8fd167defd1b0f98e29f00584ff4f3987e6935dc`
- 源码位置：`third_party/colabdesign/`
- 源码许可：Beerware；保留上游及文件内第三方通知。
- 论文：https://doi.org/10.1038/s41467-025-59940-7
- 详细评审：`docs/baselines/reviews/workflows.md`、`workflows.json`

## 已定位入口（未执行）

- `af/examples/af_cyc_design.ipynb`：原版cyclic offset、fixbb和hallucination例程；offset代码含binder分支，不是完整motif grafting流水线一键入口
- `colabdesign/af/prep.py`：官方通用binder输入准备：target_chain、binder_len、hotspot等

## 运行前条件与阻塞

- Motif-grafting prior and external MPNN/Rosetta steps must be matched or evaluated separately
- Embedded weights and structure examples intentionally excluded

本轮仅获取源码，未安装环境、未获取权重/数据、未运行模型；源码存在不代表复现或科学效果通过。上游源码保持不改，后续修复需独立授权并记录派生版本。

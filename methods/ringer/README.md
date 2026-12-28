# RINGER

## 选型角色

固定图构象子任务：限已核实4–6mer共享化学空间，不进入靶点导向主排行榜。

## 源码与证据

- 上游：https://github.com/Genentech/ringer
- 固定 commit：`33c1223563c0c2177da2f11a229a22a6b3a53fea`
- 源码位置：`third_party/ringer/`
- 源码许可：MIT；保留上游及文件内第三方通知。
- 论文：https://arxiv.org/abs/2305.19800
- 详细评审：`docs/baselines/reviews/generators.md`、`generators.json`

## 已定位入口（未执行）

- `ringer/eval.py`：setup.py注册evaluate入口；采样internal coordinate ensemble
- `scripts/reconstruct_single.py`：宏环闭合坐标优化与侧链重建；由README定位
- `scripts/reject_samples.py`：重测环二面角并拒绝不匹配构象；由README定位

## 运行前条件与阻塞

- Fixed input graph and 4–6mer domain; checkpoints and data excluded

本轮仅获取源码，未安装环境、未获取权重/数据、未运行模型；源码存在不代表复现或科学效果通过。上游源码保持不改，后续修复需独立授权并记录派生版本。

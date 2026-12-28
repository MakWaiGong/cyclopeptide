# DC-Flow

## 选型角色

纳入主比较：固定长度/拓扑的流匹配；direct与predictor-assisted分开计预算，共折叠仅HT。

## 源码与证据

- 上游：https://github.com/mianqiu00/DCFlow
- 固定 commit：`db79a55d59bbf3b2133c794ba34287b901749a9d`
- 源码位置：`third_party/dcflow/`
- 源码许可：MIT；保留上游及文件内第三方通知。
- 论文：https://arxiv.org/abs/2610.15391
- 详细评审：`docs/baselines/reviews/generators.md`、`generators.json`

## 已定位入口（未执行）

- `inference.py`：四种模式CLI；direct只需generator+ProteinMPNN，其他模式调用外部cofolding worker
- `evaluate.py`：独立最终评价；入口由README.md:163-170指向，非模型实测证据

## 运行前条件与阻塞

- External ProteinMPNN/AlphaFold assets not acquired; direct and cofolding scopes are distinct
- Do not use peptide_reference-derived information unless equally available to all compared methods

本轮仅获取源码，未安装环境、未获取权重/数据、未运行模型；源码存在不代表复现或科学效果通过。上游源码保持不改，后续修复需独立授权并记录派生版本。

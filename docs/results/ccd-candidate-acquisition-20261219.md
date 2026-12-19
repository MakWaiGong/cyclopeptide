# CCD 候选数据获取记录（2026-12-19）

## 范围与来源

经用户授权，从 RCSB 按组件下载了 44 个候选 CCD CIF 文件：20 个标准氨基酸、19 个 D 型候选、L-Orn 和 L-α-Abu，以及 Sar、NMe-L-Val 和 NMe-L-Leu 三个可选候选。候选清单见 `data/manifests/ccd-candidate-vocabulary-20261219.tsv`。该清单不是已冻结的模型词表或类型编号映射，所有候选均为 `unreviewed`。

原始下载地址、UTC 获取时间、HTTP 状态、字节数和 SHA-256 分别记录于 `data/manifests/ccd-candidates-20261219.tsv`（28 项）和 `data/manifests/ccd-candidates-additional-d-20261219.tsv`（16 项）。原始字节位于本地 `data/raw/ccd-candidates-20261219/`；该原始数据目录不纳入 Git。每个文件的哈希标识独立获取的字节快照，不能据此声称这 44 个文件来自同一冻结版 CCD。

来源和使用条款：

- [wwPDB Chemical Component Dictionary](https://www.wwpdb.org/data/ccd)
- [wwPDB Usage Policies](https://www.wwpdb.org/about/usage-policies)：PDB archive 数据采用 CC0 1.0；仍需遵循适用的数据来源和引用要求。
- [RCSB PDB Policies](https://www.rcsb.org/pages/policies)

## 边界与未完成事项

- 下载和哈希核对只说明原始字节与清单对应，不证明结构、立体化学或合成可行性。
- CCD 组件并非已经完成肽连接反应的残基模板；离去原子、端基、连接规则、显式/隐式氢和质子化状态均须单独处理和审核。CCD 的理想坐标不应当冒充实验结构。
- ILE、THR、DIL、DTH 涉及多个立体中心，须逐中心核查；D-Gly 不存在，ABA 不是 Aib。
- 未建立正式模板准入、序列类型与检查点绑定、生成规则或可合成性验证；不能以候选清单数量宣称模型已支持这些单体。
- 本阶段未运行测试、训练、化学验证或正式评测。

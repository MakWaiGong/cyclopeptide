# Ile／Thr CCD 立体标记静态对照（2026-12-19）

## 确认的目标

用户指定天然 L-Ile 为 (2S,3S)、D-Ile 为 (2R,3R)，天然 L-Thr 为 (2S,3R)、D-Thr 为 (2R,3S)。D-allo 异构体不得混入普通 D 型，未来可作为独立扩展。

## 本地 CCD 原文对照

| 候选 | `atom_id` CA 的 `pdbx_stereo_config` | `atom_id` CB 的 `pdbx_stereo_config` | CCD 收录的 OpenEye 系统名 |
|---|---|---|---|
| ILE | S，原文件第 51 行 | S，第 54 行 | (2S,3S)-2-amino-3-methyl-pentanoic acid，第 124 行 |
| DIL | R，第 51 行 | R，第 54 行 | (2R,3R)-2-amino-3-methyl-pentanoic acid，第 124 行 |
| THR | S，第 51 行 | R，第 54 行 | (2S,3R)-2-amino-3-hydroxy-butanoic acid，第 114 行 |
| DTH | R，第 51 行 | S，第 52 行 | (2R,3S)-2-amino-3-hydroxy-butanoic acid，第 114 行 |

原始文件分别位于 `data/raw/ccd-candidates-20261219/{ILE,DIL,THR,DTH}.cif`，完整获取元数据及快照 SHA-256 见 `data/manifests/ccd-candidates-20261219.tsv`。原子／键表中 CA 连接 N、C、CB、HA；CB 分别连接 Ile 的 CG1、CG2、HB 或 Thr 的 OG1、CG2、HB。按这些连接和系统名作人工对照，CA、CB 对应目标的第 2、3 位。注意 DTH 的 CA 和 CB 行位置与其余组件不同，不能按行顺序匹配；原始 `atom_id`、替代名称和 component atom ID 也不能混用。

这些 CCD 标记和收录系统名与用户指定的各中心构型一致。四份文件的 `mon_nstd_parent_comp_id` 均为 `?`，因此配对来自对名称和连接关系的人工对照，并非该字段声明。

## 证据边界

本次仅静态阅读同一来源快照及其内嵌描述，**不是**从原子图重新计算 CIP、坐标手性验证或独立来源确认。普通非立体 SMILES、分子式、组件名称单独都不足以区分上述立体异构体。CCD 组件仍未经过肽连接反应处理和正式模板准入，不能因此用于正式生成；没有运行测试、训练或正式评测。

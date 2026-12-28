# 决策记录

## 2026-12-28：单根科研平台

- 代码与 `data/`、`weights/`、`runs/` 归同一个根目录，实体资产另行备份。正式权重与训练断点分离，历史运行不重排。
- 本组维护的外部适配统一迁入 `methods/`，方法 ID 和上游子模块不变。基线是实验角色，任务、实验、计分分别由 `benchmarks/`、`experiments/`、`evaluation/` 维护。
- [目录 API](../../api/README.md)提供查询和计划登记，不代表执行授权。旧记录保留当时的路径，现行位置见[迁移映射](../overview/project_layout.md#迁移兼容)。

## 2026-12-26：RingWeave 与工程边界

- 自研方法命名为 **RingWeave**（目录与导入名 `ringweave`）。当前只有这一个方法，联合与串联路径不按代拆成两个项目。每个未来方法有独立的包、脚本、配置、文档和测试。
- 数据工程用 `data_pipeline/`，数据资产仍在 `data/`；适配与上游保留 `baselines/` 和 `third_party/`。独立计分、实验设计、执行和分析分别归 `evaluation/`、`experiments/`、`runs/`、`analysis/`。没有数据盘迁移。
- [目录地图](../overview/project_layout.md)和[入口一览](../overview/entrypoints.md)适用于新布局。旧记录中的路径和提交对应当时版本。迁移以 GitHub `2bde8d4` 为父版本，保留独立评测的诊断与正式准入边界、方法专属入口、子模块固定版本和历史证据，不代表 LYT1 已部署。

## 2026-12-13：项目筹备范围

- 已确认：采用自研代码、外部源码、基线适配、数据、权重、运行产物分离的目录。
- 已确认：仓库关联 `https://github.com/MakWaiGong/cyclopeptide.git`，本轮提交并推送有说明性的 commit。
- 已确认：先推送目录骨架，再做文献和源码核查，获取选定基线的固定版本源码。
- 已确认：本轮不跑通基线，不安装环境，不下载权重或数据，不运行模型。
- 已确认：开发期暂不接入 Hugging Face；重要检查点本地管理并单独备份。
- 算法稿来源：`ring-peptide-algorithm.md`，原文保存在当时的 `docs/algorithm.md`。算法仍为研究提案。
- 尚未确定：最终数据集、靶点列表、共同化学空间、预算、主要终点和最终比较模型。基线研究报告中的建议不自动等于已复现或效果通过。

## 执行约束

源码获取与实际运行分开验收。文献、上游 README、可用源码、权重许可和真实运行是不同证据层级。获取失败或条件不满足时显式登记，不使用模拟实现冒充原方法。

## 2026-12-13：基线研究验收与源码选择

依据两组完整评审及主代理独立核对，主比较候选为RFpeptides、CP-Composer、DC-Flow；AfCycDesign、RINGER及执行阻塞的PepFlow作为区分输入/终点的补充或源码参考。CpSDE、CycleDesigner、HFGuidedDesign暂缓。源码获取与可运行基线分开，具体理由和解除条件见docs/baselines/selection.md与manifests/baselines.json。

目录骨架已本地提交fe7811a；服务器/本机HTTPS写入凭据缺失，SSH未修改信任记录，推送未完成。凭据阻塞不阻止已授权的公开文献与源码准备，但不据此宣称远端交付。

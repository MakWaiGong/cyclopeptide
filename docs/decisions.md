# 决策记录

## 2026-12-13：项目筹备范围

- 已确认：采用自研代码、外部源码、基线适配、数据、权重、运行产物分离的目录。
- 已确认：仓库关联 `https://github.com/MakWaiGong/cyclopeptide.git`，本轮提交并推送有说明性的 commit。
- 已确认：先推送目录骨架，再做文献和源码核查，获取选定基线的固定版本源码。
- 已确认：本轮不跑通基线，不安装环境，不下载权重或数据，不运行模型。
- 已确认：开发期暂不接入 Hugging Face；重要检查点本地管理并单独备份。
- 算法稿来源：`C:\Users\51038\Desktop\ring-peptide-algorithm.md`，原文保存在 `docs/algorithm.md`。算法仍为研究提案。
- 尚未确定：最终数据集、靶点列表、共同化学空间、预算、主要终点和最终比较模型。基线研究报告中的建议不自动等于已复现或效果通过。

## 执行约束

源码获取与实际运行分开验收。文献、上游 README、可用源码、权重许可和真实运行是不同证据层级。获取失败或条件不满足时显式登记，不使用模拟实现冒充原方法。

## 2026-12-13：基线研究验收与源码选择

依据两组完整评审及主代理独立核对，主比较候选为RFpeptides、CP-Composer、DC-Flow；AfCycDesign、RINGER及执行阻塞的PepFlow作为区分输入/终点的补充或源码参考。CpSDE、CycleDesigner、HFGuidedDesign暂缓。源码获取与可运行基线分开，具体理由和解除条件见docs/baselines/selection.md与manifests/baselines.json。

目录骨架已本地提交fe7811a；服务器/本机HTTPS写入凭据缺失，SSH未修改信任记录，推送未完成。凭据阻塞不阻止已授权的公开文献与源码准备，但不据此宣称远端交付。

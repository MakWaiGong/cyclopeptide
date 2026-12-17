# 环肽基线：哪些指标真的可比？

2026-12-18 · 定向文献核查与 benchmark 清单。按任务与证据类型列示代表性方法，不宣称存在一个跨协议的 SOTA。这里的 ↑/↓ 是作者在特定任务内使用的方向，不等于生物学价值排序。

## 共同报告的最小集合

先报独立实体数和所有尝试的去向，再报每个实体的成功率与覆盖。**同一条记录的联合成功率、每个实体至少成功一次、完成者中的平均质量是三个问题**。对同一参考的结构误差报有值数、全方法共同有值数、均值、中位数和配对差。按实际可见信息、是否使用真值选择、额外处理和训练暴露分组。没有逐例台账时，不从分项均值或最终案例反推这些量。

## 设计任务与已报告指标

| 工作及原文定位 | 主要评测项 | 分母、参照和限制 |
|---|---|---|
| [RFpeptides，Nature Chemical Biology 2025](https://doi.org/10.1038/s41589-025-01929-w)，Discussion | 计算置信度如 iPAE；送测样本的实验结合、实测 Kd；有晶体结构时报告设计与实测的 Cα RMSD | 预测、实际送测、取得复合物实验结构分别统计。未送测者不是负例；模型排名与实验亲和力不完全一致 |
| [CP-Composer](https://arxiv.org/html/2507.04225)，表 1、§4.1 | 约束满足 Succ. ↑，AA-KL、B-KL、S-KL ↓，分别衡量组成、主链与侧链角分布偏离 | 按拓扑分开；每个合格靶点五个中至少一个满足。不是逐候选有效率，KL 也不是单个构象误差 |
| [CpSDE](https://arxiv.org/html/2505.21452)，§4.2 表 1 | Stability、Affinity 计算能量的均值/中位数；Diversity 为成对 `1−TM-score` 均值 | 参考配体是线性肽，作者未用 AAR、RMSD 充当新环肽的真值。该多样性与簇数占比不同 |
| [APCyc，KDD 2026](https://doi.org/10.1145/3770855.3818908)，[§4.1–4.2、表 1–2](https://arxiv.org/html/2606.12991) | Cyc. 与 Energy 两个比例；Stability、Vina、Rosetta dG；Dco、Cramér’s V；另有溶解性、通透性、稳定性、免疫原性等预测代理 | LNR 筛后 56 受体 × 10。Dco 为序列/结构簇占比的几何均值，V 衡量分群关联。作者定义两项都过才 valid，质量先在有效者中按受体汇总再等权。表注不能唯一还原两个通过率的实际分母以及零有效受体的处理 |
| [PocketXMol，Cell 2026](https://doi.org/10.1016/j.cell.2026.01.003)，Fig. 4K、Table S3、Cyclic peptide design | 按口袋的 top-1、top-10 Rosetta 能量、序列恢复、主链 RMSD、二级结构组成 | 26 个复合物聚为 9 组，每组一个代表；与 AfDesign(cyclic) 比较。不是 26 个独立测试口袋，不能与 LNR 拼表 |
| [DC-Flow，预印本](https://arxiv.org/html/2610.15391)，表 1/9、附录 E.2–4 | Cyc. ↑、Stability、Rosetta `dG_cross`、Dseq、Dstruct | LNR 共 93（37 OOD、56 ID），每配置 2,976 条。闭环率含失败；能量和簇数占比限有效子集，先按受体再平均。不同成环设定不合并挑优，文中重训的 APCyc 不等于原论文配置 |
| [DC-Flow，共折叠](https://arxiv.org/html/2610.15391)，表 2/10、图 3、附录 E.5 | ipTM、肽 pLDDT、界面/热点 iPAE、复合置信度与 Strict hits；另报 `dG_separated`、ΔSASA、单位面积能量、界面氢键、未满足极性基团、形状互补与 Packstat | 12 靶点，置信度按最终 384 条，Best 每靶同一条共 12 条；物理分数 Mean 仅 48 条。不是直接产物的评测分母，也不是全部探索开销或实验结合率 |
| [GeoCycler，预印本](https://arxiv.org/html/2605.23407)，表 1–2、9–10、附录 A.4/F | 几何 pass@1、pass@5，AA-KL、B-KL；后验诊断 Retained、Clash-free、Success | pass@1 使用首个样本；93 是来源总数，各拓扑资格集合不同。表 10 的联合事件要求五条中同一条同时通过两项，不等于表 1。不同随机种子不算新靶点 |
| [CPSea，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/file/3eec719ab86712d32b065c5977f94ad0-Paper-Datasets_and_Benchmarks_Track.pdf)，§§4.3–4.5 表 2 | Cyclization、Chirality、Energy、三者同一候选全过的 Final；另报相互作用组成、Ramachandran、scRMSD、GRAVY、logP、多样性和新颖性 | CPCore 是预测来源的训练语料，不是实测真值。LNR 筛后 56 个靶点，每方法名义 5,600 条。其余质量分数条件于 Final，部分按每靶最好值汇总 |
| [FAR-DPO，所读为 arXiv 接收稿](https://arxiv.org/html/2608.19808)，表 I–II、§IV-A | Final、Interface JS、Clash/residue、JQ/MAD 数与率、Q4 Final、Pass@K、Raw@10 | 56 靶点 × 100。JQ/MAD 的参考随骨干而变，每靶数量与可评价 Final 内比例都要报。Pass@K 为不放回抽样概率，不等于前 K；Raw@10 只平均有有效结果的试次 |
| [RF–PepTune，预印本](https://doi.org/10.64898/2026.09.24.754053)，表 1 | 亲本级联合成功、配对风险差、区间与靶点等权敏感性 | 3 靶点的 334 个亲本，最大一组占 291/334；没有终点仍算失败。只有汇总计数不能重建配对显著性 |

## 固定身份与已知参照

| 研究 | 适用指标 | 本版能做什么 |
|---|---|---|
| [RINGER](https://arxiv.org/html/2305.19800)，附录 S.10 | RMSD、环原子 rRMSD、环扭转 rTFD 的双向 COV ↑ 和 MAT ↓ | 输入已计算的非负距离矩阵，分别汇总两方向。覆盖阈值、距离定义和结构对称性处理绝不能跨版本偷换 |
| [MODPEP2.0](https://doi.org/10.1186/s13321-022-00605-8)，附表 S3/S4 | Cα RMSD、按每例原阈值计算的成功率，随可选构象数变化 | 已接入作者数值表。最佳构象是对已知参考的事后最小值，不是盲选首位 |
| [CABS-flex](https://doi.org/10.1093/bib/bbae003)，表 1、附表 S11–13 | 全结构主链 RMSD 与刚性核心、PRIME 与 BEST | 接入全结构列，标记训练重叠、替代参考与缺失回填。PRIME 不保证等同于独立盲选 |
| [HighFold](https://doi.org/10.1093/bib/bbae215)，图 3、附表 2/4；[HighFold3](https://doi.org/10.1093/bib/bbaf488)，图 3、S4–6 | 单体 Cα RMSD、预测置信度与结构误差 | 接入误差列，区分置信度首位和事后最小值，核查两份 63 例队列是否一样；S4 参照疑点见[结果](../results/offline-v1.md) |

## 入库与执行状态

- 现有六库的历史来源和固定提交在[源码清单](../../manifests/baselines.json)。仓库主线固定的是 Git 指针，不等于全套可运行环境。此轮只获取 CP-Composer 的 RMSD 参考文件、RINGER 的数值评测参考文件及其许可证。分别核对源文件 Git blob 与下载 SHA-256，未运行生成模型。
- [资产锁](../../data/manifests/offline-v1.json)是四份补表及两组评测源文件的下载边界。[汇总证据](../../data/manifests/reported-v1.json)是另外五项研究的已刊数字摘录；没有从文献百分数伪造逐例预测或原始失败日志。
- 所有其他论文指标均作为口径索引。Vina/Rosetta、结构预测、KL、真实亲和力与文章自己的复合评分不是本版重新计算的量。不同任务的指标不转成一个总排行榜。[独立评测讨论](https://doi.org/10.1039/d6md00676k)也指出预测置信度与实验活性没有一致的定量关系。

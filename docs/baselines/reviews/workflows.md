# 靶点导向环肽设计工作流基线评审

- 状态：**ready（评审交付就绪，不是最终选型/获取批准/运行就绪）**。日期：2026-12-13；brief run：1/3。
- 本轮只写本文件与同目录 `workflows.json`；不克隆、不安装、不取权重/数据、不运行模型、不改Git配置/.gitmodules、不暂存/提交/推送。
- 本报告与JSON均是给协调方的建议；候选层面的 `source_readiness` 可为暂缓。四篇引文经 paper_get/paper_cite 与 reference_verify 核验：4 verified / 0 to check / 0 not found。

## 1. 项目任务和审计口径

项目输入是靶蛋白 P 与目标界面 Omega，算法提出长度、完整残基、成环位置、连接化学与环数；全原子图和坐标必须区分（`docs/algorithm.md:3,15-30`）。图固定后的全肽流与接续训练是另一层对照（`:122-175`）；公平消融要求同图/配对噪声/完整预算（`:206-208`）。目前算法尚未实现（`:5`）。
已完整读取 `docs/algorithm.md:1-210`、`docs/baselines/README.md:1-30`、`docs/experiment_protocol.md:1-25`。遵循前者基线约定：文献/代码主张/源码存在/真实效果分开；共同化学与扩展化学分开；只记录源码获取建议，不自动执行。技术位置均来自本轮实际读取，不从搜索摘要补写。

## 2. 建议总表（不是跨协议性能排名）

| 方法 | 任务适配 | 本轮源码建议 | 主要阻塞/边界 |
| --- | --- | --- | --- |
| RFpeptides | 靶结构/热点条件骨架生成→MPNN→预测筛选；天然残基头尾闭环共同子空间的主基线候选 | 建议纳入源码准备；RFdiffusion内功能，不另建仓库 | 用户给长度区间/闭环链；不是任意化学图联合生成；完整流水线依赖外部模块 |
| AfCycDesign 原版 | 原论文确有MDM2/Keap1 binder；motif grafting+MPNN/Rosetta+复预测；兼有fixbb/monomer hallucination | 建议一次准备ColabDesign源码，作补充或RFpeptides共享评估/设计依赖 | 额外motif先验；论文v1.1.2与notebook安装v1.1.1差异；内嵌普通Git权重必须排除 |
| CycleDesigner | 目标PDB+热点+给定长度→CycRFdiffusion+MPNN+HighFold；潜在补充 | 暂缓获取 | LICENSE缺失、精确官方归属链unknown；正文实际读预印本；覆盖上游源码/硬编码路径 |
| HFGuidedDesign | 靶序列条件离散序列扩散+HighFold实时指导；不同路线补充 | 暂缓获取；保留候选 | 正文明示不接收指定hotspot/口袋；README声称MIT但无LICENSE；requirements缺失 |

四者均不能作为已经验证覆盖本项目“自主长度+残基/连接子+连接化学/环数+全原子图坐标”全任务的等价实现。RFpeptides的“topology”多为骨架折叠形状，不能偷换成任意共价连接图；多条独立闭环链不等于一条肽的任意多环交联。

## 3. 固定版本、归属与许可

| 方法 / 上游仓库 | 默认分支 | 本轮完整HEAD SHA | 代码许可与权重许可 |
| --- | --- | --- | --- |
| RFpeptides / `RosettaCommons/RFdiffusion` | main | `86507b6538f51fce57b5a72477165f03999ed7ae` | LICENSE为BSD三条件；明确覆盖README所列RF权重，其他组件另核 |
| AfCycDesign（原版 ColabDesign 实现） / `sokrypton/ColabDesign` | main | `8fd167defd1b0f98e29f00584ff4f3987e6935dc` | Beer-Ware Rev42；AF参数CC BY4.0，内嵌MPNN/额外参数许可unknown |
| CycleDesigner / `hongliangduan/CycleDesigner` | main | `0fa160e6def0ad4c971bdcba0ac15265b1e285ff` | 完整树无LICENSE；代码/权重许可null；预印本CC-BY-NC不等于代码许可 |
| HFGuidedDesign / `hongliangduan/HFGuidedDesign` | main | `dc0a309f7a8463508dfd758aad49ba2f612b3500` | README声称MIT；LICENSE文件缺失，最终源码许可未验收；权重Zenodo许可unknown |

这些SHA来自本轮GitHub API的main提交查询，四库recursive tree均 `truncated=false`（依次224、190、246、27条）。HEAD是审计时点，不自动等于论文发布归档；未跨版本静默拼接。所有树均无gitlink/.gitmodules/.gitattributes；这仅是树级检查，**未逐blob扫描LFS指针**，故LFS总体unknown，后续仍禁smudge及递归子模块。

### 3.1 RFpeptides

- 论文正式版 [P1](https://europepmc.org/article/PMC/PMC12643943)，已读 “Extending RF2 and RFdiffusion for macrocycles”、计算方法、Discussion及Code availability。方法明确骨架→ProteinMPNN→AfCycDesign/RF2复预测，Rosetta下选（计算方法唯一段）；NCAA/crosslinkers/新成环化学在Discussion末段是未来工作。SI2.2脚本包未逐脚本审计。
- 官方归属由论文Code availability直接链接RFdiffusion，并给Zenodo `10.5281/zenodo.15264344`，不是仅README自称。https://github.com/RosettaCommons/RFdiffusion/blob/86507b6538f51fce57b5a72477165f03999ed7ae/README.md#L475-L514 对应 `README.md:475-514` 有RFpeptides专节。
- 输入/输出证据：https://github.com/RosettaCommons/RFdiffusion/blob/86507b6538f51fce57b5a72477165f03999ed7ae/examples/design_macrocyclic_binder.sh#L7-L16，`examples/design_macrocyclic_binder.sh:7-16` 给PDB、12-18长度区间、cyclic/cyc_chains与hotspot；低层输出为骨架，序列及全原子复预测需下游。
- 许可：https://github.com/RosettaCommons/RFdiffusion/blob/86507b6538f51fce57b5a72477165f03999ed7ae/LICENSE#L1-L31，`LICENSE:3-6` 明确源码与README模型权重；API仅识别NOASSERTION，审计以条款正文为准。
- 不为RFpeptides另造/另猜一个仓库。只准备RFdiffusion固定提交；不要把RFdiffusion All-Atom未来能力归给RFpeptides。

### 3.2 AfCycDesign：纠正“原版不含target binder”的错误归类

- 论文正式版 [P2](https://europepmc.org/article/PMC/PMC12095755) Results 的 “Design and validation of cyclic peptide binders using hallucinated scaffolds”、Fig.5a/6a以及 Methods “MDM2 peptide binder design”明确含binder。MDM2从p53/4HFZ的FSDLW五残基坐标移植至7–16残基骨架，固定F/W后ProteinMPNN/Rosetta重设计，AfCycDesign复预测；Keap1从Nrf2热环移植后同样重设计/复预测。**有binder，不等于原版已验证无motif先验的端到端binder hallucination。**
- 官方来源：论文Code availability指定ColabDesign及Zenodo `10.5281/zenodo.13309081`；官方 `af/examples/af_cyc_design.ipynb:18-24` 给同题作者。https://github.com/sokrypton/ColabDesign/blob/8fd167defd1b0f98e29f00584ff4f3987e6935dc/af/examples/af_cyc_design.ipynb#L79-L107 的79-107行有binder循环偏移分支；https://github.com/sokrypton/ColabDesign/blob/8fd167defd1b0f98e29f00584ff4f3987e6935dc/colabdesign/af/prep.py#L176-L230 的176-230行有target_chain、binder_len、hotspot。不能把这些低层分支夸成完整binder一键复现实验。
- notebook固定骨架示例 `:140-165`，monomer hallucination `:236-256`；输出序列/预测结构，头尾循环偏移不是任意交联图。Discussion明确当前不支持NCAA；RMG_14c的D/NCAA是后续替换优化，不能标为网络原生生成。
- 版本差异：论文Methods写ColabDesign v1.1.2；当前main notebook `:39-49` 实际安装v1.1.1并下载AF2参数。固定本轮main SHA只是源码快照；论文版本resolved SHA未核，JSON为null。不得运行安装cell。
- 原版与扩展：`ohuelab/ColabDesign-cyclic-binder` README `:29-31` 指向Kosugi/Ohue 2023 IJMS 10.3390/ijms241713257（https://github.com/ohuelab/ColabDesign-cyclic-binder/blob/cyc_binder/README.md）；是独立cyclic-binder扩展身份对照，不替换Rettie等原版。本轮不克隆该扩展、不新增候选。
- 源码 `LICENSE.txt:1-8`、`af/LICENSE.txt:1-8` 为Beer-Ware Rev42。AF官方README本轮main `:244-246,787-791` 声明参数CC BY4.0，与代码Apache-2.0区分；该外部依赖许可页面未固定SHA，仅作许可线索，后续依赖锁定时需重核。内嵌MPNN.pkl及template_dgram_head.npy权重许可未单独确定，不能套根许可证。

### 3.3 CycleDesigner：任务相关，但不得把预印本/同名仓库当终版归属验收

- 正式DOI [P3](https://doi.org/10.1021/acs.jcim.5c00227) 元数据已核为2025 JCIM 65(12),6155–6165。**正文实读版本**为 [2024-12-02 bioRxiv](https://www.biorxiv.org/content/biorxiv/early/2024/12/02/2024.11.27.625581.full.pdf)，pp.3-8方法/Fig.1/2、pp.17-18结论/Code Availability；ACS终版访问403。本轮不宣称已读终版方法。
- 预印本Fig.1明确输入目标PDB、hotspot和指定长度；pp.4-7写单链靶点、去除非蛋白实体、循环位置编码骨架生成、ProteinMPNN序列、HighFold复预测与Rosetta过滤。该单链限定是所读实验设定，不推广为所有RFdiffusion的普遍限制。头尾循环骨架不等于可设计任意侧链桥；NCAA/任意多环证据unknown。
- https://github.com/hongliangduan/CycleDesigner/blob/0fa160e6def0ad4c971bdcba0ac15265b1e285ff/README.md#L5-L18：`README.md:7` 要求先装RFdiffusion再复制覆盖源码；`:13-15` 区分已有binder与无binder用法，且例中 `inference.deterministic=Ture` 拼写如实保留。只读，不替上游修复。
- https://github.com/hongliangduan/CycleDesigner/blob/0fa160e6def0ad4c971bdcba0ac15265b1e285ff/cycpep_design/rfd_zch_inference.sh#L38-L46 `:38-46` 提取链长，`:129-186` 提取已有复合物接触热点；`:73,195-197` 含 `/home/yons`；`:194-200` 调用外部RFdiffusion入口。notebook `cycpep_design/rfd_mpnn_hf.ipynb` code cells 2/4/6/8/10含硬编码项目路径及后处理。已有binder会额外泄露长度/界面先验，需明确输入可见范围。
- **官方归属unknown**：预印本p.18只承诺发表后在GitHub发布，没有精确URL；终版/作者页面直接链接本候选库尚未读到。仓库方法自述吻合不能替代独立归属证据。完整树没有LICENSE，源码复用权限unknown。因此建议暂缓，而非捏造官方实现已验收。
- 完整源代码与RFdiffusion集成、ProteinMPNN和HighFold依赖必须固定各自版本；不要覆盖RFpeptides已固定的源码。预印本结论要求后续实验验证，不能把计算能量或预测置信度称为实测结合。

### 3.4 HFGuidedDesign：target-conditioned不等于interface-conditioned

- 论文正式版 [P4](https://europepmc.org/article/PMC/PMC13334703)，已读Methods “Model architecture”与“External diffusion guidance generation module”、Conclusions以及Data availability。canonical氨基酸序列D3PM在反向采样中调用HighFold、候选突变和iPTM/pLDDTpeptide/iPAE构成结构反馈；坐标不是该离散模型直接生成。
- **指定界面限制为作者明示**：Conclusions 中 “Despite the achievements...” 段第2项指出不显式接收hotspot或预定义pocket，不能保证指定orthosteric/allosteric site；第1/3项指出预测器依赖与实时预测成本。更广残基/连接子和自定义共价连接为未来方向。
- 方法及MDM2/GABARAP结果考察头尾酰胺闭环与二硫闭环；https://github.com/hongliangduan/HFGuidedDesign/blob/dc0a309f7a8463508dfd758aad49ba2f612b3500/models/hfguideddesign.py#L14-L50 `models/hfguideddesign.py:20-30` 给seq_len=14、空target、peptide_type=cycle/disulfide；https://github.com/hongliangduan/HFGuidedDesign/blob/dc0a309f7a8463508dfd758aad49ba2f612b3500/utils/generate.py#L528-L552 `:528-552` 接受seq_len并限定linear/cycle/disulfide，`:413-421` 分派预测函数。因此长度和成环类型由用户给，二硫端点是否自动选择尚未审清（null），不外推任意多环。
- 官方归属由论文Data availability直接给精确GitHub链接。https://github.com/hongliangduan/HFGuidedDesign/blob/dc0a309f7a8463508dfd758aad49ba2f612b3500/README.md#L10-L55 `README.md:14-21` 推荐HighFold并提出可换预测器，但更换就不等于原论文方法；不以该段授权换成AF3/Boltz-2。
- 发布缺口：完整27条tree缺LICENSE、requirements.txt和checkpoints。README `:53-55` **声称MIT**，不是实际LICENSE；`:26-28` 引用缺失requirements；`:31-37` 指外置Zenodo权重；入口 `:14-24` 有外置checkpoint、空target与空model_runner路径。这里只判静态打包缺口，未声称已实际报错或可运行。

## 4. 源码专用获取与资产排除建议

本节仅供主代理统一partial-clone+sparse-checkout决策；本轮没有执行clone/checkout/权重读取。二进制大小来自Git tree元数据，不是下载资产后的检查。使用明确源码白名单比只按扩展名排除更安全：.csv/.sc/.pdb/.pt/.npy/.npz及zip/tar等都可能是数据/参数。

| 仓库 | 必须排除/单独审计的相对路径 | 已知大小与风险 |
| --- | --- | --- |
| RFdiffusion | `examples/input_pdbs/**`、`examples/ppi_scaffolds_subset.tar.gz`、`examples/target_folds/**`、`examples/tim_barrel_scaffold/**`、`helper_scripts/2KL8.pdb`、`tutorials/**/*.pdb`及`outputs-test/**` | 7zkr_GABARAP.pdb 211,935 B；5TPN 573,009 B；5an7 542,730 B；tar.gz 294,841 B；channel-toxin.pdb 577,652 B。不是源码 |
| RFdiffusion | `rfdiffusion/inference/*.npz`、`img/**`、`env/SE3Transformer/images/**` | npz支持资产用途尚待核，不猜为模型权重；se3-transformer.png 1,190,831 B。源码准备先不取二进制 |
| ColabDesign | `colabdesign/mpnn/weights/*.pkl`、`weights_soluble/*.pkl` | 各4个：前者每个6,650,698 B，后者每个6,650,310 B；**普通Git内嵌权重**，关闭LFS仍会下载，必须sparse排除 |
| ColabDesign | `colabdesign/af/weights/template_dgram_head.npy`、`esm_msa/test_msa.npy`、`mpnn/pdb/**` | 分别99,968 B、37,504 B；1O91.pdb 328,617 B、1P3J.pdb 188,244 B |
| CycleDesigner | `CPBH_PDB/**`、`CPBH_score.sc`、`MD/**`、`CycRFdiffusion/inference/*.npz` | CPBH_PDB含19个PDB；MD/MDdata.zip 14,022,818 B；MD/7k2f/leap/com.pdb及MD/Parm/7k2f_1_2/com.pdb各354,999 B；二进制支持常量另核 |
| HFGuidedDesign | `datasets/**`、`HFGuidedDesign.png` | ComplexDatasets.csv 3,479,327 B；complexdataset.csv 6,314,066 B；png 11,022,471 B，均普通Git blob |

外链仅记录：RFdiffusion README模型下载；ColabDesign notebook的AF参数tar；HFGuidedDesign `https://zenodo.org/records/18768564`；CycleDesigner MD轨迹 `https://zenodo.org/records/14955049`。外链许可/内容未完整验证，不下载。不执行notebook内pip/apt/aria2/wget/下载代码。

去重建议：RFpeptides与AfCycDesign共用一个ColabDesign源码快照；CycleDesigner的RFdiffusion修改需隔离，不能覆盖RFpeptides快照；HighFold若未来同时用于CycleDesigner/HFGuidedDesign可共用锁定依赖，但必须报告其双重生成/评价作用，不把这些辅助模块计作额外独立方法。

## 5. 公平比较限制与后续验收条件

1. 共同任务首先固定天然L氨基酸、头尾单环、相同长度范围、同靶结构/界面可见信息；给定长度/成环类型不记作自主提出化学。NCAA/连接子/多环覆盖单列。
2. AfCycDesign原论文motif先验、CycleDesigner原生binder派生热点/长度与HFGuidedDesign只给靶序列的设定必须分层；不能隐藏先验量后比较成功率。HFGuidedDesign不接受Omega，应另作无显式界面任务，或不参与严格Omega主任务。
3. 固定分子图构象、序列设计、骨架生成和全原子图联合生成是不同子任务；可共享评估器不代表方法能力相同。
4. 将全部骨架/序列采样、重复结构预测、guidance突变评估、Rosetta、人工/自动筛选成本计入预算；失败/无输出/非法图/超时预定义处理，不只报成功样本。HFGuidedDesign实时HighFold尤其不能只记最后一次预测。
5. 禁止跨协议性能排名；预测自洽性、iPAE/iPTM/pLDDT和Rosetta能量不是亲和力/合成/治疗效果。尽量用独立于生成指导的评价器，防止用同一置信度作优化又作唯一终点。
6. 主代理独立核查关键论文/源码后，才决定获取名单；对CycleDesigner补精确官方链接和实际许可，对HFGuidedDesign补LICENSE/requirements/权重许可；对AfCycDesign核v1.1.2归档与main差异，对RFpeptides补SI2.2与下游依赖版本。不在本brief中自行补工程或改实现。

## 6. 交付、自检与证据索引

- 机器清单：`docs/baselines/reviews/workflows.json`，数组4对象，至少含论文/固定仓库/许可/入口/资产/任务条件/角色建议/就绪度/限制/URL与定位；未知为null或unknown，非偷换为false。
- 四库完整tree URL、论文段落和固定SHA的GitHub文件行号均列在JSON的evidence数组，正文关键论断另就地引用。API查询受未认证限流；原始文本亦有超时；ACS403与浏览器连接不可用均作为读取限制，不作为缺失内容的证据。
- 本报告不声称论文全篇/全部SI覆盖；各paper.read_scope精确列已读/未读。未取得代码/权重、未运行或测性能。
- 文档自检：38/38 PASS（JSON解析、必要字段、4个方法/完整40位SHA、固定版本入口链接、资产、未运行标记、AfCycDesign原版binder纠正、HF指定界面限制、Cycle官方归属unknown、版本冲突等）。两文件回读和SHA256已核；另做全文尾随空白检查。Git diff --check返回0，但两文件是untracked，不能据该命令声称已检查新增文件内容。工作树另有其他执行者的scripts/tests新文件，本子任务未触碰。这些是文档自检，不替主代理独立验收。

### 文献（本轮DOI注册信息核验）

1. Rettie et al. (2025). Accurate de novo design of high-affinity protein-binding macrocycles using deep learning. Nature Chemical Biology 21(12),1948–1956. https://doi.org/10.1038/s41589-025-01929-w
2. Rettie et al. (2025). Cyclic peptide structure prediction and design using AlphaFold2. Nature Communications 16(1). https://doi.org/10.1038/s41467-025-59940-7
3. Zhang et al. (2025). CycleDesigner: Leveraging CycRFdiffusion and HighFold to Design Cyclic Peptide Binders for Specific Targets. Journal of Chemical Information and Modeling 65(12),6155–6165. https://doi.org/10.1021/acs.jcim.5c00227（方法证据另注明bioRxiv版本）
4. Hu et al. (2026). HFGuidedDesign: de novo design of cyclic peptide binders via structure-guided discrete diffusion. Chemical Science 17(32),15550–15565. https://doi.org/10.1039/d6sc02631a

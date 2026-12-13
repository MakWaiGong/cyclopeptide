# 生成式基线正文与源码核查：CpSDE / CP-Composer / DC-Flow / RINGER / PepFlow

> status: ready（评审与源码准备清单已自检；不是模型可运行或已复现）。run 1/3。
> 核查时间：2026-12-13T14:28:05.047Z；只写本目录 generators.md / generators.json。未安装、克隆、下载权重/数据、运行模型或修改Git。

## 1. 决策摘要与项目任务边界

项目输入为靶蛋白P/界面Ω，算法自主提出肽长、残基种类、成环位点、连接化学与环数；图提案器决定原子/键，坐标流在固定图上工作。依据 `docs/algorithm.md:3,15-30,122-175,206-210`；比较必须按 `docs/experiment_protocol.md:7-9,14-24` 区分共同任务、化学覆盖与固定图构象子任务。以下是建议，不是性能排名或用户已选定名单。

| 方法 | 纳入建议 | 给定条件/不能声称的能力 |
|---|---|---|
| CpSDE | 暂缓获取；保留科学候选 | 给定L与成环部分原子-键图C；不自动选择成环类型；官方实现未确认 |
| CP-Composer | 纳入源码准备，几何约束路线主候选 | 给定N与类型/距离约束；先生成线性几何，再指定索引成环；不自主生成任意NCAA/连接子 |
| DC-Flow | 纳入源码准备，条件流路线主候选 | 给定L/Γ/center；direct为HT或terminal SS；cofolding仅HT，SS不可外推 |
| RINGER | 仅固定图构象辅助；排除联合设计主榜 | 给定完整分子图/序列/长度/拓扑；验证为homodetic 4–6mer，非靶点条件序列设计 |
| PepFlow（Li等多模态） | 仅线性/模态辅助源码；执行blocked | 20AA、给定n和pocket；无原生闭环证据；CLI参数与split口径问题须先解除 |

## 2. 阅读范围与文献身份

按 academic-literature-review / academic-paper-reading / academic-ref-verifier 做限定候选核查，不宣称系统综述或全篇逐图复现。五条标题/首作者/年份经本轮 reference_verify 核实（5 verified, 0 check, 0 not found）；paper_cite 返回五条注册记录。科学论据来自以下正文，不来自搜索摘要。

| 方法与论文 | 发表身份 | 本轮实读范围 |
|---|---|---|
| [CpSDE: Designing Cyclic Peptides via Harmonic SDE with Atom-Bond Modeling](https://arxiv.org/html/2505.21452) | ICML 2025 / [PMLR 267:78827–78858](https://proceedings.mlr.press/v267/zhou25i.html) | §3.1、§3.4、Appendix J全文；摘要/目录及代码关键词定位 |
| [CP-Composer: Zero-Shot Cyclic Peptide Design via Composable Geometric Constraints](https://arxiv.org/html/2507.04225) | ICML 2025 / [PMLR 267](https://proceedings.mlr.press/v267/jiang25d.html) | §3.1、§3.5（含算法/表1）、Appendix B/F全文 |
| [DC-Flow: Target-Conditioned Cyclic Peptide Design via Delayed-Coupling Flow Matching](https://arxiv.org/html/2610.15391) | arXiv:2610.15391 v1，2026预印本；不标已同行评审 | §3.1、C.2、D.5、E.2、§5含限制/可复现说明全文 |
| [RINGER: Accurate and Efficient Structural Ensemble Generation of Macrocyclic Peptides using Internal Coordinate Diffusion](https://arxiv.org/html/2305.19800) | ID初始年2023，所读v2为2024-08-13；不据README旧标题另造论文 | Problem Definition、Limitations、S.2、Code and Data Availability全文 |
| [PepFlow: Full-Atom Peptide Design based on Multi-modal Flow Matching](https://arxiv.org/html/2406.00735) | ICML 2024 / [PMLR 235:27615–27640](https://proceedings.mlr.press/v235/li24o.html) | §3.1、Sampling Process/Alg.2、B.1全文，代码可用性定位句 |

## 3. 正文与实现逐项评审

### 3.1 CpSDE：范围相关，但官方源码必须暂缓

§3.1把任务定义为 P(P|T,C)：T为受体结构、C为成环部分原子-键图而非待预测输出。§3.4第2段原文 “Given the number of residues within the peptide and the cyclization information”；已知骨架和成环约束原子，未知自由位置在canonical残基间路由。末段说明残基概念在routed sampling中约束free-residue不能成为任意分子。因此可以给定非天然成环部分，但不等于任意NCAA身份/键图联合生成。Appendix J末正文段明确当前不自动选择给定受体的最佳成环类型；同附录承认键长/碰撞无效构象、松弛昂贵，湿实验仍待验证。

**官方代码检索截止**：本轮检索 `CpSDE "2505.21452" github`、完整标题+`code Zhou`、`"CpSDE" "github.com"`、`"Xiangxin Zhou" "CpSDE" code`；查arXiv正文代码关键词、完整PMLR落地页链接、[作者主页](https://zhouxiangxin1998.github.io)该论文pub-links及[Seed论文页](https://seed.bytedance.com/en/public_papers/designing-cyclic-peptides-via-harmonic-sde-with-atom-bond-modeling)。PMLR的`mlresearch`链接是出版仓库；作者该条目只见PDF链接。未核实官方实现并不证明不存在。repository URL/SHA/license/assets均置null，不能猜URL、抓同名第三方库或用新实现冒充原模型；恢复条件是论文/作者给出官方实现并补做tree/许可/入口审计。

### 3.2 CP-Composer：几何约束条件生成，不是化学图提案器

正文§3.1以受体结合位点/残基几何图建模，§3.5 Algorithm 2输入目标类型与距离约束，Inference段明确一次选择四类环约束之一。Appendix B Eq.11–15分别为K-D/K-E侧链lactam staple、头尾酰胺、Cys二硫、三Cys/TMB双环；给定端点/类型/距离，不能算模型自主选择连接化学或任意多环图。固定N的latent与数据定义的长度也不等于长度生成。

论文Appendix F直接指向官方库。固定提交源码证据：`generate.py:155-176,235-246`加载ckpt、建立测试dataset并提供CLI；`data/codesign.py:196-236`由processed dataset定义PromptDataset长度；`utils/const.py:591-598`为20AA，`data/format.py:21-36`关闭small-molecule vocabulary。README别名with/Conditions不覆盖论文via/Constraints的正式题名。

关键实施边界：`Readme.md:23-48`要求condition=1–4，先产满足几何要求的线性肽、筛选后用relaxer指定氨基酸索引成环；`Readme.md:48-57`列后处理脚本。`Readme.md:24,39`的checkpoint/ckpts路径与实际`checkpoints/`不一致，`configs/pepbench/test_prompt_codesign.yaml:6`仍是作者私有mmap路径。可准备源码，但没有验证Quick Start可跑。`relaxer/custom/1_3_5_TMB_with_H.pdb`是固定结构模板，严格源码获取时排除后会缺双环后处理资产。

### 3.3 DC-Flow：given L/Γ；direct与cofolding必须拆开

§3.1首段明确条件ξ=(L,Γ)，R为固定受体pocket，Y为骨架/序列/侧链；C.2加入预设N–C或SG–SG闭合边并限制SS端点为Cys。D.5把侧链lactam排除为数据范围，不是这类化学没有价值。`dcflow/geometry/protein/constants.py:205-226`定义20AA+UNK，前部modified→canonical映射不能当作非天然残基原化学生成。

论文摘要直接指向官方库。`README.md:53-94`与`inference.py:20-39`提供direct/guided/refine/cascade；长度/center/HT或SS输入已给定，peptide_reference仅提取长度/Cα中心。`README.md:89-94`规定cofolding用HT，正文§5承认cofolding不强制terminal SS闭合。direct即需ProteinMPNN；guided/refine/cascade另需JAX ColabDesign/AfCycDesign/AF参数（`README.md:32-51`；`EXTERNAL_MODELS.md:8-79`）。

`README.md:14-17`声明内置原始FP32 tensors；`checkpoints/manifest.json:2-9`给出27,792,656 bytes、float32、419 tensors及上游SHA-256 b6ed76cd0a700ea8b17a326d57ef5ec40873976d3337f85218d2880e75c43f61。本轮仅读小型manifest，没有下载或复算权重哈希。E.2明确HT和SS各为独立32候选配置、不能合并挑优；guided搜索的32最终候选不是等oracle成本。论文仍为预印本、发布是推理代码，不把README/smoke文档或作者自检当成本轮验证。

### 3.4 RINGER：严格限定固定图构象子任务

Problem Definition首段目标是给定宏环图G的p(C|G)，原子、键、序列、立体化学、长度和成环方式全已固定，不读受体、不设计新序列/连接图。Limitations段将验证范围限定为CREMP的homodetic 4/5/6mer、canonical侧链（含L/D和N-methylated），更大环、非canonical侧链与复杂拓扑列为未来工作。S.2说明参考ensemble来自CREST/GFN2-xTB，不能替代靶点亲和力真值。

正文Code and Data Availability直接指向Genentech/RINGER并说明含模型/splits；`setup.py:17-20`将evaluate注册至`ringer.eval:main`，`ringer/eval.py:631-693,745-749`读模型及训练统计元数据。`README.md:39`强调论文用conditional_paper早期检查点而非conditional默认版本；`README.md:55-84`要求闭环重建、侧链重建和拒绝过滤。只能在共同4–6mer图空间辅助比较构象覆盖/几何与成本，不能进入target-conditioned binder主榜。

### 3.5 PepFlow：目标条件多模态版本，执行被具体证据阻塞

本报告指Li等ICML 2024/arXiv:2406.00735，论文References末尾/A之前的代码句指向Ced3-han/PepFlowww，`README.md:6-10`一致；不与Kim组同名构象方法混用。§3.1为20种残基、给定n与受体的联合分布；Sampling Process/Alg.2更新位置/旋转/序列/侧链角，可固定部分模态做骨架给定序列设计或packing。B.1的数据长度3–25，pocket从参考肽10Å邻域提取。所读正文/接口未证实原生闭环或新连接图生成；`README.md:87`还将NCAA/chemical modification列未来改进。全原子重建不等于任意化学。

已定位入口：`models_con/inference.py:41-76`加载FlowModel并采样，`models_con/sample.py:36-44`提供sample_for_data_bb辅助函数；只证明源码存在。两个执行阻塞已于本轮报lead并获确认，不在此Boundary修上游：

1. `models_con/inference.py:48,52,53`重复三次`add_argument(--num_samples)`，同一默认argparse parser将冲突；静态发现，未运行模型。
2. 正文B.1原文“clustering based on 40% peptide sequence identity”，`README.md:55`却称“cluster complexes based on receptor sequence identity”；实体划分/泄漏边界不一致，未决，不能默认哪个代表论文协议。

**future_unblock**：主代理另行授权适配修CLI并独立测试；核对实际split/聚类脚本与模型来源；如做环肽比较须单列闭环适配而非冒称原生；权重/数据许可与运行授权另审。当前只列线性/模态辅助源码，runtime=blocked，不列首批可执行主基线。

## 4. 固定源码指纹、许可与资产

| 仓库 | 本轮默认分支 | 读取到的完整HEAD SHA | 许可边界 |
|---|---|---|---|
| CP-Composer | `master` | `e134db6e4a3f6daceae1f3b7a5df0b52d03f1e4a` | MIT软件；权重独立授权未明 |
| DC-Flow | `main` | `db79a55d59bbf3b2133c794ba34287b901749a9d` | MIT软件；权重独立授权未明 |
| RINGER | `main` | `33c1223563c0c2177da2f11a229a22a6b3a53fea` | MIT软件；权重独立授权未明 |
| PepFlow — target-conditioned multi-modal (Li et al., ICML 2024) | `main` | `16e0d267c2dbd96cdacbe5ac07c4dada0d61169b` | MIT软件；权重独立授权未明 |

四项官方归属均有论文直接链接支撑（见各节/JSON evidence），而非只信GitHub仓库自称official。源码许可读根LICENSE：CP/DC/PepFlow为1–21行，RINGER为1–7行。CP `utils/const.py:3-15`另有Apache-2.0头；DC `THIRD_PARTY_NOTICES.md:9-18`及licenses/记录MIT/Apache组件。不得把根MIT软件许可等同于独立的权重授权；本轮未发现明确单独覆盖权重的条款，weight_license=null。CP autoencoder借自PepGLAD（Readme.md:133）；DC AF参数遵循外部条款（EXTERNAL_MODELS.md:60-79）；PepFlow Drive权重/数据授权仍待核查。

### 4.1 必须排除的普通Git资产（bytes，不是LFS指针尺寸）

以下来自每项固定SHA的GitHub Git Trees API（`?recursive=1`均truncated=false），只取元数据，未取二进制内容。JSON列出完整embedded_assets及blob SHA。

| 方法 | 精确路径 | bytes | 类型 |
|---|---|---:|---|
| cp-composer | `checkpoints/autoencoder.pth` | 14,457,501 | model_weights |
| cp-composer | `checkpoints/version_325/checkpoint/epoch37_step85234.ckpt` | 22,283,429 | model_weights |
| cp-composer | `relaxer/custom/1_3_5_TMB_with_H.pdb` | 1,933 | structure_or_alignment |
| dc-flow | `checkpoints/dcflow.pt` | 27,792,656 | model_weights |
| dc-flow | `examples/5LSO/peptide.pdb` | 2,025 | structure_or_alignment |
| dc-flow | `examples/5LSO/pocket.pdb` | 30,375 | structure_or_alignment |
| dc-flow | `examples/5LSO/receptor.a3m` | 14,994 | structure_or_alignment |
| dc-flow | `examples/5LSO/receptor.pdb` | 70,146 | structure_or_alignment |
| ringer | `assets/models/conditional/models/best_by_valid/epoch=805-step=93496.ckpt` | 48,238,159 | model_weights |
| ringer | `assets/models/conditional_paper/models/best_by_valid/epoch=293-step=34104.ckpt` | 48,238,095 | model_weights |
| ringer | `data/cremp/test.csv` | 163,529 | dataset_split |
| ringer | `data/cremp/train.csv` | 5,797,767 | dataset_split |
| ringer | `ringer/utils/data/amino_acids.csv` | 4,114 | dataset_split |
| pepflow-multimodal | `playgrounds/gen_dataset.ipynb` | 5,785,714 | notebook_with_possible_embedded_outputs |

- CP两份权重合计 **36,740,930 bytes**；`data/`是源码包，不能整体当数据删除。`assets/1ssc_A_pocket.json`868 bytes亦是例子，不是生成器实现。
- RINGER两份权重合计 **96,476,254 bytes**；`data/tetrapeptides/`有 **50个pickle，共32,048,447 bytes**；连同train/test CSV，整个`data/`54个blob共38,009,743 bytes（含两个零字节.gitkeep）。首轮排除整个`data/`与`assets/models/`，50个pickle的逐文件路径/大小在JSON。
- PepFlow `data/`五个文件都是.py源码，共115,443 bytes；不能误排。`playgrounds/gen_dataset.ipynb`大于2MiB且可含嵌入输出，首轮排除全部notebook。当前tree没有.pt/.ckpt等模型文件；并非不需要权重。
- PepFlow外部Drive条目（只登记，不下载）：`PepMerge_release.zip`作者称1.2GB、`PepMerge_lmdb.zip`180MB、`model1.pt`/`model2.pt`各80MB，准确byte大小未知；证据README.md:44-57，链接在JSON。

### 4.2 LFS、子模块与只取源码建议

四个固定tree均未见任一层`.gitattributes`、`.gitmodules`或mode=160000 gitlink。已列大权重是真实普通Git blob，关闭LFS smudge不足以阻止其被checkout；本结论只覆盖当前固定tree，不是整个Git历史/外部发布包或所有小blob的LFS指针逐字节审计。PepFlow `openfold/`、DC `dcflow/vendor/openfold/`是树内普通源码，不是需要递归初始化的子模块。

建议交由主代理统一：先blobless partial clone + no-checkout，再按**逐文件源码白名单** sparse checkout，固定完整SHA，LFS smudge关闭且不递归子模块；不要先完整checkout再删权重，因为那已下载。源码后缀/必要LICENSE文档放行，2MiB单文件/50MiB单仓库上限；显式排除上述二进制、结构、对齐、CSV、训练日志、notebook输出及资产目录。`source_checkout.include_files`是在本轮固定tree上计算的建议列表，未执行获取；不覆盖主代理最终工具策略。

重要：严格源码排除化学模板/训练统计后可能不构成可运行包，这正是当前阶段的边界；所需资产应另作许可/授权而非偷偷放行。无权重数据获准、环境安装、import测试、推理或数值验收。

## 5. 公平比较限制与后续验收

1. **给定信息对齐**：先在共同20AA、相同L/pocket/预设拓扑条件下比较CP/DC；自主长度/连接化学的覆盖另报，不能对给定端点方法授予自主选择能力。CpSDE若获官方实现，也先按相同已给定C/长度条件比较。
2. **模式拆开**：DC direct HT、direct SS、guided/refine/cascade分开；cofolding只HT。CP完整约束筛选/成环/松弛计成本，不能只计网络采样。
3. **辅助不越界**：RINGER只在共同4–6mer固定图空间比构象；PepFlow仅线性/模态辅助且执行blocked；不把它们的不同指标放进环肽binder主排名。
4. **不借置信度充实测**：几何闭环、DockQ/能量/AF置信度不等于实测亲和力、可合成或疗效。预印本与同行评审状态分开；不复制论文数值作本机结果。
5. **预算/失败/划分**：对齐靶点实体、长度与拓扑可见信息、检查点、全部生成/筛选/预测器/松弛成本；无输出/非法图/超时纳入预定义失败，种子不充独立靶点。PepFlow划分冲突须解除；DC相同最终候选数不保证等oracle成本。

## 6. 自检与交付边界

- 交付：`/data_yutian/mwj/cyclopeptide/docs/baselines/reviews/generators.md` 与同目录 `generators.json`（顶层5对象数组）。
- JSON包含规定的paper/repository/task/role_suggestion/source_readiness/limitations/evidence，未知用null或unknown；CpSDE官方实现相关未知保留null。
- 模型执行状态全部未实测；PepFlow静态缺陷已路由且执行blocked；CpSDE暂缓。其余source_only_ready仅指报告/只读源码清单。
- 远端Python标准库自检已通过（exit 0）：顶层5方法且ID唯一、规定字段齐全、4个40位固定SHA、CpSDE仓库未知为null、5个普通Git权重不在源码白名单、所有源码文件清单均无结构/权重/CSV/notebook后缀且满足2MiB/50MiB上限；PepFlow两项执行阻塞保留。已回读两文件。此检查不导入或执行基线。

## 7. 证据链接索引

所有源码行号固定在上表完整SHA。JSON逐方法evidence提供可点击blob#L链接、正文段落定位与来源；tree_audit给GitHub API固定tree URL。本文没有把搜索摘要当正文，也没有把代码/文档存在当运行成功。

- [jdp22/CP-Composer_final 固定tree](https://api.github.com/repos/jdp22/CP-Composer_final/git/trees/e134db6e4a3f6daceae1f3b7a5df0b52d03f1e4a?recursive=1)；[LICENSE](https://github.com/jdp22/CP-Composer_final/blob/e134db6e4a3f6daceae1f3b7a5df0b52d03f1e4a/LICENSE)。
- [mianqiu00/DCFlow 固定tree](https://api.github.com/repos/mianqiu00/DCFlow/git/trees/db79a55d59bbf3b2133c794ba34287b901749a9d?recursive=1)；[LICENSE](https://github.com/mianqiu00/DCFlow/blob/db79a55d59bbf3b2133c794ba34287b901749a9d/LICENSE)。
- [Genentech/ringer 固定tree](https://api.github.com/repos/Genentech/ringer/git/trees/33c1223563c0c2177da2f11a229a22a6b3a53fea?recursive=1)；[LICENSE](https://github.com/Genentech/ringer/blob/33c1223563c0c2177da2f11a229a22a6b3a53fea/LICENSE)。
- [Ced3-han/PepFlowww 固定tree](https://api.github.com/repos/Ced3-han/PepFlowww/git/trees/16e0d267c2dbd96cdacbe5ac07c4dada0d61169b?recursive=1)；[LICENSE](https://github.com/Ced3-han/PepFlowww/blob/16e0d267c2dbd96cdacbe5ac07c4dada0d61169b/LICENSE)。

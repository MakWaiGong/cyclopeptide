# 环肽算法与八组 Benchmark：实现及实测状态

核验时间：2026-12-19（Asia/Shanghai）。本文件记录本地镜像的代码和资产核查，不表示在远端服务器运行过模型。公开数值的完整来源及全部已收录对照见 [Benchmark 对照表](benchmark-comparison-20261219.md)。

## 结论

**代码尚未完全契合算法的端到端方案；自研模型八组正式实测均为未测（不是零分）。** 测试只覆盖代码和合成输入，不能证明实际分子生成、结合能力或优于基线。仓库文献及补表的结果不是本次基线重跑，不足以断言全球 SOTA，也不与自研结果混排。

## 逐项对照

| 方案要求 | 当前状态 | 证据和缺口 |
|---|---|---|
| 构件图、原子图和映射 | 部分 | [subgraph.py](../../methods/ringweave/src/ringweave/chemistry/subgraph.py)、[expansion.py](../../methods/ringweave/src/ringweave/chemistry/expansion.py) 与 [topology.py](../../methods/ringweave/src/ringweave/chemistry/topology.py) 实现显式模板展开、原子归属和保守成环检查；可选 [rdkit_validation.py](../../methods/ringweave/src/ringweave/chemistry/rdkit_validation.py) 做价态/芳香性初筛。仍缺可信模板库、绝对立体化学和图规范化；单次交叉的绑定映射不验证外部结构或坐标的来源。 |
| 靶点条件图提案与初代 | 部分 | [graph.py](../../methods/ringweave/src/ringweave/proposal/graph.py) 实现外部合法掩码和采样，[torch_proposal.py](../../methods/ringweave/src/ringweave/proposal/torch_proposal.py) 提供条件图动作网络原型；真实的动作语义、化学合法性、可信靶点表征和初代流水线未完成。 |
| 正反交及变异 | 部分 | 构件交叉、[mutation.py](../../methods/ringweave/src/ringweave/chemistry/mutation.py) 和 [fragment_edit.py](../../methods/ringweave/src/ringweave/chemistry/fragment_edit.py) 支持显式片段及桥边编辑；真实化学规则、自动接缝搜索与完整变异仍未完成。 |
| 后代坐标初值与条件流 | 部分 | [flow/core.py](../../methods/ringweave/src/ringweave/flow/core.py) 与 [placement.py](../../methods/ringweave/src/ringweave/flow/placement.py) 提供数值核心及距离约束粗摆放；[torch_velocity.py](../../methods/ringweave/src/ringweave/flow/torch_velocity.py) 为 PyTorch 神经速度场原型。模型只通过了合成验证，不编码完整供体定向形状或手性，尚无真实训练权重或正式生成能力。 |
| 界面和几何终点评分 | 部分 | [geometry.py](../../methods/ringweave/src/ringweave/scoring/geometry.py) 为固定参数几何评分原型，缺完整化学、立体化学、势能项及校准，不能作为正式基准的独立计分器。 |
| 擂台及 Pareto 留存 | 部分 | [selection.py](../../methods/ringweave/src/ringweave/evolution/selection.py) 和 [generation.py](../../methods/ringweave/src/ringweave/evolution/generation.py) 实现外部回调驱动的有预算单代选择；[受限构象去重](../../methods/ringweave/docs/conformer-dedup.md)可选接入单代及多代轮末，近似去重不会替代精确缓存身份。身份规范化、可信立体标签、评分上下文和真实模型调用仍由调用方负责。 |
| 全流程训练、推理和消融 | 部分 | [training_data.py](../../methods/ringweave/src/ringweave/flow/training_data.py) 构造合成全局/修复训练对，[torch_training.py](../../methods/ringweave/src/ringweave/flow/torch_training.py) 支持训练/验证分离和双分支损失；[图轨迹训练原语](../../methods/ringweave/docs/graph-trajectory-training.md) 仅在受限 CPU 模型和合成轨迹上测试。未验证输入原子身份、同源去重和真实数据来源。修复起点直接由终点扰动生成，记录的随机种子及尺度可能使终点可被逆算，只能作重建诊断，不能作为盲测生成输入。尚无真实数据训练的目标条件生成器；合成测试不能替代模型运行。 |

本地镜像中的算法文档是 210 行版本；GitHub 在前次核查时的 `926bd766564d61f2ee322b2e24be3a66e2d0ad34` 中算法文档是更详细的 302 行版本。两者不应互相覆盖；同步时保留 GitHub 版本。本审计区分了该版本所要求的原子展开、合法性、训练网络及评分与目前原型之间的缺口。

条件流训练器现在将记录迭代和训练放在 PyTorch CPU 随机状态恢复范围内，但记录生成仍以调用前状态为起点，单靠训练种子不能重放随机输入；其他随机源及并发访问不受其管理。为防止模型钩子在验证中修改状态或将梯度传播到外部对象，训练器现在拒绝模型子类、自定义子模块和已安装的实例或 PyTorch 模块全局钩子。这是有意收紧先前接口，不是对不可信输入的沙箱，也不解决测试信息经数据内容泄漏的问题。

## 八组 Benchmark 当前状态

A–H 的字母分组沿用现有对照表；B、F、G 等按原协议进一步分子表。本次没有模型预测、原始结构计分或正式比较运行，所有自研项均为“未测”。

| 组 | 任务及部分公开参照（不等于本次实测） | 自研正式实测 | 当前主要障碍 |
|---|---|---|---|
| A | 分拓扑 LNR；GeoCycler 头尾 Pass@5 96.06% | 未测 | 无完整生成模型、冻结测试输入及同协议预测 |
| B | LNR-56；CPSea DiffPepBuilder Final 51.0%；另一协议 FAR-DPO 57.8% | 未测 | 两个论文协议不可混并；无自研输出、固定预算及独立逐条测量 |
| C | LNR-93 Direct；DC-Flow (SS) Cyc. 99.1% | 未测 | 无按该协议运行的生成器、候选和原始计分 |
| D | CREMP；DMCG COV-R 78.3%，RINGER COV-P 79.6% | 未测 | 无对应构象模型输出及独立结构距离矩阵 |
| E | PRETZEL 姿态；Protenix-v2 中位 RMSD 9.05 Å | 未测 | 无指定数据及同协议预测/姿态计分 |
| F | 单体；HighFold Rank1 平均 Cα RMSD 1.47810 Å；另一补表 HighFold3 1.33775 Å | 未测 | 两子协议不能假定同一数据；无自研预测 |
| G | CABS-flex S11 AlphaFold 1.958 Å；S12 未标记 APPTEST 1.973 Å | 未测 | 无自研预测；样本覆盖和训练重叠须逐项控制 |
| H | MODPEP2.0 Best-of-100 Cα RMSD 1.662 Å | 未测 | 无自研预测；事后最佳不是盲选首位 |

公开参照来自既有论文汇总或公开补表复算，不代表在本次测试环境重新运行基线。G 组的部分原表有依赖实验结构的事后选模和依预测选择参考构象等口径限制，详见 [CABS PRIME 核查](cabs-prime-readiness-20261219.md)；不能将其笼统解释为固定独立真值上的盲选首位。各指标分别采用各自原协议，不能横向拼成综合排名。正式比较须明确训练/验证/测试样本及许可、训练暴露、靶点划分、每方法预算与选模、检查点、生成输出及独立统一计分；记录失败和分母。

B 组的三项同槽联合条件已有[合成输入聚合回归](cpsea-three-gates-synthetic.md)，用于检查联合分母及失败处理；它不是 CPSea 的实际结构计分，也不代表模型或基线已运行。当前 v2 比较器仍只接收声明为合成的数据。

## 核验环境与限制

本地 Windows 镜像没有 `.git`，Git 规则检查不能在该镜像通过。本地权重清单 `weights: []`；本地缺少正式训练/测试划分与生成器。后续 SSH 已恢复并对服务器做只读核查，其较旧且含未提交改动，细节见 [远端项目核查](remote-readiness-20261219.md)；本次没有在服务器执行训练或模型评测。任何远端或 GitHub 状态应以各自的实际回读为准。

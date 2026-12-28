> **历史说明，不作为操作入口。** 以下为迁移前的 `README.md`，文内命令与状态仅描述原版本。请使用[现行首页](../../README.md)和[路径映射](moved-paths.tsv)。

# Cyclopeptide

面向给定靶蛋白和目标界面的全原子环肽研究。**v0.1.0 已实现公开数值表复算和匿名结果的统一评测**；自研算法已有部分组件，但完整生成模型尚未实现，没有模型推理或实验亲和力成绩。

当前可测试的部分包括构件图子图继承、固定图条件流数值基础和多目标种群选择。它们分别需要调用方提供化学规则、速度场和已测分数，不会自行训练网络或验证真实分子；合成测试不是环肽生成实验。身份和构象的等价关系由调用方确定，当前实现不负责化学图规范化。

另有显式模板原子展开、掩码提案、单步变异、单代预算调度、四参数可训练线性速度场和几何评分原型。它们已用合成输入进行组件与链路测试，但依然缺少完整化学规则、经真实数据验证的图条件网络、有效真实训练数据和经校准的独立计分器，不应视为可用于正式 Benchmark 的端到端模型。

当前还提供可选 PyTorch 图条件神经速度场、距离约束粗摆放和 RDKit 化学初筛；PyTorch/RDKit 不属于基础依赖，使用这些模块需自行配置对应环境。它们只通过了工程及合成数据验证，神经场不表达手性，RDKit 初筛也不证明完整化学、构象或结合有效性。

## 服务器运行环境（强制）

旧说明中的机器专属路径不随仓库分发。团队服务器每个终端和作业须先激活并核对指定环境，失败即停。请以[现行环境约定](../../README.md#环境与检查)为准。

## 从这里开始

Python 3.10+；从项目根运行，以下两个例子不联网、不需要 GPU 或第三方包：

```bash
python scripts/evaluate.py reported
python scripts/evaluate.py ledger --plan configs/evaluation/example.plan.json --records tests/fixtures/example.records.json --out runs/demo-v1
```

第一条核对五项论文研究的汇总数字；第二条是合成数据的接口自检。输出目录须为新目录。公开逐例误差表复算另需两个可选的 Office 读取库和原始补表。

- [训练监控与数值 Benchmark](../../evaluation/protocols/monitoring-and-benchmarks.md)：`python scripts/monitor_demo.py --out runs/monitor-demo --progress on` 用纯数值回归验收进度、日志和断点恢复；`python scripts/benchmark.py --out runs/archive-audit` 复核归档数字。两者均不运行环肽生成模型。
- [基线与文献指标：哪些结果可以比？](../baselines/metrics-v1.md)
- [统一接口、数据获取、协议指纹和失败处理](../../evaluation/protocols/evaluation-v1.md)
- [四份补表实测：重复样本、选择偏差与分母](../results/offline-v1.md)

## 目录

| 路径 | 职责 | Git 管理 |
| --- | --- | --- |
| `src/cyclopeptide/` | 自研化学规则、图提案、坐标流、遗传搜索、评分和评测 | 是 |
| `baselines/` | 基线适配、环境定义和复现说明 | 是 |
| `third_party/` | 固定版本的外部仓库 | 子模块指针 |
| `configs/` | 训练、生成、评测、任务和实验组合 | 是 |
| `manifests/` | 源码与选定权重的来源、版本和校验记录 | 是 |
| `data/manifests/`、`data/splits/` | 数据来源记录和固定划分 | 是 |
| `data/raw/`、`data/processed/`、`data/targets/` | 数据本体和靶结构 | 仅目录标记 |
| `checkpoints/` | 第三方与自训权重 | 仅说明和目录标记 |
| `runs/` | 每次运行的候选、谱系、日志和指标 | 仅说明和目录标记 |
| `scripts/`、`tests/`、`docs/` | 工具入口、检查和研究文档 | 是 |

详情见 [目录约定](legacy-layout.md)、[决策记录](../decisions/decisions.md) 和 [基线核查约定](../baselines/README.md)。

## 算法与实验

- 冻结的基准快照有一处 CREMP 后处理描述更正，见 [CREMP 准入说明](../results/cremp-readiness-20261219.md)；原始快照保留以供摘要校验。
- [数学算法说明](../../methods/ringweave/docs/algorithm.md) 给出算法方案；[代码契合度与八组基准状态](../results/algorithm-benchmark-audit-20261219.md) 区分部分实现、缺项与未测结果。完整方案尚未实现或验证。
- [文献调研、创新边界与投稿定位](../literature/related-work.md) 对照环段互换、构象交叉、模板复用和条件流等先例，说明哪些结论仍缺乏证据。
- [实验协议草案](../../experiments/experiment_protocol.md) 区分共同任务比较、化学空间覆盖和自研消融；任务、数据与预算尚未冻结。

早期基线评审中的算法行号对应[更新前的 210 行原稿](https://github.com/MakWaiGong/cyclopeptide/blob/14ef844e269a6bd5d2d936927e0a52803244fb96/docs/algorithm.md)，不对应本次更新后的章节。

## 仓库检查

包含目录、Git 边界、离线指标、公开表及失败处理。缺少补表或相应读取库时，五项实表检查明确标记跳过，不计为通过：

```bash
python -X utf8 -m unittest discover -s tests -v
```

## 外部源码

**主仓库中的六个子模块是版本指针，不是源码副本。** 普通克隆后目录可能为空。可运行 `python scripts/verify_baseline_sources.py` 离线核对当前工作树；只有 `VERIFIED` 表示源码文件与清单一致。只查主仓库引用时使用 `--pins-only`。见[六库状态与安全说明](../../third_party/README.md)。

外部源码保持上游目录结构，使用固定 commit 的子模块。代码获取策略必须排除权重、数据和 LFS 实体文件；不执行安装脚本、不递归初始化上游子模块。获取状态和限制登记在 `manifests/baselines.json`。已完成六库源码视图，见 [基线选择](../baselines/selection.md) 和 [获取验收](../baselines/acquisition_verdict.md)。使用 `python3 scripts/fetch_baseline_sources.py <repo_id> ...` 恢复源码；子模块默认 update=none 防止意外取回资产。
不要直接用全量递归初始化替代已记录的源码专用获取策略。

## 权重与结果

开发期检查点保存在 `checkpoints/trained/<run_id>/`，运行结果保存在 `runs/<run_id>/`。重要产物另行备份；Git 忽略不等于备份。第三方权重优先使用官方来源，选定版本记录到 `manifests/weights.yaml`，本轮不获取。

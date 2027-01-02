# Cyclopeptide 工作台

环肽平台把**检验什么**、**谁来参加**和**如何独立计分**分开。这里是使用手册；[Agent 入口](AGENTS.md)指向[项目 Skill](.agents/skills/cyclopeptide-platform/SKILL.md)。

## 先判断手上是哪一份

下表面向单根平台。确认实际主机、Git 根、分支与提交，再读目标版本的 `CONTRIBUTING.md`、`docs/overview/project_layout.md` 和模块文档。镜像若只有根级 `baselines/`、`checkpoints/` 而没有 `cyclopeptide.py` 和两张登记表，按旧版处理：**只能核对材料，不能用它判断远端缺件或覆盖远端**。不在镜像初始化 Git。仅验证本规范可用 [接管手册](.agents/skills/cyclopeptide-platform/references/handoff.md) 的 `--bundle-only`。

## 到哪里查、在哪里改

| 问题 | 单根平台的入口 | 不在这里做什么 |
|---|---|---|
| 有哪些方法、任务、资产？ | `cyclopeptide.py` → `api/`；先读 `api/README.md` | 目录查询不负责调度、授权或证明资产完整 |
| 如何定义一个可比较的问题？ | `benchmarks/README.md`、`benchmarks/registry.yaml`、`benchmarks/tasks/`、`benchmarks/schemas/` | 不在任务中指定主方法，不存私测明细 |
| 数据从哪里来？ | `data_pipeline/` 维护公共处理与审计；`data/` 存原件、派生产品、划分与清单 | 不把原件搬进代码或复制给每个方法 |
| 改模型还是接上游？ | `methods/registry.yaml` 映射稳定 ID 到目录；自研在 `methods/ringweave/`，外部适配也归 `methods/`；`third_party/` 固定上游，`manifests/` 记来源 | 不直接改子模块、跨方法导入或恢复根级 `baselines/` |
| 谁参加、如何对照？ | `experiments/registry.csv` 与 `experiments/<experiment>/` 记录方案、角色和配置 | 草案不等于运行许可，不回填虚构成绩 |
| 到哪里查结果和权重？ | `runs/<run_id>/` 存一次执行、断点、提交与父运行；`weights/<方法目录>/<版本>/` 存获准复用的正式权重 | 不迁移历史批次，不把中间断点当成正式权重 |
| 如何复算与报告？ | `evaluation/` 校验并独立计分；`analysis/` 统计制图；`docs/` 留决策与结论，`assets/` 放展示素材 | 不重新调用待测模型，不修改旧成绩或用搜索分替代评价 |
| 如何验证变更？ | `tools/verification/` 和 `tests/integration/` 管公共约定；方法自测归各自目录 | 不把第三方仓库或历史快照当作活动实现 |

## 拿到一篇新论文

完整研读时分别回答两个问题：

- **怎样评？** 换掉论文模型，哪些图表还能用相同的评价与绘图程序生成？按[研究核验指南](.agents/skills/cyclopeptide-platform/references/research.md)逐实验、逐面板检查，优先复用作者指标。列清哪些接口够用、哪里只缺绘图、哪里需要补交字段或另立协议。
- **怎样改进 RingWeave？** 按[算法借鉴评审单](.agents/skills/cyclopeptide-platform/templates/algorithm-review.md)判断哪些部件能接入、哪些只能借鉴思路、哪些不值得做。即使不新增评测任务，也要说明论文对现有算法的启发和验证办法。评审不等于获准改模型或运行实验。

**到哪里看 SOTA？** 看对应 Benchmark 的[任务文档第八章](.agents/skills/cyclopeptide-platform/templates/task.md#08-文献与基线成绩)。先按论文看各自报道的成绩和划分，再看哪些指标能放在一起比较。新论文补入对应任务，平台总览只做导航。不统一成绩表头、不为补表复测、不自动合并或排名。

只读讨论直接给出对照和缺口。获准准备材料时，按[缓存、交付与数据版本](.agents/skills/cyclopeptide-platform/references/delivery.md)在同一批次内分开保存原件和待审交付。项目 HF Dataset 的固定提交、内容清单与划分共同标识一版数据；只读到仓库首页不算拿到数据。

## 只读上手

仅在**已确认可信的单根工程**内执行。下面是普通检出的例子；在 LYT1，每个新终端先按[环境约定](.agents/skills/cyclopeptide-platform/references/handoff.md)核实专用环境，并给第一条命令追加 `--lyt1-root <已核实绝对根>`。预检成功后再查目录。使用 Python 3.10+，不需要下载、GPU 或模型权重：

```sh
python -I -B -S .agents/skills/cyclopeptide-platform/scripts/preflight.py
python -B -S -c "from cyclopeptide import lab; print(lab.paths.root()); print(sorted(lab.methods.list())); print(sorted(lab.tasks.list()))"
```

`lab.paths.root()` 必须与预期工程根一致。`lab.data.list()` 只列清单；`lab.weights.list(method='ringweave')` 只列声明；`lab.runs.list()` 只看新格式记录。空列表或空字典不能证明历史上没有资产。**`lab.runs.create` 是写操作**，只新建计划和清单，不是预览或执行命令。

如果只想核对示例协议的身份，先确认任务表中 `demo-events` 仍引用该合成示例，再运行：

```sh
python -B -S evaluation/scripts/evaluate.py task-id --task evaluation/protocols/examples/comparison.example.json
```

这不读取真实测试集，也不产生模型成绩。查论文或准备新任务时按[研究核验指南](.agents/skills/cyclopeptide-platform/references/research.md)分清目录登记、真实数据可用性、独立复算和正式排名。不要把其他平台的命令、目录或能力当成这里已经实现的功能。

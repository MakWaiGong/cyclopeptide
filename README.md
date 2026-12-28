# Cyclopeptide · 环肽科研平台

Cyclopeptide 在**一个工程根目录**里管理研究方法、共享数据、实验方案和独立评测。**RingWeave** 是目前唯一的自研方法；另外六个外部方法已登记源码来源，尚未完成复现。主方法和对照方法由每项实验指定。

[项目地图与旧路径](docs/overview/project_layout.md) · [API](api/README.md) · [方法列表](methods/README.md) · [任务标准](benchmarks/README.md) · [实验登记](experiments/registry.csv) · [协作规范](CONTRIBUTING.md)

## 第一次使用

使用 Python 3.10+，在仓库根目录查询登记表。无需安装模型依赖、下载数据或使用 GPU。团队服务器每个新终端和作业脚本必须先按[环境约定](#环境与检查)激活专用环境。

```sh
python -B -c "from cyclopeptide import lab; print(list(lab.methods.list())); print(list(lab.tasks.list()))"
```

应看到 `ringweave` 等 7 个方法标识，以及合成示例 `demo-events`。**登记不代表可运行。** [五项研究计划](experiments/README.md)均为草案，示例分数和公开论文数据都不是项目实测成绩。

## 工程拓扑

[![共享数据、自研方法和上游适配汇入实验；任务由 benchmarks 约定，API 查询本地资产。运行提交由独立评测计分，再分析并形成报告。](assets/readme/project-topology.svg)](assets/readme/project-topology.svg)

箭头表示职责交接，不是自动执行流程。点击图查看原图。

## 代码和资产放在哪里？

```text
cyclopeptide/
├── api/             查询方法、任务和资产；登记运行
├── data_pipeline/   共享数据处理与质量检查程序
├── methods/         RingWeave 和六个外部方法的本组接入目录
├── third_party/     上游原始仓库的固定 Git 子模块
├── benchmarks/      任务标准：允许的输入、预算、提交与失败规则
├── experiments/     实验方案：研究问题、参与方法及对照变体
├── evaluation/      独立检查、计分、汇总与回放
├── analysis/        统计、表格、科研绘图及报告程序
├── data/            数据资产：原件、派生数据、划分和来源清单
├── weights/         经审核、可复用的正式权重
├── runs/            一次执行一个 run_id，含日志、断点与提交
├── manifests/       外部源码和权重来源登记
├── tools/           环境检查和工程维护
├── tests/           跨模块集成测试
├── docs/            决策、文献、数据说明及正式报告
└── assets/          首页图件等展示资源
```

**同一根目录不等于全部提交 Git。** [数据](data/README.md)、[正式权重](weights/README.md)和[运行产物](runs/README.md)留在本地并单独备份。新资产默认不入库，仅审核后提交说明、清单、划分和目录标记。少量旧证据已由历史版本跟踪，不代表克隆包含完整真实数据、权重或运行历史。不要递归初始化外部仓库。

## 按工作找入口

| 要做的事 | 从这里开始 | 交接时保留什么 |
| --- | --- | --- |
| 整理或检查数据 | [公共数据工程](data_pipeline/README.md) · [数据说明](data/README.md) | 数据来源、版本、划分及排除依据；原件只读 |
| 开发或接入方法 | [RingWeave](methods/ringweave/README.md) · [方法登记表](methods/registry.yaml) · [上游源码](third_party/README.md) | 稳定的方法 ID、代码版本、环境和适配说明 |
| 设计对照 | [基准任务](benchmarks/README.md) · [实验方案](experiments/README.md) · [参数归属](docs/overview/configuration.md) | 固定检验标准，再列出方法、角色和变体 |
| 记录运行 | [API 示例](api/README.md) · [运行记录](runs/README.md) | `run_id`、实际配置、输入身份、上游运行、失败及产物 |
| 复核并发布结论 | [独立评测](evaluation/README.md) · [分析](analysis/README.md) · [结果](docs/results/) | 提交、计分依据、统计结果和可复查的来源 |

例如，新增一个对照只需在实验方案引用已登记的方法 ID，不必复制 RingWeave。若更改输入范围、预算或主要终点，应新建任务版本，而不是改写旧成绩。

## 环境与检查

根包提供目录 API、公共数据检查及 `cycle-eval`；模型包 `ringweave` 单独维护依赖和测试。团队服务器须先激活既有 `cyclopeptide` 环境，按[受控启动脚本](methods/ringweave/scripts/train_joint.sh)核对路径，失败即停。其他机器使用自己的 Python 环境。为避免误用旧安装包，以下命令从仓库根使用**源码入口**。

```sh
# 合成任务：核对任务摘要，不执行模型
python -B evaluation/scripts/evaluate.py task-id --task evaluation/protocols/examples/comparison.example.json
# 合成台账：演示独立复核，不代表真实成绩
python -B evaluation/scripts/evaluate.py ledger --plan evaluation/protocols/examples/example.plan.json --records evaluation/tests/fixtures/example.records.json
# 验证方法表、任务、隔离边界及临时目录中的运行登记（标准库 + Git）
python -B tools/verification/check_workspace.py --layout
# 新克隆只核对上游固定版本，不下载第三方源码
python -B tools/verification/verify_baseline_sources.py --pins-only
```

完整离线回归请在 Linux 上运行 `python -B tools/verification/check_workspace.py`，需安装方法依赖。部分断点与模型文件测试依赖 `O_NOFOLLOW` 和目录 `fsync`，原生 Windows 可先运行上面的 `--layout` 检查。已按清单准备好上游源码时，去掉 `--pins-only` 才会核对本地文件。更多入口见[操作清单](docs/overview/entrypoints.md)。

方法内部搜索分不替代独立评测；现有[诊断与回放协议](evaluation/protocols/evaluation-comparison.md)不等于已完成真实结构评分。训练、外部方法执行和正式评测需分别确认数据准入、授权及资源。

## 从旧目录迁入

- 原 `baselines/` 中的六个适配目录归入 [methods/](methods/README.md)，保留旧方法 ID。`third_party/` 和[历史选型证据](docs/baselines/selection.md)不改名。
- 新正式权重放 `weights/<方法目录>/<版本>/`，训练断点留在 `runs/<run_id>/checkpoints/`。旧运行和冻结证据保留原位，不能拿历史快照替代活动源码。
- 原 `src/cyclopeptide` 内的模型、评测及公共数据检查已分开。旧脚本改名对照见[入口表](docs/overview/entrypoints.md)和[源码调用说明](docs/overview/source-entry.md)；旧资料见[迁移前说明](docs/overview/legacy-readme.md)（仅供追溯）。旧单数 `run/`、审查工作树及源数据按原路径只读保留。
- [完整映射与回退](docs/overview/project_layout.md#迁移兼容) · [联合流契约](methods/ringweave/docs/joint-flow-v1.md) · [数据审计](docs/real-training-data-audit-20261224.md) · [基准参照](docs/benchmark-targets.md) · [研究文献](docs/literature/related-work.md) · [CREMP 口径更正](docs/results/cremp-readiness-20261219.md)

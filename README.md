# Cyclopeptide · 环肽研究工程

**RingWeave** 是当前唯一的自研方法，Python 包名为 `ringweave`。工程名仍为 `cyclopeptide`。固定图和旧串联提案是同一个方法中的组件或对照，不另建一代。

[带注释的项目地图](docs/overview/project_layout.md) · [RingWeave](methods/ringweave/README.md) · [操作入口](docs/overview/entrypoints.md) · [参数归属](docs/overview/configuration.md) · [双人协作](CONTRIBUTING.md)

## 工程拓扑

[![共享数据、RingWeave 与外部基线汇入实验方案；运行记录经独立评测和统计分析后形成结果报告。](assets/readme/project-topology.svg)](assets/readme/project-topology.svg)

箭头表示模块之间的交接关系，不代表实验已完成。点击图可查看原图。

## 要做什么，去哪里

| 工作 | 位置 | 约定 |
| --- | --- | --- |
| 开发模型 | [methods/ringweave/](methods/ringweave/) | 独立的 `src`、`scripts`、`configs`、`tests`、`docs` 和依赖定义。新方法按名字另建，不跨方法导入。 |
| 构建和核查数据 | [data_pipeline/](data_pipeline/README.md) | 通用程序，与方法专有加载器分开。 |
| 找数据和划分 | [data/](data/README.md) | 原件只读，保留原有批次。 |
| 接入基线 | [baselines/](baselines/README.md) · [third_party/](third_party/README.md) | 本组适配放前者，上游源码放后者。[源码清单](manifests/baselines.json)记录固定版本。 |
| 约定实验 | [experiments/](experiments/README.md) | 先登记问题与协议，草案不是运行批准或成绩。 |
| 查权重和结果 | [checkpoints/](checkpoints/README.md) · [runs/](runs/README.md) | 使用运行 ID 关联，重要资产另行备份。 |
| 计分和分析 | [evaluation/](evaluation/README.md) · [analysis/](analysis/README.md) | 先按固定协议计算，再做统计与绘图；搜索分不代替独立评价。 |
| 审核与维护 | [决策](docs/decisions/) · [结果](docs/results/) · [工具](tools/) | 标明依据、日期和适用范围。 |

## 环境与检查

以下命令均从工程根运行。根项目只打包独立评测及共享数据检查，保留 `cycle-eval` 命令。模型在 `methods/ringweave/` 独立打包；源码入口不要求预先安装旧包。**LYT1 每个新终端及作业脚本必须先激活既有专用环境**，失败或路径不符立即停止：

LYT1 的环境初始化与路径检查见[受控启动脚本](methods/ringweave/scripts/train_joint.sh)。本地开发使用独立环境，不需要访问服务器。

离线检查（Python 3.10+，最后一项需要 pytest；模型测试另需相应依赖）：

```sh
python -B methods/ringweave/scripts/train_joint.py --help
python -B evaluation/scripts/evaluate.py reported
python -B evaluation/scripts/evaluate.py ledger --plan evaluation/protocols/examples/example.plan.json --records evaluation/tests/fixtures/example.records.json
python -B -m pytest -q tools/verification/tests data_pipeline/tests evaluation/tests
```

`reported` 只核对公开汇总；`ledger` 示例是合成数据，不是模型实测。模型测试用 `python -B -m pytest -q methods/ringweave/tests`，不收集第三方源码和历史运行快照。

## 研究状态与旧路径

- [联合流契约](methods/ringweave/docs/joint-flow-v1.md)、[从头设计入口](methods/ringweave/docs/joint-denovo-preparation-20261224.md)和[数据审计](docs/real-training-data-audit-20261224.md)只描述当时的证据。目录迁移不代表已完成真实训练或独立评测。
- [文献及创新边界](docs/literature/related-work.md) · [CREMP 口径更正](docs/results/cremp-readiness-20261219.md)。冻结的公开参照表只作资料，不是项目实测。
- 原根级源码、脚本、配置和测试已按职责分配，见[路径对照](docs/overview/project_layout.md#迁移兼容)。历史材料不能替代缺失的活动源码。与服务器合并时逐文件核对，不可整树覆盖。
- [基准参照](docs/benchmark-targets.md) · [对照与回放](evaluation/protocols/evaluation-comparison.md) · [基线选型](docs/baselines/selection.md)。六个外部仓库仅登记源码视图，子模块 `update=none`；不递归初始化，不自动获取模型、数据或执行上游安装脚本。

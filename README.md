# Cyclopeptide

面向给定靶蛋白和目标界面的全原子环肽研究。**v0.1.0 已实现公开数值表复算和匿名结果的统一评测**；自研生成算法仍为提案，没有模型推理或实验亲和力成绩。

## 从这里开始

Python 3.10+；从项目根运行，以下两个例子不联网、不需要 GPU 或第三方包：

```bash
python scripts/evaluate.py reported
python scripts/evaluate.py ledger --plan configs/evaluation/example.plan.json --records tests/fixtures/example.records.json --out runs/demo-v1
```

第一条核对五项论文研究的汇总数字；第二条是合成数据的接口自检。输出目录须为新目录。公开逐例误差表复算另需两个可选的 Office 读取库和原始补表。

- [基线与文献指标：哪些结果可以比？](docs/baselines/metrics-v1.md)
- [统一接口、数据获取、协议指纹和失败处理](docs/evaluation-v1.md)
- [四份补表实测：重复样本、选择偏差与分母](docs/results/offline-v1.md)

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

详情见 [目录约定](docs/project_layout.md)、[决策记录](docs/decisions.md) 和 [基线核查约定](docs/baselines/README.md)。

## 算法与实验

[算法草稿](docs/algorithm.md) 为用户提供文稿的原文副本，保留为研究提案，不视为已确认的实现契约。
[实验协议草案](docs/experiment_protocol.md) 区分共同任务比较、化学空间覆盖和自研消融；任务、数据与预算尚未冻结。

## 仓库检查

包含目录、Git 边界、离线指标、公开表及失败处理。缺少补表或相应读取库时，五项实表检查明确标记跳过，不计为通过：

```bash
python -X utf8 -m unittest discover -s tests -v
```

## 外部源码

**主仓库中的六个子模块是版本指针，不是源码副本。** 普通克隆后目录可能为空。可运行 `python scripts/verify_baseline_sources.py` 离线核对当前工作树；只有 `VERIFIED` 表示源码文件与清单一致。只查主仓库引用时使用 `--pins-only`。见[六库状态与安全说明](third_party/README.md)。

外部源码保持上游目录结构，使用固定 commit 的子模块。代码获取策略必须排除权重、数据和 LFS 实体文件；不执行安装脚本、不递归初始化上游子模块。获取状态和限制登记在 `manifests/baselines.json`。已完成六库源码视图，见 [基线选择](docs/baselines/selection.md) 和 [获取验收](docs/baselines/acquisition_verdict.md)。使用 `python3 scripts/fetch_baseline_sources.py <repo_id> ...` 恢复源码；子模块默认 update=none 防止意外取回资产。
不要直接用全量递归初始化替代已记录的源码专用获取策略。

## 权重与结果

开发期检查点保存在 `checkpoints/trained/<run_id>/`，运行结果保存在 `runs/<run_id>/`。重要产物另行备份；Git 忽略不等于备份。第三方权重优先使用官方来源，选定版本记录到 `manifests/weights.yaml`，本轮不获取。

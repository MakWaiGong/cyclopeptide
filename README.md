# Cyclopeptide

面向给定靶蛋白和目标界面的全原子环肽生成研究。当前仓库处于项目骨架与基线源码筹备阶段，不代表算法已实现、模型已复现或生成效果已验证。

## 本轮范围

- 建立可追溯的目录、版本与实验记录规范。
- 核对文献和作者实现，选择并获取固定版本的基线源码。
- 不安装模型环境、不下载权重或数据、不运行模型；暂不接入 Hugging Face。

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

以下只检查目录与 Git 忽略规则，不运行模型，也不验证科学效果：

```bash
python3 -m unittest discover -s tests -v
```

## 外部源码

外部源码保持上游目录结构，使用固定 commit 的子模块。代码获取策略必须排除权重、数据和 LFS 实体文件；不执行安装脚本、不递归初始化上游子模块。获取状态和限制登记在 `manifests/baselines.json`。已完成六库源码视图，见 [基线选择](docs/baselines/selection.md) 和 [获取验收](docs/baselines/acquisition_verdict.md)。使用 `python3 scripts/fetch_baseline_sources.py <repo_id> ...` 恢复源码；子模块默认 update=none 防止意外取回资产。
不要直接用全量递归初始化替代已记录的源码专用获取策略。

## 权重与结果

开发期检查点保存在 `checkpoints/trained/<run_id>/`，运行结果保存在 `runs/<run_id>/`。重要产物另行备份；Git 忽略不等于备份。第三方权重优先使用官方来源，选定版本记录到 `manifests/weights.yaml`，本轮不获取。

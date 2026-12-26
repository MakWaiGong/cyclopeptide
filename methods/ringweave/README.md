# RingWeave

这是 `cyclopeptide` 工程目前唯一的自研方法。包名为 `ringweave`，方法名为 **RingWeave**。联合流是当前主线，固定图、串联提案和搜索是同一工程内的组件或对照，不是另一代模型。

## 阅读顺序

1. [设计目标](docs/algorithm.md) → [联合流契约](docs/joint-flow-v1.md) → [入口与数据格式](docs/joint-flow-training.md)。旧文档中的验收数字只对应当时版本。
2. [数据表示](src/ringweave/data/) 与 [化学规则](src/ringweave/chemistry/) 只负责本方法的语义。跨项目的划分检查在[公共数据工程](../../data_pipeline/README.md)。
3. [模型](src/ringweave/models/torch_joint_flow.py)、[流过程](src/ringweave/flow/joint_dynamics.py)、[训练](src/ringweave/training/torch_joint_training.py) 及 [搜索](src/ringweave/evolution/joint_search.py)。旧提案仍在 `proposal/`，固定图推理在 `inference/`。内部 `scoring/` 不代替独立评测。

## 从源码检查

从项目根运行。服务器必须先按[项目环境约束](../../README.md#环境与检查)激活指定环境；以下命令只看帮助，不读训练数据、不更新参数：

```sh
python -B methods/ringweave/scripts/train_joint.py --help
python -B methods/ringweave/scripts/train_joint.py sample --help
```

方法包可从本目录构建；在未安装的源码树中，将本目录的 `src` 放在 Python 搜索路径首位。`environment.yml` 是依赖说明，不是服务器现有环境的冻结副本。基础包不强装大型可选依赖，模型需要 PyTorch，CCD 读取需要 Gemmi，部分检查需要 RDKit。

| 入口 | 用途与边界 |
| --- | --- |
| [train_joint.py](scripts/train_joint.py) | `preflight`、`train`、`sample` 共用同一实际入口；默认只预检，不需要复制出多份脚本。 |
| [train_joint.sh](scripts/train_joint.sh) | LYT1 包装器，校验原 Conda 环境，工作目录为工程根。 |
| [inspect_real_data.py](scripts/inspect_real_data.py)、[train_chiral.py](scripts/train_chiral.py)、[inspect_chiral_data.py](scripts/inspect_chiral_data.py) | 既有数据加载与固定图对照，见[读取约定](docs/real-data-loading.md)。 |
| [prepare_joint_data.py](scripts/prepare_joint_data.py)、[train_joint_denovo.py](scripts/train_joint_denovo.py) | 方法专属的[准入审计](docs/joint-denovo-data.md)与[凭据绑定的训练入口](docs/joint-denovo-training.md)，沿用原有预检限制。 |
| [evaluate_joint.py](scripts/evaluate_joint.py) | [方法专属诊断](docs/joint-denovo-evaluation.md)，依赖 RingWeave 的加载与评分，因此不混入通用评测包。 |

参数快照和本次生成文件写到调用方指定的新目录。原训练程序会在同一输出目录保留最佳权重及元数据；要长期保留时按 [权重规则](../../checkpoints/README.md) 登记。已有序列化格式的 `cyclopeptide.*` 标识保持不变，它们不是导入路径，也不代表旧权重已全部复测。

正式训练、测试和外部基线运行均不属于目录迁移。数据准入、划分、执行授权及独立评价分别确认。

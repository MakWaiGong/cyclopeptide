# 公共数据工程

这里放**处理数据的程序**。数据文件放在 [data/](../data/README.md)，模型专属词表、坐标槽、加载器与化学表示放在 [RingWeave 包内](../methods/ringweave/src/ringweave/data/)。本目录不导入任何模型。

| 位置 | 当前状态 |
| --- | --- |
| [src/deduplication/split_audit.py](src/deduplication/split_audit.py) | 已有的组标识重叠审计，接受 `train`、`validation`、`test`，不推断同源、不生成正式划分。 |
| `src/registry/`、`src/schemas/` | 公共登记逻辑和数据契约的预留位置。实际清单归 `data/manifests/`。 |
| `src/download/`、`src/adapters/`、`src/preprocessing/` | 数据获取、格式适配和公共预处理的预留位置，不会自动下载。 |
| `src/quality_control/`、`src/splits/` | 质量控制与划分程序的预留位置，不是冻结的划分文件。 |
| `configs/`、`scripts/`、`tests/` | 放处理规则、构建入口和离线测试；现有审计通过共享 CLI 调用，避免重复实现。 |

从工程根检查入口：`python -B evaluation/scripts/evaluate.py audit-splits --help`。缺失标识与检测到的重叠分开报告；未见字符串交集不证明未见蛋白家族。数据来源和正式测试身份不得因迁移改变。

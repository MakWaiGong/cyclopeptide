# 方法目录

一个独立方法一个目录。**主方法、对照、消融是实验角色，不是目录类别。** [登记表](registry.yaml)以稳定 ID 为键，`directory` 指向本组维护的目录，`repo_id` 指向外部原始实现。实验和历史记录引用 ID，不用目录名替代 ID。

| 方法 ID | 本组实现或适配说明 | 上游目录名 |
| --- | --- | --- |
| `ringweave` | [RingWeave](ringweave/README.md) | 自研，无上游子模块 |
| `rfpeptides` | [RFpeptides](rfpeptides/README.md) | `rfdiffusion` |
| `cp-composer` | [CP-Composer](cp_composer/README.md) | `cp_composer` |
| `dc-flow` | [DC-Flow](dcflow/README.md) | `dcflow` |
| `afcycdesign` | [AfCycDesign](afcycdesign/README.md) | `colabdesign` |
| `ringer` | [RINGER](ringer/README.md) | `ringer` |
| `pepflow-multimodal` | [PepFlow 多模态版](pepflow/README.md) | `pepflow_multimodal` |

RingWeave 独立打包。新方法各自维护 `src/`、`scripts/`、`configs/`、`tests/` 和说明；对应的外部修改单独放 `patches/`，不复制或直接修改[上游工作树](../third_party/README.md)。普通迭代通过 Git、参数和运行 ID 区分，不建立 `final` 或按代际编号的副本。

六个外部方法在这里保留接入说明和预留位置。源码是否就位须单独核验，不能据此认定已复现。历史选型角色、固定版本和阻塞原因见[来源清单](../manifests/baselines.json)，其中另有三项暂缓方案。登记、源码就位、环境核验和真实复现是不同状态。不要创建模拟入口或将未验证的上游环境标成已复现。

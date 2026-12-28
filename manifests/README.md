# 来源登记

这里保存可复核的元信息，不存权重实体、运行数据或凭据。

| 对象 | 权威位置 |
| --- | --- |
| 活动方法 ID 与目录名 | [方法表](../methods/registry.yaml) |
| 外部选型、上游固定版本与阻塞原因 | [历史来源清单](baselines.json)及[源码核验记录](source_checkouts/) |
| 正式权重元信息 | [权重总账](weights.yaml)；实体放 [weights/](../weights/README.md) |
| 运行时环境 | 每次 `runs/<run_id>/environment/`，各方法目录维护依赖说明 |
| 数据来源及划分 | [数据清单](../data/manifests/)和[划分说明](../data/splits/README.md) |

保留固定路径是为了兼容既有来源核验工具，不重复复制清单。方法表中未列入暂缓候选；源码可查不等于已经复现。

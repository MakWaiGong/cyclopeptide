# 数据

`raw/` 为只读原始数据；`processed/` 按数据集和处理版本存派生产物；`targets/` 存靶蛋白结构。数据本体不进 Git，目录标记不代表数据已下载。

`manifests/` 记录来源/版本/访问日期、许可证或访问限制、校验值、处理代码与参数；`splits/` 保存固定实体划分及其构建依据。靶链和界面定义属于 `experiments/<experiment>/configs/targets/`。公共程序在 [data_pipeline/](../data_pipeline/README.md)，方法自有加载器在 [RingWeave](../methods/ringweave/src/ringweave/data/)。

保留历史原件及既有批次的目录名。新数据按以下约定登记，方法目录名见[方法表](../methods/registry.yaml)。

| 相对位置 | 放什么 |
| --- | --- |
| `raw/<source>/<version>/` | 只读原件，同一来源不按方法复制 |
| `processed/common/<dataset>/<version>/` | 可由多个方法共享的派生产品 |
| `processed/methods/<directory>/<dataset>/<version>/` | 只有该方法需要的转换产物，不是转换代码 |
| `references/<resource>/<version>/` | 公共参考资源，保留许可、版本和摘要 |
| `targets/`、`splits/`、`manifests/` | 结构资产、划分身份和来源记录 |

`lab.data.list()` 只列出清单文件名，不能据此判断已下载、可用于训练或可读取真值。保留构建依据和排除原因；测试真值与模型输入分离。历史 `processed/ringweave/` 和 `processed/baselines/` 如有真实内容继续保留，不自动重排。

新克隆不附带历史获取批次或参考资料。已有工作区中可能包含未完成下载、历史审计或候选记录；存在文件不代表完整、可训练或授权通过。以对应批次清单和独立核验为准。

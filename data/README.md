# 数据

`raw/` 为只读原始数据；`processed/` 按数据集和处理版本存派生产物；`targets/` 存靶蛋白结构。数据本体不进 Git，目录标记不代表数据已下载。

`manifests/` 记录来源/版本/访问日期、许可证或访问限制、校验值、处理代码与参数；`splits/` 保存固定实体划分及其构建依据。靶链和界面定义属于 `experiments/<experiment>/configs/targets/`。公共程序在 [data_pipeline/](../data_pipeline/README.md)，方法自有加载器在 [RingWeave](../methods/ringweave/src/ringweave/data/)。

保留历史原件的目录名。新派生数据按 `processed/common/<version>/`、`processed/ringweave/<version>/` 或 `processed/baselines/<method>/<version>/` 区分。保留构建依据和排除原因；测试真值与模型输入分离。

最初的准备阶段未下载或复制训练数据、靶点结构或模型样例。用户随后单独授权获取公开 CCD 组分，用作原始化学参照和候选模板；这不授权将其当作已审核生成模板，也不表示已获取训练数据或模型权重。原始数据留在本地 `raw/`，来源和获取结果记录于 `manifests/`。

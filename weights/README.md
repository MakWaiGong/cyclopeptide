# 正式模型权重

只保存审核后需要长期复用的参数。官方预训练与自研权重都按 `weights/<方法目录>/<版本>/` 管理，区别写入来源记录。目录名由[方法表](../methods/registry.yaml)的 `directory` 决定；例如稳定 ID `cp-composer` 对应 `weights/cp_composer/`。空目录不代表权重已获取。

1. 训练中的中间状态、候选版本和恢复所需的优化器、调度器、随机状态及进度保留在当次[运行目录](../runs/README.md)。已有程序仍按其原始输出格式工作。
2. 审核选取依据、来源许可、模型配置和校验值后再归档。版本目录的 `manifest.json` 至少应含 `method_id`、`version`，并登记实际文件及摘要、来源、代码版本、环境、输入表示版本和来源运行 ID。版本禁止覆盖。
3. [项目权重总账](../manifests/weights.yaml)只记录经审核、可共享的元信息。`lab.weights.list(method='ringweave')` 列出本地声明，检查 ID 与版本名，不反序列化文件，也不代替许可审核或完整性复核。

正式权重和本地清单不进 Git，重要文件单独备份。旧 `checkpoints/pretrained/`、`checkpoints/trained/` 如有内容，先核对来源与在用路径，不要批量搬移或把所有断点视为正式权重。

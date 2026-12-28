> **历史说明，不作为操作入口。** 以下为迁移前的 `checkpoints/README.md`，文内命令与状态仅描述原版本。请使用[现行首页](../../README.md)和[路径映射](moved-paths.tsv)。

# 模型检查点

`pretrained/<method_id>/<version>/` 保存官方第三方权重；`trained/<run_id>/` 保存自训检查点。当前没有已获取权重。

开发期间保留最新断点、验证集最优版本和必要关键节点；重要且重训成本高的产物单独备份。断点续训需同时保存优化器、调度器、随机状态和训练进度等状态。

本目录内容不进 Git（说明与目录标记除外）。来源、精确版本和校验值记入 `manifests/weights.yaml`；暂不接入 Hugging Face，也不自动上传。

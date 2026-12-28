> **历史说明，不作为操作入口。** 以下为迁移前的 `baselines/README.md`，文内命令与状态仅描述原版本。请使用[现行首页](../../README.md)和[路径映射](moved-paths.tsv)。

# 基线适配

每个 `<method_id>/` 保存我们的接入说明、环境定义和后续输入/输出适配；上游源码位于 `third_party/<repo_id>/`。同一仓库多个模型版本通过配置区分，不复制源码。

历史源码评审、固定 commit 和未验证范围见 `manifests/baselines.json`。新一轮[指标索引](../baselines/metrics-v1.md)与[公开误差表复算](../results/offline-v1.md)是独立证据，不把已下载的评测源文件或合成测试当成生成基线已运行。

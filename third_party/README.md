# 第三方源码

上游仓库通过固定 commit 的 Git 子模块保存，保留其原目录结构与许可证。不要把作者源码混入自研包，也不要无记录地修改。

本项目本轮仅获取源码。Git LFS 实体、预训练权重、数据、示例结构和生成产物均不下载；采用记录在 `manifests/baselines.json` 的部分克隆/稀疏检出策略，不递归初始化上游子模块。父仓库的子模块指针记录完整上游 commit，稀疏检出的工作树只是该 commit 的源码视图。

子模块登记为 `update=none`，普通递归初始化默认跳过它们，避免新工作树意外下载资产。必须在主仓库使用 `python3 scripts/fetch_baseline_sources.py <repo_id> ...` 恢复指定源码视图（repo_id见manifest）；工具支持API或Git目录元数据路径，并核对文件大小与blob哈希。不能用全量clone替代此流程。后续需要运行时再按授权获取必要资产。

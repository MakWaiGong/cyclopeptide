# 第三方源码

上游仓库通过固定 commit 的 Git 子模块保存，保留其原目录结构与许可证。不要把作者源码混入自研包，也不要无记录地修改。

## 六库状态与本地复核

2026-12-18：在新的独立工作树，已将旧镜像的文件与上游 Git 树、父仓库 gitlink、[版本清单](../manifests/baselines.json) 逐项比对。六个子模块均已恢复为相对路径关联的稀疏检出。共 557 个源码、配置和文档文件，4,570,500 字节；历史清单列出的 200 个排除路径均未在该工作树落盘。此结论针对验收时的本地副本，不保证另一台机器已取得源码。

| 基线 / 仓库 | 固定版本 | 已核文件 | 文件清单 |
|---|---|---:|---|
| RFpeptides / RFdiffusion | `86507b6538f5` | 113 | [rfdiffusion](../manifests/source_checkouts/rfdiffusion.json) |
| CP-Composer | `e134db6e4a3f` | 100 | [cp_composer](../manifests/source_checkouts/cp_composer.json) |
| DC-Flow | `db79a55d59bb` | 55 | [dcflow](../manifests/source_checkouts/dcflow.json) |
| AfCycDesign / ColabDesign | `8fd167defd1b` | 138 | [colabdesign](../manifests/source_checkouts/colabdesign.json) |
| RINGER | `33c1223563c0` | 45 | [ringer](../manifests/source_checkouts/ringer.json) |
| PepFlow（多模态版） | `16e0d267c2db` | 106 | [pepflow_multimodal](../manifests/source_checkouts/pepflow_multimodal.json) |

从父仓库根目录运行，检查本身不会下载、安装、执行第三方代码或变更检出：

```text
python tools/verification/verify_baseline_sources.py --pins-only
python tools/verification/verify_baseline_sources.py
```

第一行只核对提交、索引、子模块配置和清单，输出 `PIN_ONLY`。第二行同时检查本地子模块 HEAD、文件集合、大小和原始 Git blob 哈希。`VERIFIED` 表示该库源码视图通过；空目录、额外文件、缺件或哈希不一致会报告 `NOT_VERIFIED`，命令以非零状态结束。未用工作树中的内容替代上游固定提交。

**发布边界**：父仓库不内嵌第三方源码。上游部分环境配置含疑似明文认证信息，部分笔记本带历史输出；不要直接使用其中的认证信息或将这些文件另行上传。部分第三方许可正文未包含在稀疏视图中，重新分发前必须另行核对各组件的许可及署名。此处的校验仅说明版本和文件是否对应，不是安全审查或运行验收。

## 历史获取约定

本项目本轮仅获取源码。Git LFS 实体、预训练权重、数据、示例结构和生成产物均不下载；采用记录在 `manifests/baselines.json` 的部分克隆/稀疏检出策略，不递归初始化上游子模块。父仓库的子模块指针记录完整上游 commit，稀疏检出的工作树只是该 commit 的源码视图。

子模块登记为 `update=none`，普通递归初始化默认跳过它们，避免新工作树意外下载资产。必须在主仓库使用 `python3 tools/maintenance/fetch_baseline_sources.py <repo_id> ...` 恢复指定源码视图（repo_id见manifest）；工具支持API或Git目录元数据路径，并核对文件大小与blob哈希。不能用全量clone替代此流程。后续需要运行时再按授权获取必要资产。

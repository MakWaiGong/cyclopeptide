# 首批基线选择与源码准备

## 范围与结论

本轮完成文献/官方代码核查和源码准备，不是模型运行或性能验收。完整证据见 reviews/ 下两组报告与JSON。

| 方法 | 决定 | 本轮获取 |
| --- | --- | --- |
| RFpeptides | 纳入主比较：共同天然残基、头尾单环与指定靶点/界面任务；完整流水线依赖另行准备。 | 固定版本源码 |
| CP-Composer | 纳入主比较：几何约束与后处理成环路线；给定长度和成环条件，不代表自主化学选择。 | 固定版本源码 |
| DC-Flow | 纳入主比较：固定长度/拓扑的流匹配；direct与predictor-assisted分开计预算，共折叠仅HT。 | 固定版本源码 |
| AfCycDesign（原版 ColabDesign 实现） | 补充/共享依赖：原论文binder依赖已知motif移植；不与无motif主任务混排。 | 固定版本源码 |
| RINGER | 固定图构象子任务：限已核实4–6mer共享化学空间，不进入靶点导向主排行榜。 | 固定版本源码 |
| PepFlow — target-conditioned multi-modal (Li et al., ICML 2024) | 仅线性/多模态源码参考；重复参数与划分冲突未解除，不进入首批可执行主基线。 | 固定版本源码 |
| CpSDE | 暂缓：未确认官方源码、许可证和权重入口；不猜仓库或替代实现。 | 暂缓 |
| CycleDesigner | 暂缓：无源码LICENSE，精确论文至实现归属链待补齐；不以公开可浏览等同复用许可。 | 暂缓 |
| HFGuidedDesign | 暂缓：不接受用户指定hotspot/口袋，且LICENSE与requirements.txt缺项；不作为等输入指定界面主基线。 | 暂缓 |

## 比较协议边界

- 主比较聚焦 RFpeptides、CP-Composer、DC-Flow 的共同天然残基/头尾单环、给定靶点区域和长度条件；具体靶点、长度、数据和预算仍需在运行前冻结。
- 原版 AfCycDesign 论文确含 MDM2/Keap1 binder，但使用已知 motif 移植与外部再设计；既不误称无binder，也不把额外先验混入无先验共同任务。
- RINGER仅用于固定图构象子任务；PepFlow仅作线性/多模态辅助，不默认具有环肽支持。
- DC-Flow direct与guided/refine/cascade分别登记；最终候选数量相同不代表总计算预算相同，需包含全部预测器、生成、筛选、后处理和失败成本。
- 给定成环图/长度/几何约束与自主图提案分开；不把任意非天然残基/连接子/环数生成作为上述方法已有能力。

## 已发现问题的处理

- PepFlow重复CLI参数与论文/README划分口径冲突：执行blocked，源码只读保留；不在本轮修上游，不列首批可执行主基线。
- CP-Composer示例路径不一致、私有路径与后处理结构资产：写入对应README的运行前条件；本轮不运行或静默替换。
- CycleDesigner许可与归属链、HFGuidedDesign许可/打包及指定界面条件、CpSDE官方实现：暂缓获取，解除条件见评审。
- 所有普通Git内嵌权重、结构数据、图像与其他非源码资产均排除；未确认的权重许可保留unknown，不从代码许可外推。

## 固定版本获取方式

机器清单：`manifests/baselines.json`。在仓库根运行源码专用工具（只对已登记repo_id操作）：

```bash
python3 tools/maintenance/fetch_baseline_sources.py rfdiffusion colabdesign cp_composer dcflow ringer pepflow_multimodal
```

工具先读取完整目录元数据，限制单文件2MiB/单仓库50MiB；优先使用GitHub tree API，403时改用Git协议的blobless目录树加源码HTTP HEAD大小，并缓存已核大小。可设置 `CYCLOPEPTIDE_SOURCE_METADATA=git` 显式选择该路径；头部查询每个文件最多2次，不获取资产正文。验证Git服务支持filter后，blobless fetch固定commit，稀疏检出允许的源码/配置/文档，禁用LFS smudge、不递归依赖。逐文件核验Git blob SHA并确认本地对象中不存在未选择的blob；审计清单写入 `manifests/source_checkouts/`。
子模块默认 `update=none`，防止普通递归初始化下载上游资产。必须使用上述工具恢复源码视图，不用全量clone替代。本轮不获取模型权重、数据、结构示例或外部运行依赖。

## 发布状态（历史）

> 下文仅描述首次获取时的状态。后续基线提交 [5eaaca9](https://github.com/MakWaiGong/cyclopeptide/commit/5eaaca9c64e582327ba29774ad7a82f3448f5d1e) 已发布；当前工作树是否包含源码，请按[离线核验说明](../../third_party/README.md)检查。

目录骨架提交：`fe7811a76028ff39db171d2e23552e21525356a2`。服务器与本机HTTPS写入凭据不可用；SSH严格校验下无已信任主机键，未修改信任记录。GitHub推送尚未完成，需已有账户登录恢复后补推；不把本地commit当远端交付。

最终获取与对象级验收结果见 `acquisition_verdict.md`。必要.gitignore元数据明确登记；逐文件大小与哈希均在取回后复核。

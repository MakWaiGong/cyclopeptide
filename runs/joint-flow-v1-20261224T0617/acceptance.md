# 联合流 V1 工程验收 — 2026-12-24

## 结论

已实现独立的图身份/闭环 token 与重原子坐标联合模型、全槽 FM+离散端点训练、逐事件耦合采样、固定子代图坐标修复、默认预检 CLI 和搜索适配。不是仅修改文档，也不是先生成完整图再跑旧坐标模型。

**工程验收通过；真实训练、化学/几何生成有效性与算法效果尚未验收。** 旧坐标流 CLI 和速度模型摘要未改变，其他已有源码未整树同步。

## 冻结执行证据

目标环境为远端 `/data_yutian/mwj/cyclopeptide`，既有 Conda 环境 `/data/L202500335/miniconda3/envs/cyclopeptide`。实际数值运行使用 CPU、Python 3.10.22、PyTorch 2.14.1+cu130。CUDA 可见不等于 GPU 测试通过。

| 验证项 | 实际结果 | 证据 |
| --- | --- | --- |
| 最终同版本联合路径组合测试 | 184/184 PASS，0 skip，19.400 s | `evidence/final-joint-tests-v2.log` |
| 旧入口/训练契约/搜索回归 | 44/44 PASS，0 skip，15.282 s | `evidence/baseline-regression.log` |
| shell 入口 | `bash -n` 及实际 Conda `--help` 通过 | `evidence/cli-shell-help.log` |
| 真实 CCD 全目录编译 | 20 模板、每残基 187 个模板限定槽 | `evidence/real-ccd-catalog-v1.log` |
| 生产 CLI + 全 20 模板合成预检 | train/val 各 1 个合成记录，0 optimizer steps；参数、RNG、线程和模式保留 | `evidence/production-preflight.json` |
| 最终远端源码/测试冻结 | 17 文件 SHA256 清单 | `evidence/final-source-v2.sha256` |
| 旧关键文件保留 | 两文件摘要与改造前一致 | `evidence/baseline-final.sha256` |

184 项细分：catalog 22，loading 26，model 25，dynamics 27，trainer 22，真实模块端到端合成组合 5，CLI 23，search 34。组合命令：

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src:tests
python -B -m unittest test_joint_catalog test_joint_loading test_torch_joint_flow test_joint_dynamics test_torch_joint_training test_joint_end_to_end test_train_joint_entry test_joint_search -v
```

上述运行包含合成单步 SGD、真实模块 checkpoint 往返与实际 sampler，而非全由 mock 替代。部分单元使用协议替身；真实组件组合单独验证。合成数据的优化不属于正式真实数据训练。

生产预检样本由 CCD 理想模板平移生成，只测试接口和监督一致性；**不是观测到的环肽复合物，也不保证两残基环的几何合理性**。两残基仅是低成本工程 fixture，不是推荐长度。该预检确认坐标与离散目标共享主干梯度范数分别为 5.9795346、0.08901335；此数值不是预测质量指标。不存在的 test 文件未被读取。

## 独立复审与已修复问题

- 核心数学复审确认：同 t 的吸收 MASK 路径、全 3K 坐标均方误差、固定 token 数归一化 masked CE、独立 ghost/prior、当前状态双向条件及事件左极限重新前向，与既定契约一致。
- 通用 JSON/直接 record 入口补强：独立 catalog 手性/退化重验、Å 与共同 frame 声明、record/manifest split 对齐、完整目标词表绑定。
- 搜索补强：初始评分独立必填预算、全批先验检查、实际评估计数；只将 `InvalidJointEndpoint` 作为生成无效，模型/配置/数值错误传播。
- 本地与远端旧模块不同：首次最终组合运行因远端没有 `candidate_identity` 导入失败。移除非必要旧私有模块依赖，以已有完整 snapshot 构成独立 v2 身份序列化，并增加隔离导入及 Unicode 反例；最终 184 项通过。没有为此复制旧大模块或覆盖其他源码。
- 模型/CLI/搜索各复审均针对最终冻结版本；Windows 独立复审中跳过的 symlink 用例已在最终 Linux CLI 23 项测试中通过。

中间失败记录保留：首次 trainer 测试使用不符合 exact catalog 契约的旧测试替身，已改真实编译目录后重跑；一个 SSH 命令因引用问题未进入测试，修正后运行；导入失败的旧组合日志不计为通过。没有把旧版本通过数累加到最终 184 项。

## 文档及版本保护

远端原有 algorithm/design-direction 与本地镜像原文并不相同。最终以远端改造前正文为基础只添加本轮优先说明，原文仍完整保留；本地此前版本另存 `local-docs-before-reconciliation/`，远端原文备份为 `original-docs/`。不以整个 git 工作树的既有差异冒充本轮变更。旧固定图算法保留为历史对照，不再称为新全局主模型。

## 明确未完成/未证明

- 未对真实 HT/SS 复合物做新联合流全量数据准入；没有从旧 Pep/CPC 数量推导可训练样本量。
- 正式真实数据 optimizer steps 为 0；未提交可用的已训练联合模型，没有生物效果或性能提升结论。
- 尚未独立验证真实生成物的宏环几何、完整立体化学/质子化、全靶点碰撞或结合能力；解码合法只能标为 `decoded-unvalidated`。
- 搜索要求调用方明确提供化学/碰撞/代理评分器及图编辑；旧完整供体形状、提示、原子谱系不会自动转换。必须显式进行 child graph/slot 映射。
- 当前 repair 训练使用带噪 canonical atom prefix，属于有限工程模拟，不声称覆盖真实交叉分布。
- 逐 attempt 模型调用预算、初始评分预算与后代搜索预算分开；未实现统一全局算力硬限额。
- 目标 vocab/frame/split/source 声明可检测矛盾，但不认证真实来源或独立性。CPU staging 预算不是进程/GPU 峰值内存上限。

使用说明：`docs/joint-flow-training.md`；数学与化学契约：`docs/joint-flow-v1.md`。

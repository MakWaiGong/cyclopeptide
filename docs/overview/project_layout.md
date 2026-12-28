# 项目地图 · Cyclopeptide

**一个根目录，三类本地资产。** `data/` 存数据，`weights/` 存正式权重，`runs/` 存逐次运行记录。方法按名字创建，不按代际编号，也不相互导入源码。

```text
cyclopeptide/
├── cyclopeptide.py、api/               # from cyclopeptide import lab，查询与运行登记
├── methods/registry.yaml               # 稳定 ID → 方法目录与来源；实验决定角色
├── methods/ringweave/                 # 唯一自研方法，独立开发、测试和打包
│   ├── src/ringweave/                 # Python 包名 ringweave
│   │   ├── data/                      # 把输入变成方法内部记录，不存结构文件
│   │   ├── chemistry/                 # 方法依赖的化学表示和检查
│   │   ├── models/                    # 联合模型网络
│   │   ├── flow/                      # 流过程、条件与既有固定图组件
│   │   ├── proposal/                  # 历史提案组件，保留作对照
│   │   ├── training/                  # 联合流训练实现
│   │   ├── inference/                 # 固定图推理，联合采样见 flow
│   │   ├── evolution/                 # 本方法的搜索与谱系
│   │   ├── scoring/                   # 搜索代理分；不能充当独立评测真值
│   │   └── utils/                     # 仅限本方法的数值及文本工具
│   ├── scripts/                       # 预检、训练、采样与对照入口
│   ├── configs/                       # model、training、generation、search
│   ├── tests/                         # unit、integration；跨模块夹具归项目测试
│   ├── docs/                          # 本方法的原理、实现与操作说明
│   ├── pyproject.toml                 # 独立构建定义
│   └── environment.yml                # 可选依赖环境说明，非远端冻结环境
├── third_party/<repo>/                # 上游源码原貌；父仓库只登记子模块指针
├── methods/<外部方法目录>/             # 本组的接入说明；适配代码、配置和补丁各自管理
├── data_pipeline/                     # 生产或检查共享数据的程序，不放数据本体
│   ├── src/                           # 已有组标识审计；其余阶段按实际需要补充
│   └── scripts/、configs/、tests/       # 构建入口、规则与核查
├── data/                              # 数据资产及身份记录
│   ├── raw/<source>/                  # 只读原件。历史批次不因新约定重排
│   ├── processed/common/              # 多方法共享的派生产品
│   ├── processed/methods/<directory>/ # 方法专属转换产物
│   ├── references/                    # 参考资源及版本
│   ├── targets/                       # 独立的靶点输入结构，不放模型代码
│   ├── splits/                        # 冻结成员身份与排除依据，不复制原始结构
│   └── manifests/                     # 来源、许可、校验值、处理版本
├── benchmarks/                        # 任务与提交要求；合成示例不是正式任务
├── evaluation/                        # 与方法无关的独立数值评测
│   ├── src/                           # metrics、validators、aggregation、reporting
│   ├── protocols/                     # 口径说明与合成输入示例
│   └── scripts/、tests/                # 评测入口及相应验证
├── experiments/<question>/            # 事前方案、参数覆盖与调度；不存日志和成绩
├── weights/<directory>/<version>/     # 审核后归档的权重及本地版本声明
├── runs/<run_id>/                     # 运行清单、实际配置、断点、提交与结果
├── analysis/                          # 读运行结果做统计、图表与探索性分析
├── docs/                              # 项目导读、决策、会议、数据说明、文献与结论
├── tools/                             # 环境、完整性验证和工程维护
├── tests/integration/                 # 公共接口与跨模块约定，方法测试留在各自目录
├── assets/readme/                     # 首页展示图件，不存原始数据
└── manifests/                         # 外部代码和权重的版本来源，不存数据成员
```

## 两个交接示例

- **给同学一份数据**：传来源清单、数据版本、划分及核验记录。文件只放 `data/`。对方不需要从某次训练目录里反推样本是谁，也不需要复制原始数据。
- **给同学一次结果**：传实验名称、运行 ID、实际配置、输入身份、候选或台账和状态。正式评价另起运行，引用输入运行 ID。分析脚本读评价产物，确认后的图表和结论回指原记录。

## 迁移兼容

| 旧入口 | 现在的位置 |
| --- | --- |
| `baselines/` | 适配说明和补丁并入 `methods/`。`cp-composer` → `cp_composer/`、`dc-flow` → `dcflow/`、`pepflow-multimodal` → `pepflow/`，另三项同名；[方法 ID](../../methods/registry.yaml)均保留 |
| `checkpoints/pretrained/`、`checkpoints/trained/` | 新正式权重归 `weights/<directory>/<version>/`，中间断点留在当次 `runs/<run_id>/checkpoints/`，不自动接纳旧文件 |
| `runs/<stage>/<experiment>/<method>/<run_id>/` | 新运行按 ID 单层放置，阶段、方法和上游 ID 记在清单；旧批次不搬、不改名 |
| `data/processed/ringweave/`、`data/processed/baselines/` | 新专属产物用 `data/processed/methods/<directory>/<dataset>/<version>/`；历史原件保留 |
| 公共处理程序 | `data_pipeline/src/` 的 `adapters`、`preprocessing`、`quality_control`、`splits` 是预留位；划分审计见 `deduplication/` |
| 绘图与跨模块分析 | `analysis/visualization/` 保存绘图程序，`analysis/bridges/` 保存跨包诊断，历史结果按原路径保留 |
| `src/cyclopeptide/` 中模型组件 | `methods/ringweave/src/ringweave/`，导入名为 `ringweave` |
| `src/cyclopeptide/evaluation/` | `evaluation/src/`；划分诊断在 `data_pipeline/src/deduplication/`，依赖方法内部类型的 `joint_denovo.py` 在 `methods/ringweave/src/ringweave/scoring/` |
| 原 `cycle-eval` | 根包保留该命令，包含目录 API、数值评测和公共划分检查；RingWeave 单独打包 |
| 旧根 `scripts/`、`configs/`、`tests/` | 方法脚本、参数和单元测试归各方法。新根 `tests/` 只做跨模块检查；见[入口](entrypoints.md)和[配置](configuration.md) |
| 过去单数 `run/` 和根目录临时交付 | 旧 `run/` 如有内容保留原文，禁止新写；旧报告引用按当时路径解释 |
| 旧 `runs/<历史批次>/`、冻结证据 | 维持原路径和原字节，不把审查副本当作当前实现 |

[逐文件迁移表](moved-paths.tsv)记录迁移前工作区的原入口、当前路径和迁移类型，不是相对上一版 Git 提交的差异表。迁移保留业务算法和历史协议的原始含义。跨域的固定参考系诊断保留在 `analysis/bridges/`，不让独立评测反向导入方法。旧实验清单和序列化标识不改写。

**跨机器切换与回退**：先停止涉及路径的写入，核对工作树、清单和备份。旧目录如有真实数据、权重或未提交代码，先逐项核对，不使用整树同步。回退时在独立工作树检出原版本，按原清单核对文件；新产生的运行和资产保留原位，不用旧版本覆盖。当前目录约定不证明其他服务器已同步。

Git 保存可发布的代码、配置、协议、文档、清单及划分。实际数据、权重、运行目录、缓存、凭据不提交，要单独备份。新克隆中，被忽略的空资产子目录按需建立；目录标记不代表有可用数据或可执行功能。第三方上游同一仓库只维护一份，不递归初始化，不把版本指针当成已安装的基线。

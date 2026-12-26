# 项目地图 · RingWeave

**一套环肽工程，当前只有一个自研方法。** 新研究路线按名字创建，目录不编号。小改动用 Git 和配置追踪，不复制整个项目。方法间不导入对方工作树。

```text
cyclopeptide/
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
│   ├── tests/                         # unit、integration、fixtures
│   ├── docs/                          # 本方法的原理、实现与操作说明
│   ├── pyproject.toml                 # 独立构建定义
│   └── environment.yml                # 可选依赖环境说明，非远端冻结环境
├── third_party/<repo>/                # 上游源码原貌；父仓库只登记子模块指针
├── baselines/<method>/                # 本组的接入说明；适配代码、配置和补丁各自管理
├── data_pipeline/                     # 生产或检查共享数据的程序，不放数据本体
│   ├── src/                           # 已有组标识审计；其余阶段按实际需要补充
│   └── scripts/、configs/、tests/       # 构建入口、规则与核查
├── data/                              # 数据资产及身份记录
│   ├── raw/<source>/                  # 只读原件。历史批次不因新约定重排
│   ├── processed/<use>/<version>/     # common、ringweave、baselines 下的派生数据
│   ├── targets/                       # 独立的靶点输入结构，不放模型代码
│   ├── splits/                        # 冻结成员身份与排除依据，不复制原始结构
│   └── manifests/                     # 来源、许可、校验值、处理版本
├── evaluation/                        # 与方法无关的独立数值评测
│   ├── src/                           # metrics、validators、aggregation、reporting
│   ├── protocols/                     # 口径说明与合成输入示例
│   └── scripts/、tests/                # 评测入口及相应验证
├── experiments/<question>/            # 事前方案、参数覆盖与调度；不存日志和成绩
├── checkpoints/                       # pretrained/<method>/<version>；trained/ringweave/<run_id>
├── runs/<stage>/                      # data、training、generation、evaluation、audits
├── analysis/                          # 读运行结果做统计、图表与探索性分析
├── docs/                              # 项目导读、决策、会议、数据说明、文献与结论
├── tools/                             # 环境、完整性验证和工程维护
└── manifests/                         # 外部代码和权重的版本来源，不存数据成员
```

## 两个交接示例

- **给同学一份数据**：传来源清单、数据版本、划分及核验记录。文件只放 `data/`。对方不需要从某次训练目录里反推样本是谁，也不需要复制原始数据。
- **给同学一次结果**：传实验名称、运行 ID、实际配置、输入身份、候选或台账和状态。正式评价另起运行，引用输入运行 ID。分析脚本读评价产物，确认后的图表和结论回指原记录。

## 迁移兼容

| 旧入口 | 现在的位置 |
| --- | --- |
| `src/cyclopeptide/` 中模型组件 | `methods/ringweave/src/ringweave/`，导入名为 `ringweave` |
| `src/cyclopeptide/evaluation/` | `evaluation/src/`；划分诊断在 `data_pipeline/src/deduplication/`，依赖方法内部类型的 `joint_denovo.py` 在 `methods/ringweave/src/ringweave/scoring/` |
| 原 `cycle-eval` | 根 `pyproject.toml` 仅打包数值评测和公共划分检查；`methods/ringweave/pyproject.toml` 独立打包模型 |
| 根 `scripts/`、`configs/`、`tests/` | 各归其主，见[入口](entrypoints.md)和[配置](configuration.md) |
| 过去单数 `run/` 和根目录临时交付 | `runs/audits/legacy/`、`runs/evaluation/legacy/`，保存历史原文；旧报告引用按当时路径解释 |
| 旧 `runs/<历史批次>/`、冻结证据 | 维持原路径和原字节，不把审查副本当作当前实现 |

Git 保存可发布的代码、配置、协议、文档、清单及划分。实际数据、权重、运行目录、缓存、凭据不提交，要单独备份。新克隆中，被忽略的空资产子目录按需建立；目录标记不代表有可用数据或可执行功能。第三方上游同一仓库只维护一份，不递归初始化，不把版本指针当成已安装的基线。

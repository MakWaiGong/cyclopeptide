# 独立评测入口：任务、提交与回放

**此处 `python evaluation/scripts/evaluate.py compare` 使用独立的诊断实现，不构成正式评测准入。** GitHub 原有 `evaluation.src.aggregation.comparison` API 仍仅支持合成证据；CLI 和 `evaluation.src.aggregation.diagnostic_comparison` 另行处理诊断声明，不应混称为原 API 的正式准入。`observed` 的 `task-id`、`batch-id`、`compare` 均须显式加 `--diagnostic-observed`，比较时还须提供独立保存的 `--batch-id`。方法名没有特权，外部方法、自研版本和消融共用诊断契约。一个任务对应一个输入条件、一个预算和一个主要终点。评测器不依赖训练代码、权重或 GPU，不执行模型、不读取分子或坐标，也不自行给候选排序。`events` 使用提交中声明的尝试槽编号，`first_K` 依赖其顺序，但评测器不认证顺序来源或冻结时序。文献表见[按基准分列的参照](../../docs/benchmark-targets.md)，其中 CREMP 后处理的更正见[准入核查](../../docs/results/cremp-readiness-20261219.md)。

## 先跑通一个例子

服务器每个会话和每份作业脚本先激活以下环境。使用仓库入口，不依赖先前安装的旧 wheel。比较和重放默认不联网；项目根目录下执行，输出目录不得已存在。

```bash
source /data/L202500335/miniconda3/etc/profile.d/conda.sh
conda activate cyclopeptide
test "$CONDA_PREFIX" = /data/L202500335/miniconda3/envs/cyclopeptide || exit 1
cd /data_yutian/mwj/cyclopeptide || exit 1

python evaluation/scripts/evaluate.py task-id --task evaluation/protocols/examples/comparison.example.json
python evaluation/scripts/evaluate.py compare \
  --task evaluation/protocols/examples/comparison.example.json \
  --task-id 5277079c6a03817bd8e487d31dbcdee4b7c4bf16adc1dc146415de9cdbb88b36 \
  --submission evaluation/tests/fixtures/compare-A.json --submission evaluation/tests/fixtures/compare-B.json \
  --baseline A --out runs/compare-demo
```

这个[合成任务](examples/comparison.example.json)使用[方法 A](../tests/fixtures/compare-A.json)与[方法 B](../tests/fixtures/compare-B.json)各自的提交。两者全分母联合率均为 1/4，但仅在完成者中计算时分别为 1/3 和 1。不能由后两个数字判断谁更强。合成数据中的运行和配置指纹是演示字符串的摘要，不是模型权重。

## 三个校验点

1. **事前冻结任务。** `task-id --task TASK` 验证并输出规范化 SHA-256。评测方另行保管，检查后传入 `--task-id`。该指纹不含方法名单，但绑定有序匿名案例、声明的划分与参考摘要、指标版本、选择及输入策略标签、预算、证据类型及主指标；它不读取或认证外部输入原件。样本名称相同不代表参考和输入相同。不同分层、样本预算、原始与额外处理、首位与事后最佳分别冻结。
2. **封存提交。** 各方法独立交一个提交；由独立保管方运行 `batch-id`，参数与 `compare` 相同但不带 `--out`、`--truth` 或 `--batch-id`。此步核对任务绑定、声明的方法名唯一性及参照存在，并计算字节摘要，不认证提交者或方法真实身份，也不计分。`prediction` 的预测提交应在读取数值真值前封存；对 `errors`、`ensemble` 等已测量结果，数值可能已经使用参考信息，封存这些数值不能证明候选在第一次参考计分前已锁定。此类任务应由独立保管方先封存候选结构、顺序及计划槽位，再由评测方按冻结的参考和计分器产生并封存测量台账，另行记录两次封存的关联。当前 CLI 只封存数值提交，不实现这一结构级流程。`observed` 必须提供另行保存的 `--batch-id`，它绑定任务文件、各提交原字节与参照方法，提交顺序无关。换模型、版本、参照或原文件内容要登记新批次；加方法不改旧提交。不要用待验目录即时算出的摘要充当信任来源。
3. **独立计分与复核。** `compare` 校验全部行并计算。配对主指标为本方法减参照。输出终端的 `result_sha256` 另行保存。复核时重用完全相同输入，将 `--out DIR` 换成 `--verify-out DIR --sha256 TRUSTED_DIGEST`；重新计算，逐字节核对四个产物，不写原目录。重放需相同源文件、输入字节与兼容运行时。输入造假、真值提前暴露或手工篡改后重新签发摘要不可能只靠哈希排除，必须独立管理。

以上 `batch-id` 校验属于 CLI 工作流，直接调用 Python `diagnostic_comparison.compare` 不执行可信批次校验。提交中的 `run_sha256` 和 `config_sha256` 只检查格式，不将摘要与 `rows` 绑定；`evidence='observed'` 本身也只是未认证的声明。诊断使用 CLI、独立保存的可信批次摘要，并由调用方负责输入来源核查；批次摘要本身不证明内容真实或允许正式评测。

## 哪些是独立计分，哪些只是汇总？

| kind | 任务增加字段 | 每条成功记录 | 可指定的 primary |
|---|---|---|---|
| `prediction` | `metric` 为 `absolute_error` 或 `squared_error`，`unit` 为误差单位，`below` 为阈值映射 | 只能给 `prediction` 数值，不得带标签或自评分；另由评测方给 `--truth` | `mean`（MAE 或 MSE）、`median`、`below_标签` |
| `events` | `attempts`、`gates`（1–32 个不同检查名）、`k` | `attempt` 及独立测量得到的 `checks` 布尔映射 | `joint_all`、`first_K`、`random_K`，K 换成实际数字 |
| `errors` | `metric`、`unit`、`below` | 已算好的非负 `value` | `mean`、`median`、`below_标签` |
| `scalar` | `metric`、`unit`、`direction=higher/lower` | 已测得的有限有符号 `value` | `mean`、`median` |
| `ensemble` | `metric`、`unit`、`threshold`、`sizes`（按案例顺序的 `[参考数,观测数]` 列表） | 已算好的非负 `distances` 矩阵 | `cov_r`、`cov_p`、`mat_r`、`mat_p` |

**`cycle-task/v2` 的 `ensemble` 当前适用范围：** 每个案例的两维 `sizes` 在任务中共同冻结，所有方法的成功矩阵必须严格符合该案例的同一尺寸；两个维度都须大于零。预算 `count` 对所有案例统一，且观测列数不能大于它；该入口没有逐尝试槽、重构或过滤状态记录，也不能用零列矩阵表示零个有效构象。因此它不能直接表达同一尝试预算下各方法有效构象数不同、或每例预算按参考数变化的集合评测。不要为绕过检查而事后裁剪、补列或将部分有效案例整例丢弃并称为同一协议。各步骤、零有效的统计分母及缺失值口径须在新的评测协议中事先明确，再实现和验证；本入口只汇总提交的距离矩阵，不读取结构或认证其来源。

不同列数、无结果和逐对数值对账可另用 [集合测量诊断](ensemble-ledger.md)。它读取现成距离，不是结构计分器，也不是 `compare` 的替代协议。

只有 `prediction` 从匿名标量预测与分离的数值真值重新计分。结果中的兼容字段 `scoring='independent_numeric_truth'` 仅表示数值真值单独提供并核对声明的摘要，不证明其来源独立、实际隔离或提交时序；CLI 也不能证明这些条件。真值封套示例：`{"schema":"cycle-truth/v2","values":{"case1":753,"case2":-7}}`。`truth-id --truth FILE` 给出规范化摘要，填入任务 `reference_sha256`；评测时核对摘要及完整案例集合。真值由评测方保管，不是模型输入，提交文件不得包含它。`truth-id` 只计算摘要，不替代计分时的完整真值校验。低熵真值不适合公开哈希，要限制任务材料访问。文件权限与模型运行隔离由部署方负责。

其余四种类型只汇总**声明为已独立测量**的匿名结果，报告标为 `measured_inputs`；测量的独立性须由外部核验，代码不作认证。不能用模型自报的布尔值或误差代替独立测量。此入口不从原始分子做结构对齐、有效性判断或物理打分，也不代表已经复现各论文完整流程。论文汇总或事后推断的逐例数据不得作为 `observed`。

## 记录格式与统计约定

- 共用字段参照示例。`evidence=synthetic|observed`；`published` 的 CLI 计分仅由内置回放执行，`task-id` 和 `batch-id` 虽可为该标签计算指纹，但不表示普通 `compare` 接收它，也不验证文献数据来源。每个 `case` 必须是一个独立推断单位，不能把同一实体的重复观测或随机种子拆成独立案例。`split_sha256` 和 `reference_sha256` 来自独立核查的划分与参考。除 `prediction` 真值和内置回放外，程序不读取这些外部原件。`budget` 指定 `count`、`unit` 与每例计费秒上限 `seconds_per_case`（不用上限时为 `null`）。各方法每例耗时求和超过上限拒收；不从错误台账推断实际算力。
- 提交包含 `schema=cycle-submission/v2`、`task_id`、`method`、`version`、`exposure=audited|overlap|unknown`、`run_sha256`、`config_sha256`、`weights_sha256`（没有权重可为 `null`）、`rows`。摘要为 64 位小写十六进制。`audited` 是声明不是认证。重叠或未知结果不得用作独立泛化证据。每批至少两个不同方法，参照必须在批中。行内不再放方法名。
- 每行含 `case`、`status`、`elapsed_s` 和上表要求的字段，`events` 的 `attempt` 从 1 起。`ok` 只表示完成计量。`invalid`、`no_output`、`timeout`、`error` 保留槽位与耗时，测量字段显式填 `null`。不能漏行、重行、加未计划字段、改变矩阵大小、传非有限数；拒收时不生成有效成绩。原始行和匿名案例名不进入汇总输出。
- `joint_all` 要求同一条全部达标，分母是全部计划尝试。事件按槽计分：每个失败槽记作未达标，再按各指标聚合；部分失败的案例仍可因其他尝试达标。`first_K` 使用原顺序前 K，`random_K` 是无放回抽 K 次至少达标一次的概率，并非同一量。`below` 可用 `{}`，阈值采用严格小于，失败算未达标；`rate_observed` 另列有值分母。矩阵覆盖按 ≤ 判断。连续误差缺失不补零，分别提供各自有值集、全方法共同集和与参照的两两交集。
- 报告区分**统计分母**与**测量覆盖**：事件和 `below` 阈值指标将失败按协议计为零，统计案例数不等于实际完成数；ensemble 的 `cov_*` 只在成功测量的案例上统计。JSON 的 `endpoints.<终点>.methods.<方法>.coverage` 是该终点可统计案例数除以计划案例数，不是实际测量覆盖；事件或 `below` 指标全部失败时仍可为 1。`measurement_coverage` 和 CSV 的 `fully_measured_cases`、`all_methods_fully_measured_cases`、`paired_fully_measured_cases` 只把该案例全部计划槽状态为 `ok` 计作完整；多尝试事件即使部分槽已完成也不计入完整数。它们不改变全计划分母指标或配对差。若双方全部槽完成的配对数为零但统计配对数非零，报告警告差值和区间只反映失败计零的操作性终点，不能作为已测效果等同的证据；这包括两方法有部分完成但没有完整配对的情况。旧 CSV 列 `observed_n`、`common_n`、`paired_n` 的历史数值保持不变，新增 `statistical_*` 和 `denominator_semantics` 说明其统计含义；严格依赖旧列数的外部程序需要适配。
- 仅主指标计算案例配对差和 4,000 次固定种子重采样的 95% 百分位区间。`estimate` 的中位数模式为两个中位数之差，不是差的中位数。无配对则为空，单例不报区间，未校正多重比较。比例为 0–1。越小越好的量差为负才有利；越大越好则为正才有利。区间跨零、覆盖不等、样本依赖或训练暴露不明时不宣称稳定领先。无总排名。

## 分组核查 A–H（公开数据，不是模型实测）

在上述项目环境和仓库根目录下执行。`benchmark list` 只列支持的协议与所需补表；它不检查本机有没有这些数据。`benchmark` 不联网、不加载模型、不读取三维结构，也不接受自报成绩。需要比较外部提交时使用前述独立的诊断入口，而不是修改公开表。

```bash
python evaluation/scripts/evaluate.py benchmark list
python evaluation/scripts/evaluate.py benchmark A
python evaluation/scripts/evaluate.py benchmark F G H --out runs/public-fgh
python evaluation/scripts/evaluate.py benchmark all --out runs/public-all
# TRUSTED_DIGEST 为首次输出后独立保存的 result_sha256；不要从待验目录重新生成。
python evaluation/scripts/evaluate.py benchmark all --verify-out runs/public-all --sha256 "$TRUSTED_DIGEST"
```

组名 A–H 不区分大小写；多组按注册顺序输出。重复组、未知组，以及把 `list`、`all` 与其他组混用均拒绝。`--root` 指定输入根目录，`--out` 必须为新目录，不能放在数据目录内。不指定 `--out` 时只向标准输出打印 JSON。

| 组别 | 读取的证据和能力 | 不能由此认定 |
| --- | --- | --- |
| A、B、C | 冻结的目标表和论文汇总清单；核对比例、转录和分层。B1、B2 分列 | 逐例联合达标或不同论文之间的共同排名 |
| D、E | 冻结的目标表；检查必要不等式、比例顺序和舍入相容性 | 已从构象或复合物独立计分 |
| F | `hf24` 与 `hf25` 两份补表，复核 15 项；F1、F2 共用 63 个标识，分列 | 126 个独立案例或同一选择规则 |
| G | `cabs` 补表，复核 15 项；S11、S12、排除重叠标记的 S12 单列 | 未标记意味着已经排除训练重叠 |
| H | `tao` 补表，复核 MODPEP2.0 三项；其他方法九项只摘录 | 事后最佳是首选结果或不同预算代表不同模型 |

全组共 10 个协议、37 个协议内指标、175 个方法与指标单元格。输入[公开分表快照](../../docs/results/public-benchmarks-20261219.csv)来自历史 `runs/benchmark-comparison-20261219/comparison.csv`（原始 SHA-256 为 `4e99dd21ce37e216436b266f7f965306741572e90160779683f188d7f3469506`），只将 CRLF 规范为 LF，保留 UTF-8 BOM。规范化摘要在代码中固定，历史语义及来源见[逐组对照表](../../docs/results/benchmark-comparison-20261219.md)与 [CREMP 更正](../../docs/results/cremp-readiness-20261219.md)。所有组都读取该快照，F–H 只另外打开所选组的补表与对应清单。F/G 需要 `python-docx`，H 需要 `openpyxl`，不自动下载或修补输入。原补表使用条件与既有协议相同。

每个所选组单独生成 CSV；另有 `coverage.csv`、`report.md`、`metrics.csv`、`result.json`。`snapshot`/`display` 是历史数值及显示精度；`aggregate` 是汇总摘录，`not_reported` 是原表未列，`unavailable` 是当前补表不可核验。只有 `rechecked` 行填写 `recomputed`，按协议、指标、方法逐项匹配，绝对误差不超过 1e-12。分母是单元格数，不是样本量。自研列保持空值。完整复核需要目录文件集合、摘要与报告字节都一致。

缺失或损坏的补表会产生 `incomplete` 和退出码 2，即使其他组成功也不会补零；关键快照被改写、复算数值冲突等错误则拒绝发布。退出码 0 只代表本次公开证据核查成功。旧 `evidence` 仍返回原版结果结构；包含源码指纹的历史 CLI 产物仍须在相同版本下复核。

## 公开回放和产物

```bash
python evaluation/scripts/evaluate.py replay hf24.rank1 --out runs/replay-24
python evaluation/scripts/evaluate.py replay hf25.S5_S6 --out runs/replay-25
python evaluation/scripts/evaluate.py archive --out runs/archive --progress on
```

前两条分别解析指纹锁定的公开补表，并走同一 `compare` 计算器。前者只取置信度首位；后者不混入 S4；不合并两套 63 例。未知的原始耗时保持空值。`archive` 另做 5 组历史汇总算术检查与 4 份补表的 13 组复算，**不把汇总值转换成模型成绩**。两份 HighFold 表限 CC BY-NC 4.0 允许的用途。`compare` 只需 Python 3.10+ 标准库；`replay` 需要 `python-docx`，完整 `archive` 还需 `openpyxl`。原表不随 Git 分发。旧 `ledger`、`reported`、`published` 见[历史协议](evaluation-v1.md)。

`plan-id`、`ledger` 和 `published` 保留 GitHub 旧 v1 契约及数值语义；它们不是仅支持合成数据的 v2 `comparison` API。lyt1 稳定数值语义的 v1 台账另用 `diagnostic-plan-id` 和 `diagnostic-ledger`，结果明确标为仅诊断，不能把两套输出摘要或数值当成同一版本。`replay` 和 `archive` 走独立诊断路径。

`compare` 和 `replay` 写 `report.md` 主表、`comparison.csv` 各指标明细、`metrics.csv` 数值长表和最后写入的 `result.json`。后者记录输入、所列评测源码摘要、统计设置和前三项产物摘要；`evaluator_sha256` 仅是逐项列出的文件内容摘要，并非完整运行环境、Python 解释器、第三方库、调用入口或代码实际运行状态的认证。仓库脚本存在时也记录其摘要，但不能据此证明该次调用确实通过它执行。无完整结果不得引用。省略 `--out` 只在标准输出显示 JSON。CLI 非零退出表示未完成，不能据半成品排名。

报告格式和评测源码变更会改变产物字节及摘要。对历史 `--verify-out` 产物必须使用生成它们的原版本与运行环境；不能以新版本验证旧可信摘要，也不要以重新计算的摘要替代独立保存的原摘要。

## 匿名历史台账诊断（独立于正式计分）

`audit-history` 只读取已记录的整数用量、布尔结果和匿名配对标记。它不执行模型、不调度尝试、不控制在线预算、不产生排名，也不改变 `compare` 的分母。沿用上面的环境要求；[合成示例](../tests/fixtures/history-audit.example.json) 不含实验成绩。

```bash
python evaluation/scripts/evaluate.py audit-history --input evaluation/tests/fixtures/history-audit.example.json
```

输入 `numeric-history/v1` 包含 `schema`、`evidence`（`synthetic` 或 `measured`）、`plan` 和 `rows`。匿名 ID、组名、指标名与成本类别沿用原有短标识符规则；不得填入敏感信息。各组名、指标名与成本类别会进入报告，案例和配对 ID 不进入报告。

- `plan.cases`：每个独立案例对应按轮次和槽位展平的配对 ID 数组。一个 ID 只可出现在计划的一个位置，各组在该位置使用相同 ID。`round_sizes` 是各轮槽数的有序正整数数组。`arms` 至少两组，`baseline` 为其中一组。`cells` 为 `null` 或四个不同组与 `00/10/01/11` 的映射，键是格号。`gates` 列出 1–32 项检查。`limits` 给出每组跨全部案例及轮次的各项整数上限，各类别独立核对。
- 每条记录为 `case, arm, round, slot, pair_id, status, checks, cost`。轮次与轮内槽号从 1 起；同一案例、组、轮、槽恰好一行，禁止漏行或用别的槽补齐。`ok` 的各项检查均为布尔值；`partial` 允许空值且至少一项为 `null`；`invalid/no_output/timeout/error/not_attempted` 的 `checks` 整体为 `null`。`cost` 必须逐项填非负整数（单值和上限均不超过 10¹⁵）或 `null` 表示未知；未尝试只能填全零。失败、部分完成等记录的已知成本同样计入，不自动推断重试或复用的费用。
- `accounting` 按组提供总表和依次排列的各轮汇总。联合通过要求同一行全部为真；任何一项明确为假即联合失败，其余区分 `unknown`（有记录但无法判定）和 `unmeasured`（没有检查结果）。`confirmed_per_planned` 是已确认通过数除以全部计划槽数，不是对缺测结果的估计；`rate_on_complete` 只用 `ok` 行，无完成行时为空。`cases_with_hit` 按案例取并集。成本缺测时仍报告已知小计，总数留空；已知小计超过上限就标记超限。
- `paired_vs_baseline` 和可选 `paired_factorial` 的单位是**每个完整案例的联合通过次数**，不是通过比例，也不把重复轮次当成独立样本。每个对比只使用涉及组的全部槽位均为 `ok` 的案例，同时列出完整和缺失案例数；两组差值为当前组减参照。四格交互为 `11−01−10+00`，只有一个完整案例时不报告交互标准误。对比涉及的任意一组超限、成本缺测、任意对应槽的同类成本不等或没有完整案例时，`estimate=null` 并列出 `blocked_by`。总数相等不能抵消逐槽不匹配。命令成功只代表完成诊断，请另查阻断原因。

实测输入须事先独立保管计划对象（仅 `plan` 的内容），用 `history-plan-id --plan PLAN.json` 取得计划指纹，并另行封存完整输入文件的原字节摘要。`audit-history --input INPUT.json --plan-id TRUSTED_PLAN_ID --input-sha256 TRUSTED_INPUT_DIGEST` 同时核对二者。直接调用 Python 接口只核对计划，不执行原文件校验。摘要不证明记录真实、配对条件确实相同或案例独立；缺失可能带来选择偏差，不能据此单独认定因果效应。

可选 `--out NEW_DIR` 输出 `result.json` 和 `metrics.csv`，复核用 `--verify-out DIR --sha256 TRUSTED_RESULT_DIGEST`。本次增加子命令也会改变旧命令记录的 CLI 源码摘要，历史结果仍用原版复核。

### 已知记录的分母和成本

`joint` 以计划槽而非案例为单位：`passed` 为明确联合成功，`failed` 为至少一项明确为假，`unknown_total` 包括部分未知及无测量的槽位。`confirmed_per_planned`、`success_rate_on_decided`、`decision_coverage` 和 `success_rate_bounds` 分别是计划分母确认成功率、已判定分母成功率、判定覆盖率及未知结果上下界；没有已判定结果时条件成功率为 `null`。它们不改变 `compare` 原有的失败计分规则。超时、错误和未尝试在此诊断中没有检查结果，计入未知；正式实验如何分类需事先审批并冻结。

每类 `costs` 中 `record_coverage` 是非空成本记录的槽位比例；`known_subtotal` 是已记录非负成本下界，任何缺测均使 `total` 为 `null`。总表提供 `utilization`、`excess` 及相应 `*_lower_bound`；零预算时利用率未定义，为 `null`。`actual_cost_verified=false` 表示这些数据未由外部证据认证，即使摘要、计划和记录完整也不构成真实性证明。

## 划分交集诊断

将预先确定的每条记录对应分组 ID 写成 JSON 对象，例如：

```json
{"train":["group-1","group-1"],"validation":["group-2"],"test":["group-3"]}
```

```bash
python evaluation/scripts/evaluate.py audit-splits --input SPLITS.json --out runs/split-audit
```

按原样精确比较字符串：不从文件名推断、不计算序列相似性或自动构建实体分组。重复 ID 表示同组多条记录，报告重复数量而非自动去重丢弃。结果包含逐组数量、两两及三方交集、按已知组和已知记录的暴露比例，`test_vs_train_validation.observed_test_group_fraction` 以已知测试分组去重后的数量为分母。缺失 ID 可写 `null` 或空白字符串；缺失划分、空划分或存在缺失 ID 时，无已发现重叠也只能报告 `unverifiable`。有重叠则报告 `leakage_detected`；只有三个划分均有记录且 ID 完整并无重叠才报告 `verified_disjoint`。退出码 0 仅代表最后一种，2 代表发现重叠、无法核验或输入错误，须读取报告区分。报告包含重复和重叠的原始分组 ID，请使用匿名标识并保护输出。

可通过 `--input-sha256` 核对独立保存的原文件摘要，`--verify-out DIR --sha256 TRUSTED_RESULT_SHA256` 可重算核对输出。文件摘要和 `verified_disjoint` 只核对已提交 ID，不能证明分组方法正确、清单完整、来源独立或不存在预训练暴露；真实数据划分仍需独立核查并冻结。

四格诊断 `paired_factorial` 对两个主效应提供标准误和 95% 正态近似 Wald 区间，使用同一个完整配对案例集合；少于两例时为空。该区间不调整多重比较，也不修正缺失选择偏差，小样本时尤其须谨慎。案例独立性由实验设计而非 ID 保证。

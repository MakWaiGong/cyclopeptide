# 集合测量诊断：不同的观测列数与缺测案例

`ensemble-ledger/v1` 为独立的离线诊断格式。它针对 [CREMP 台账草案](../../docs/results/cremp-ledger-proposal.md) 中已有数值记录的对账问题，不代替草案审批，不改变历史协议、正式分母或阈值。输入是匿名记录与已测距离，不读取结构、权重、原始压缩档或网络。程序不生成观测、不做筛选、不计算结构距离，也不能证明计分方的独立性。命令成功只说明完成了诊断；没有可用案例也能生成诊断报告。

## 合成示例

按[仓库环境约定](../../README.md#环境与检查)准备好环境，在仓库根目录使用。下例只是用法，未作为运行验收。

```bash
D=evaluation/tests/fixtures/ensemble-ledger
python evaluation/scripts/evaluate.py audit-ensemble \
  --plan "$D/plan.json" --references "$D/references.jsonl" \
  --observations "$D/observations.jsonl" --matrices "$D/matrices.jsonl" \
  --pairs "$D/pairs.jsonl" --out runs/ensemble-diagnostic-demo
```

示例的阈值、单位和摘要都是合成声明。第一个案例中，A 的距离为 `[[1],[3]]`，B 的距离为 `[[2,0.5],[1,3]]`，阈值为 1，等号计入覆盖。手算 A 的 `(cov_r,mat_r,cov_p,mat_p)` 为 `(0.5,2,1,1)`，B 为 `(1,0.75,1,0.75)`。第二个案例 B 没有符合条件的观测，第三个案例 A 未启动、B 测量失败。因此计划 3 例，A 可汇总 2 例，B 可汇总 1 例，共同集 1 例。以上是预期值，不是实测成绩。

## 输入与顺序

除计划外均为 UTF-8 JSONL，每行恰好一个对象，不允许空行、额外记录或重复 JSON 字段。所有记录按照计划的案例顺序排列；同一案例内严格使用计划的方法顺序。方法名、案例和 occurrence（一次出现）的 ID 等采用既有短标识符规则；摘要为 64 位小写十六进制。ID 只在对应案例、方法及类别内唯一，参考与观测分属不同命名空间。内容相同不表示重复出现可以合并。

| 文件 | 约定 |
|---|---|
| [计划](../tests/fixtures/ensemble-ledger/plan.json) | `schema=ensemble-ledger/v1`，证据 `synthetic` 或 `measured`。声明基准、划分摘要、指标与版本、单位、非负阈值、输入政策、方法版本和运行摘要、参照方法及逐例正整数 `slots`。`uniform` 要求所有案例槽数相同；`per_case` 和 `reference_count_disclosed` 只声明口径，不推断槽数与参考数的关系，也不证明信息隔离。 |
| [参考清单](../tests/fixtures/ensemble-ledger/references.jsonl) | 每案例一条，`items` 是有序的参考 ID 与快照摘要。`null` 表示缺失，`[]` 表示显式空集合。参考和观测各自记录 `review=accepted/pending/conflict`，仅核对声明。 |
| [观测清单](../tests/fixtures/ensemble-ledger/observations.jsonl) | 每案例每方法一条。`slots` 的位置就是槽号，每槽是按时间排列的执行数组。`columns` 按矩阵列序列出全部且仅列出 `selected` 的出现 ID，一次一列，不以输出顺序替代。 |
| [矩阵](../tests/fixtures/ensemble-ledger/matrices.jsonl) | 首行是 `ensemble-matrices/v1` 文件头，此后每案例每方法一条，`rows` 和 `columns` 必须与清单逐项一致。任一轴为空或缺失时 `distances=null`，否则为完整矩形；未能测量的单元格明确填 `null`。 |
| [逐对日志](../tests/fixtures/ensemble-ledger/pairs.jsonl) | 首行是 `ensemble-pairs/v1` 文件头。每个非空矩阵按参考行分别记录 `case,method,reference,cells`，每格为 `[观测ID,状态,数值]`，按列序排列。`ok` 必须与矩阵的非负数值相同；`failed/not_measured/unknown` 两边都填 `null`。空轴不写配对行。 |

两个文件头绑定相同的 `manifest_id`、`measurement_sha256`、指标名、版本和单位。`measurement_sha256` 是对外部测量来源的共同声明，不是矩阵文件自身的摘要。诊断逐案例读取矩阵，逐参考行核对配对记录。须为单个最大矩阵及整个案例汇总预留内存。

距离和阈值沿用非负有限数值上限 `1e100`。此诊断的 CLI 另要求 JSON 小数转为 Python 浮点数后，最短十进制表示与原十进制值相等（末尾零不影响判断），防止下溢或额外小数位被读成同一个值。矩阵和逐对日志按解码后的数值比较；不为不一致的记录设置近似容差。直接传入 Python 数值时无法恢复原始文本精度。

### 执行及阶段

- `[]` 表示未启动。每次执行包含独立 ID、状态、`elapsed_ms` 和输出列表；耗时为非负整数（最多 10¹⁵）或 `null`。每次已记录的重试都计入执行次数及耗时；只要有耗时缺失就单列已知小计和缺失数，总耗时为空。这里不依据耗时或槽数判定公平性。
- 执行只有 `ok` 才能且必须有输出，可有多个。`no_output/invalid/timeout/error` 可后接下一次执行，`unknown/pending` 不能推断为完成。末次为 `invalid/timeout/error` 记作失败槽。此格式不表达并发重试、迟到输出或重构拆分合并，不应通过丢行来适配。
- 每个输出分别记录 `raw_sha256` 与 `final_sha256`。重构 `ok/not_required` 需要最终快照，`not_required` 时摘要不变；`failed/pending/unknown` 时最终快照为空，后续阶段均 `not_run`。过滤 `passed/not_required` 才能进入选择；`rejected/pending/unknown` 时选择必须为 `not_run`。选择状态为 `selected/excluded/pending/unknown`。程序只检查记录，不决定如何重构、过滤或选择。

## 独立保管与回放

1. 在距离测量前，由保管方用 `ensemble-manifest-id --plan PLAN --references REFS --observations OBS` 核对计划与清单。ID 绑定规范化计划和两个 JSONL 原始字节摘要；独立保存，并要求两个测量文件头都记录它。仅合成示例允许两个头都填 `null` 并省略 `--manifest-id`。
2. 测量文件封存后用 `ensemble-batch-id --manifest-id ID --matrices MATRICES --pairs PAIRS` 取得批次 ID。此命令只计算文件指纹，不评价内容。保留原件，不在验收时从待验目录反向生成可信指纹。
3. `measured` 数据执行 `audit-ensemble` 时必须在示例五个文件参数之外提供 `--manifest-id ID --batch-id BATCH`。命令以实际解析字节复核输入指纹，不符则不发布结果。直接调用 Python 的 `audit_ensemble` 不核验原文件摘要。
4. `--out` 只允许新目录；输出 `cases.csv`、`metrics.csv` 及最后写入的 `result.json`。保留结果摘要，用 `--verify-out DIR --sha256 TRUSTED_RESULT_SHA256` 替换 `--out` 进行原字节回放。CLI 源码变更会改变已有报告的源码指纹，历史回放请保留原版。

### 清单快照与测量读取顺序

`audit-ensemble` 在打开矩阵和逐对测量文件之前，分别仅打开一次参考与观测清单，将原始字节分块复制至两个二进制快照；默认使用 `tempfile.TemporaryFile`，仅显式提供 `--inventory-memory-max-bytes N` 时改用内存快照，不自动降级。完整复制、刷新、定位后，从快照验证整份清单并计算字节摘要。若提供 `--manifest-id`，必须先与这些字节和规范化计划计算的 ID 匹配；`measured` 仍要求 manifest 和 batch ID，`synthetic` 不提供 ID 时仍使用 `null` 头。审计再次读取的是同一快照，而非重新打开源清单。快照或预检失败不会打开测量文件；后续仍校验测量批次摘要，失败不发布结果。摘要不证明输入来源、封存时间、进程隔离或真值未泄漏。

`--inventory-memory-max-bytes N` 仅适用于 `audit-ensemble`，N 为正的平台范围整数，限制参考和观测清单**合计原始字节数**（包括换行）；恰好达到上限可通过，超限在打开测量文件前失败且不发布。调用方应按授权与可用资源选择 N；这是快照内容限制，不是总内存或 RSS 上限，计划、JSON 单行/解析、矩阵、缓冲和报告仍会额外分配，大值仍可触发内存不足或系统终止。内存可能进入交换空间、核心转储或被同 UID/特权主体访问，不保证保密、擦除或系统隔离；输入与输出本身也可能落盘。`ensemble-manifest-id` 不使用该内存模式或此限额。

默认临时快照可能落到临时目录所使用的文件系统或存储，需由操作方确认临时目录的访问权限、存储空间、配额与数据处理政策；此处不保证系统权限、加密、安全擦除或异常终止后的清理。操作系统及执行进程必须可信。对可信的普通二进制流，`audit-ensemble` 的清单、测量流与快照，`ensemble-manifest-id` 的清单流及 `ensemble-batch-id` 的测量流，关闭时若已有活动异常，会尽力记录关闭故障并保留原异常及其回溯；日志自身失效不能替换首错；清理回调尚未成功建立时的登记失败兜底仅尽力关闭，关闭失败可能不记录。若主体成功而关闭失败，命令失败且不发布结果；多个关闭失败时首个作为主异常，其余尽力记录。清理失败只保证尽力尝试，不保证底层实际释放；进程被杀或系统内存耗尽时不保证执行。该行为不覆盖计划文件读取、源码指纹或结果输出的全部 I/O，也不承诺任意自定义上下文管理器原有的异常抑制语义。`ensemble-manifest-id` 保留原流式读取，不创建这些快照。此实现更改 CLI 源码指纹，历史结果的摘要可能改变；历史逐字节回放需保留原源码版本。

一次挂载盘合成测试中，`tempfile.TemporaryFile` 写入后在 flush/close 阶段出现 `ENOENT`；新建的 `NamedTemporaryFile` 及其父临时目录经 stat 显示权限分别为 `0644` 和 `0755`，因此未采用具名降级。这是单次环境观测，不代表文件系统的普遍行为，也不能据此认定底层 `O_TMPFILE` 或 FUSE 是根因。现有匿名快照遇到错误时会失败，可能已经消耗处理资源。

使用者可自行选择并验证受信的临时目录，检查所有者、父目录访问、ACL、同 UID 主体及特权主体的访问能力、可用空间与配额和保留政策，并在启动新进程之前设置 `TMPDIR`。如继续使用默认临时文件模式，在用户批准之后，以相同身份和同一解释器使用 synthetic 数据检查匿名 `TemporaryFile` 的写入、flush、seek、read 和 close 是否全部成功；任一步失败即停止，不隐式回退到具名文件、内存或其他目录。应用不会自动验证目录，以上检查也不保证后续重试成功。匿名不等于不落盘，也不保证磁盘、交换空间或备份的安全擦除，更不构成强隔离。

## 分母和解释

`cases.csv` 以计划中的一基位置标识案例，不打印原始出现 ID。每个方法分别列出计划槽、启动槽、实际执行、重试、输出、各阶段状态、入选列、参考行、逐对测量及缺失情况。`flags` 可同时包含多个原因。`zero_eligible` 和 `none_selected` 仅在观测审核接受、全部槽已启动、没有未决阶段或失败槽时判定。缺参考、空参考、未启动、未决或冲突、失败与未测不混作零分。

只有无阻断标记、两轴非空且逐对完整的案例才调用现有 `coverage_matching`。先对每个案例的参考行和观测列分别取最小值，以 `≤ threshold` 计算覆盖比例，并计算最小距离均值。再按案例等权汇总，报告各方法有值集、所有方法共同集以及与参照的两两交集；配对差为本方法减参照，无配对时差值为空。不同方法的有效数和计算成本可能不同；这些描述性结果不是正式同预算排名。

`paired_vs_baseline` 另列计划案例、完整配对数、两侧单独缺测及双方缺测数。复用比较器的固定种子 4,000 次案例配对 Bootstrap，报告未校正的 95% 百分位区间；少于两例不报告区间。以声明的独立案例为重采样单位，不能把多个槽位、重试或随机种子当成独立案例。完整案例选择可能有偏，案例是否独立及实际预算是否公平仍须外部核验。

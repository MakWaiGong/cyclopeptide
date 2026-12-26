# 统一离线评测 v1

只读已有匿名数值结果、已发表汇总或公开误差表。只汇总，不运行模型，不接收用户分子序列、结构坐标或检查点，也不导出候选排序。`model_runs: 0` 指评测器本身没有做推理。`evidence` 区分合成样本、已有观测、逐例复算和论文汇总；汇总表不能转成逐例观测。

## 入口与本地目录

Python 3.10+。在仓库根执行，无需安装本项目。安装后也可使用 `cycle-eval` 或 `python -m evaluation.src`。除 `fetch` 外，评测命令都不联网。输出可省略 `--out` 直接读标准输出；有 `--out` 时一律新建目录，不覆盖已有记录。

| 命令 | 输入、作用与限制 |
|---|---|
| `python evaluation/scripts/evaluate.py reported` | 读取[五组统计](../../data/manifests/reported-v1.json)，核对计数、分层加权与分母；无需额外安装 |
| `python evaluation/scripts/evaluate.py plan-id --plan evaluation/protocols/examples/example.plan.json` | 验证协议并计算规范化 SHA-256。协议或版本变更产生新标识 |
| `python evaluation/scripts/evaluate.py ledger --plan evaluation/protocols/examples/example.plan.json --records evaluation/tests/fixtures/example.records.json --out runs/example-01` | 读取[合成示例](../tests/fixtures/example.records.json)。两个方法全尝试联合率同为 1/4，完成后条件率却为 1/3 和 1，不能据后者排名 |
| `python evaluation/scripts/evaluate.py verify --group tables` | 不联网，核验大小和 SHA-256。`references` 则查两个上游的指标源码和许可证 |
| `python evaluation/scripts/evaluate.py published --out runs/published-01` | 读取四份经过指纹校验的补表，按原文统计单位输出 13 组结果和跨表审计 |

### 可选：恢复公开补表和评测代码

先核对[许可与下载清单](../../data/manifests/offline-v1.json)。两份 HighFold 补表为 **CC BY-NC 4.0**，本版四表联合复算限许可允许的非商业研究用途。原始附件不随仓库分发；不需要这些材料时直接使用 `reported` 和 `ledger`。以下命令仅适用于已确认符合许可的用途：

```bash
python -m pip install ".[tables]"
python evaluation/scripts/evaluate.py fetch --group tables
python evaluation/scripts/evaluate.py fetch --group references
python evaluation/scripts/evaluate.py published --out runs/published-01
python -X utf8 -m unittest discover -s evaluation/tests -v
```

已装 `python-docx` 和 `openpyxl` 时无需安装本包。四份附件位于 `data/raw/published_evaluation/`，第三方原始指标文件及许可在 `.cache/evaluation-sources/`。`fetch` 仅请求清单内固定的补充附件或评测参考源码；不运行下载代码，不解包上游模型。单文件上限 2 MB，已有文件不重复下载，指纹不符时报错，不自动覆盖。`--root` 可指向另一份带清单的项目根。代理使用当前环境设置，不永久修改网络配置。

## 接口契约

Python API：`from evaluation.src import evaluate, plan_id`。`evaluate(plan, ledger)` 与 CLI 共用校验和计算。协议见[示例](examples/example.plan.json)。台账为 `{"plan_id":"…", "rows":[…]}`。应在观察结果前记录协议标识，将它原样保存在每批记录的封套中。标识绑定协议内容，但不是数据来源签名，也不能证明作者事前注册或训练集无污染。

- 公共字段：`schema=cycle-eval/v1`，`kind`，`benchmark`，`split`，`evidence=synthetic|published|observed`，`methods` 为方法名到版本号的映射，`cases` 为有序、唯一的匿名案例 ID 列表。名称限 ASCII 字母、数字、点、下划线和连字符，首位为字母或数字。一个协议仅对应一个可比较的任务、输入条件、参考版本、计量单位和预算设置；改变任何条件应更新版本标签。
- 每行都要有 `case`、`method`、`elapsed_s`、`status`，以及本类型的专用字段。状态为 `ok`、`invalid`、`no_output`、`timeout`、`error`。`ok` 表示本行测量完成，不表示达标。失败行的测量字段填 `null` 且计耗时。不接受隐式失败、遗漏案例、额外行、重复槽位、错误类型、负误差或非有限值。台账未齐时拒绝出分。`elapsed_s` 是记录耗时之和，不等于并行任务墙钟或标准化算力。
- `events`：协议另含 `attempts`（每案例等额）、`k`（非重复整数列表）、`gates`（两个检查名）。每行另含 `attempt`（1 起的序号）和 `checks`（两个布尔值或失败时的 `null`）。`joint_all` 分母为全部尝试，`joint_completed` 分母为测量完成数；同一行必须同时为真。`first_k` 只看原顺序前 k 行，`random_k` 是从同一案例的 n 行不放回取 k 行、至少命中一次的概率 `1 − C(n−h,k)/C(n,k)`。二者都先逐案例再等权平均，绝不把失败行剔除后重新排序。
- `errors`：另含 `metric`、`unit` 和 `baseline`（方法名）；每方法每例一行 `value`，为非负误差或缺失。`observed` 和 `common` 分别统计各自有值集与所有方法共同有值集。`paired_vs_baseline` 在各对有值交集逐例相减，正值代表左侧误差更大，报告实际配对数、中位配对差和删一例均差范围，不把后者当作置信区间。
- `ensemble`：另含 `metric`、`unit`、`threshold`。`distances` 为预先计算的非负矩阵，行是参考、列是观测，每案例每方法一张。`cov_r`/`mat_r` 分别为逐行最小值不超过阈值的比例和最小值均值；`cov_p`/`mat_p` 交换方向。先逐例、再按方法汇总。参考行数不同拒绝比较；参考身份、对齐方式与单位仍须由数据方核实。仅有每例最小值时不能恢复完整矩阵。另提供 `rms_from_distances`，输入逐点距离而非坐标分量，不自动对齐。

### Python 最小示例：已有误差与集合指标

```python
from evaluation.src import evaluate, plan_id, coverage_matching

plan = dict(schema='cycle-eval/v1', kind='errors', benchmark='example', split='demo',
            evidence='synthetic', methods={'A': '1', 'B': '1'}, cases=['c1'],
            metric='absolute_error', unit='unitless', baseline='A')
stamp = plan_id(plan)
rows = [dict(case='c1', method=m, status='ok', elapsed_s=0, value=v)
        for m, v in [('A', 2.0), ('B', 3.0)]]
print(evaluate(plan, {'plan_id': stamp, 'rows': rows})['paired_vs_baseline'])
print(coverage_matching([[0, 2, 4], [1, 3, 5]], threshold=1))
```

## 输出与复核

`result.json` 是带来源及分母的正式输出，`metrics.csv` 是其中数值和空值的 JSON Pointer 长表。比例除另有标注均为 0–1；`_pp` 表示百分点。无可用观测时 `null` 不得代成 0。台账输入文件的字节哈希会受空白与换行影响；协议标识对 JSON 对象的键排序，但保留数组顺序。合成示例不允许混入真实榜单。

不提供按计算代理推断实验亲和力的转换，也不从结构或序列计算论文的所有指标。能力范围和非等价端点见[指标地图](../../docs/baselines/metrics-v1.md)，数值见[复算记录](../../docs/results/offline-v1.md)。

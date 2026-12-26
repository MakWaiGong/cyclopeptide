# 对话版数学稿：可执行统计部分与八组公开数据核验

对应[对话整理版](../../methods/ringweave/docs/algorithm-math-dialogue.md)第 4、8、9、10 节和[数学详稿](../../methods/ringweave/docs/algorithm-mathematical-review.md)的支持缺口分析。统一入口是 `evaluation/scripts/evaluate.py`，不加载训练框架、权重、序列或坐标。输出是数学自检、已有测量的描述性统计或历史数字复核，不是新模型的预测。

## 运行

按[环境约定](../../README.md#环境与检查)准备好环境，在仓库根目录使用 Python 3.10+ 运行。服务器路径检查失败立即停止。

```bash
python evaluation/scripts/evaluate.py attribution --input evaluation/tests/fixtures/attribution.example.json --out runs/math-example
python evaluation/scripts/evaluate.py evidence --out runs/math-evidence
python -X utf8 -m unittest discover -s evaluation/tests -p test_attribution.py -v
```

`--out` 只接受新目录；省略时输出 JSON。首条命令仅需标准库。完整公开复核需要 `python-docx`、`openpyxl` 及原有四份锁定补表；两份 HighFold 表为 CC BY-NC 4.0。没有联网下载步骤，不分发原始表格。缺表或表格损坏时相应组标为 `unavailable`、总状态为 `incomplete`、退出码为 2；清单、对照表版本或输入格式有误时拒绝计分。`completed` 仅指匹配该版本的数值检查执行完毕，不是模型完成测试。

## 数值接口

[最小样例](../tests/fixtures/attribution.example.json)中的 A/B 是数学算例。输入封套为 `schema=numeric-attribution/v1`、`evidence=synthetic|measured` 和非空的 `analyses` 对象。实测数值必须另附由可信记录提供的 `--input-sha256`；摘要只检验文件一致性，不替代来源、单位和分母审核。额外字段、重复 JSON 键、非有限值和非法计数均拒收。

| 分析名 | 输入与输出 | 限制 |
|---|---|---|
| `risk_partition` | 每组给 `values` 数值列表和组内常数 `prediction`，返回 MSE、组内方差及组均值偏差的平方项 | 按观测数加权；这是经验风险的恒等式，不是模型已学得总体条件均值 |
| `decompose` | `before` 和 `after` 是分组到 `{n,mean}` 的映射，`bounds` 为结果的已知上下界或 `null` | 组数与样本数分开。独有组保留其在原分母中的权重，不伪造未观测均值 |
| `factorial` | `cells` 提供 `00/10/01/11` 四个均值，返回简单效应、平均主效应、交互和总差 | 只有四个均值时不估计标准误或置信区间 |
| `paired_factorial` | `rows` 为独立单位到四格数值的映射。单格缺失须显式填 `null`，返回配对数、缺失数和交互标准误 | 四格使用相同完整交集。无完整单位时效应为空，少于两例时标准误为空；独立性由数据方核实 |
| `frechet` | `p,q` 为同一观察集合的两个边际率，返回联合率的上下界 | 不假设独立；不同统计单位不能套用 |
| `joint_counts` | 总数 `planned`，已测 `completed`，已测集内两个计数 `a,b` 和共同计数 `both` | 未观察共同数填 `null`。若边际无法唯一确定联合率，点估计为空，保留界；无完成记录时条件率为空 |

**分解的分母。** `delta = within_common + mix_common + support_residual`。前三项分别是总差、共同组内变化、共同组权重变化。末项是新出现组的贡献减去消失组的贡献。两组支持完全相同时它为零。共同集合不重新归一化。`after_standardized_bounds` 是按后组构成计算的标准化差的识别区间，不是置信区间；缺少范围且后组有新增身份时返回 `null`。用已解析的十进制数做有理数运算，最后再输出浮点数。

**样例解释。** 文稿的分组占比按每侧 10 个单位表示；总体差 `0.26 = -0.10 + 0.36`。四格交互为 `-0.10`，两个平均主效应为 `0.15` 与 `0.25`。联合率样例的 100、60、30 对应计划、完成和联合达标数，另补了 40、45 两个相容的合成边际数，非观测数据。两个边际率均为 0.60 的示例是另一个问题，不和该计数例混算。

## A–H 的证据边界

| 组别 | 本次可以独立检查的内容 | 不能推出的结论 |
|---|---|---|
| A · LNR 分拓扑 | 检验首条与前五的比例次序，复核另一张诊断表 | 不从跨尝试的边际命中反推同一条记录共同成功 |
| B · LNR-56 | 核对两处分别登记的 Final 百分数与名义分母 | 两张表不是同一批预测，不能做配对推断 |
| C · LNR-93 | 核对 37/56 两层加权值和公开 All 的舍入差 | 汇总数不能还原逐例分布 |
| D · CREMP | 同一方向上检查非负距离的必要界 `MAT ≥ 0.75 × (1−COV)`，容许表格舍入 | 无完整距离矩阵，不能重算覆盖率 |
| E · PRETZEL | 检查两档比例有序，且与每方法 285 个返回值的舍入相容 | 相容不等于独立复测 |
| F · 单体补表 | 用原比较器分别回放两套 63 例补表；核对两方法共同达标数；在 2024 表按“方法 × 误差汇总口径”计算四格差中差 | 两表标识重合，不作 126 例。事后最小误差使用了真值，不能当作盲测。这里的四格不是原方案的信息继承消融 |
| G · CABS-flex | 计算完整集合，剔除明确训练重叠前后按分组分解均值差 | 移除样本不会改变保留样本原来的观测值，均值改变不代表模型进步 |
| H · MODPEP2.0 | 按原表逐例阈值比较两列已发表误差，报告共同达标、单侧达标和均未达标 | 两列是同一方法的不同预算，不是两套模型 |

## 复核

`result.json` 绑定输入和实现摘要。`metrics.csv` 是数值长表，`evidence` 另写 `report.md` 与 `coverage.csv`。用相同命令把 `--out DIR` 换成 `--verify-out DIR --sha256 TRUSTED_RESULT_SHA256` 即可只读重算核验。签发的历史结果需配合当时的源码版本使用；不要把更新后的实现摘要写回旧结果。原来的 `compare`、`replay`、`archive` 继续按[独立评测约定](evaluation-comparison.md)工作。

本页只记录数值统计和已有材料。没有自研模型的逐例预测、正式模型成绩或真实四格消融结果。其他分层见[各基准参照表](../../docs/benchmark-targets.md)。

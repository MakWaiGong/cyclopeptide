# 训练监控自检与公开数值 Benchmark

两个入口都从仓库源码加载，不依赖已安装的旧版项目 wheel。它们分别回答“训练工具是否记录了实际发生的事”和“归档中的数值能否复算”，均不证明环肽模型有效。没有分子输入、候选生成、靶点评分或专用训练集。

## 服务器入口

按[环境约定](../../README.md#环境与检查)准备好环境，从工程根运行。服务器路径检查失败立即停止。

所有 `--out` 必须是新目录。若已存在，不会复用或覆盖。`--progress auto` 只在交互终端显示；`on` 强制输出到 stderr，`off` 用于静默运行。标准输出不混入进度条。

## 1. 通用监控与暂停、恢复

```bash
python evaluation/scripts/monitor_demo.py --epochs 6 --stop-after 2 --out runs/monitor-a --progress on
```

这是一个固定的二元多项式回归自检。数据由确定性随机数生成，训练、验证、测试分别 96、32、32 行；只接受随机种子、步数相关参数与日志选项，不接受外部样本。默认 CPU；`--device cuda` 仅用于已获分配的可用设备，不自动占用其他卡或降级。需要 PyTorch、NumPy、safetensors、psutil 和 tqdm。默认输出 TensorBoardX 事件，可用 `--no-tensorboard` 关闭；事件写入不等于启动 Web 服务。

| 文件 | 含义 |
| --- | --- |
| `status.json` | 当前段状态、配置、来源和数据指纹、绝对步数、最近完成的检查点及 SHA-256。状态在启动、检查点和退出时刷新。 |
| `metrics.jsonl` | 每步训练损失、学习率、梯度范数、耗时、吞吐和进程 RSS；CUDA 时另有该进程的分配、保留和峰值显存。每轮另写训练均值、验证误差和历史最优值。 |
| `events/` | 与逐步指标共用绝对步数的 TensorBoard 事件。 |
| `epoch-*.safetensors` | 每个完整轮次的当前参数、最优参数、SGD 动量、轮次和配置。仅用于这个数值自检，不是通用模型格式。 |

检查 `status.json` 的 `state` 和 `checkpoint`，保留来自可信运行记录的摘要。用记录里的文件名与摘要启动**新目录**，示例如下（替换占位符）：

```bash
python evaluation/scripts/monitor_demo.py --epochs 6 --out runs/monitor-b \
  --resume runs/monitor-a/epoch-0002.safetensors --sha256 '<可信记录里的 64 位 SHA-256>'
```

恢复时保持种子、计划总轮数、设备、代码和 PyTorch 版本不变；`--stop-after` 指绝对轮次。校验摘要后才解码，拒绝配置不符、非有限值和不完整检查点。摘要是内容校验，不替代来源鉴权。`paused` 没有测试结果；只在 `completed` 时用验证误差最低的参数评价留出集。四种输入掩码 `00/01/10/11` 作用于同一组留出行，交互项是逐行误差 `11−01−10+00` 的均值；这是数值接口检查，不是四个模型重训，也不是项目的科学消融。

可单独复用 `evaluation.src.reporting.monitoring.RunMonitor`：以 `with` 创建运行段，提交完成的 `update`、每轮 `validation`、已落盘的 `checkpoint`，最后显式 `finish`。失败、非有限值或中断不能形成成功标记。硬杀进程可能留下 `running`；不要将未结束的目录当作成功。显存为 PyTorch 进程内统计，不代表整卡负载。时间为监控段内观察，不用于跨机性能排名。

## 2. 公开数值 Benchmark

```bash
python evaluation/scripts/evaluate.py archive --out runs/archive-audit --progress on
```

`evaluation/scripts/benchmark.py` 仅为上述 `archive` 的兼容别名。新增实测按[独立提交协议](evaluation-comparison.md)走 `compare`，不写入论文表。详见[分基准参照](../../docs/benchmark-targets.md)和[指标地图](../../docs/baselines/metrics-v1.md)。**不联网、不跑外部模型**。先核查锁定的两份清单，再分别处理五组论文汇总与四份公开数值补表。补表须符合原许可；两份 HighFold 附件限非商业用途。没有随 Git 分发原始表格。逐例复算需要 `python-docx` 和 `openpyxl`。

- `report.md` 和 `status.json` 给出来源、覆盖、缺失和各产物摘要；`reported-input.json` 保留原文摘录，`reported/` 仅作算术核验。
- `series.csv` 与 `published/` 对应逐例数值复算，区分各列观测数、共同集合、事后择优和首选；13 组统计不是 13 个独立测试集。
- 退出码 `0`：两部分完成。`2`：补表缺失或损坏，显示 `incomplete`，只提供汇总核算，不生成残缺的逐例统计。`1`：清单指纹错误、读取失败或其他异常。仅在输出状态为 `completed` 时引用完整复算。
- 未测试的模型不补零，不从论文均值或边际通过率反推逐例预测。[正式协议](../../experiments/experiment_protocol.md)仍为草案。项目没有产出统一协议下的环肽模型成绩。

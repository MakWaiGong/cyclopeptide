# 运行产物

一个新执行对应一个 `runs/<run_id>/`。实验名称、阶段、方法和父运行写入清单，不再从路径推断。旧批次、独立 Git 工作树和根目录下历史 `run/` 原地保留，历史脚本不作现行入口。

```text
runs/<run_id>/
├── manifest.json          身份、阶段、父运行和状态
├── config.resolved.yaml   最终实际参数，而非可变默认文件的路径
├── environment/           代码、依赖和执行环境
├── logs/                  日志、失败、耗时和预算
├── checkpoints/           中间断点与恢复状态
├── outputs/               原始输出
├── predictions/            预测记录
├── submission/             规范化提交
├── metrics/               本次计算结果及口径
└── artifacts/             图件和其他产物
```

[登记入口](../api/README.md)只创建新目录和 `schema=cyclopeptide-run/v1` 的 `manifest.json`，初始状态为 `planned`。阶段取 `data_processing`、`training`、`generation`、`evaluation`、`analysis` 或 `audit`。运行 ID 用字母或数字开头，后续可用字母、数字、下划线和短横线，最长 128 字符。登记不是执行授权。

其余文件由实际入口按需写入。若旧脚本要求输出路径不存在，请传入尚未创建的 `runs/<run_id>/outputs/` 等子路径，不能把已登记的运行根传给它。保留输入清单与摘要、种子、软件版本、任务版本、方法、权重与选择依据。每次独立评测和分析新建 ID，用 `parent_run_ids` 关联已封存的输入，不修改上游记录。

`lab.runs.list()` 只列符合新清单标识的直接子目录，不递归解释历史快照。目录或清单本身不证明运行成功。运行产物不进 Git；重要记录单独备份。需长期复用的权重按[权重规则](../weights/README.md)审核后归档。

# 运行产物

实验设计在 [experiments/](../experiments/README.md)。新运行用 `runs/<stage>/<experiment>/<method>/<run_id>/`，不适用的方法层可省略。`run_id` 必须唯一，例如 `YYYYMMDD-HHMMSS_<owner>_seed<seed>`。旧程序要求新输出目录，不要先建同名空目录。

阶段：`data/` 数据构建和审计、`training/` 训练、`generation/` 候选输出、`evaluation/` 评价、`audits/` 独立审查。既有日期批次保留原位。旧的单数 `run/` 和散落的审查包归档到 `audits/legacy/`，旧评测压缩包归档到 `evaluation/legacy/`。历史脚本中的绝对路径只描述当时环境，不能当现行启动器。

记录实际配置、代码与依赖版本、输入清单与摘要、上游运行 ID、种子、状态、失败、耗时、预算、输出和指标。具体文件名以对应入口为准，不能凭目录推断完成。按相同 `run_id` 关联 [权重](../checkpoints/README.md)。运行产物不进 Git，重要原始结果必须独立备份。

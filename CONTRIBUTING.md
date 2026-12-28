# 两人协作约定

1. **各自用独立工作树和分支。** 不在镜像根初始化第二个 Git 仓库。修改前核对当前 commit、未跟踪文件及另一人的变更；遇到冲突不整树覆盖。只提交自己核准的路径。
2. **一处实现，一位主维护人。** 方法负责人维护 `methods/ringweave/`，数据与评测负责人维护 `data_pipeline/`、`evaluation/` 及 `methods/` 下的外部适配。共同审核 `benchmarks/` 任务和 `api/` 契约。独立方法按名字登记，不复制项目级资产，不互相导入源码。
3. **先约定输入和输出。** 清单、划分、协议、提交格式有变化时先记录在 `docs/decisions/`，更新受影响的示例与测试；不直接改历史协议或报告来迁就新代码。
4. **区分计划和执行。** 在 `experiments/registry.csv` 登记研究问题及负责人，指定任务和方法角色。草案不是运行授权。每次新执行使用 `runs/<run_id>/`，记录实际配置、失败和上游运行 ID。不要覆盖旧记录，不将运行产物和权重提交到 Git。
5. **交接前验证。** 先做子项目检查，再做跨项目检查；把通过、失败、跳过和未执行的范围写清。在根目录用 `python -B tools/verification/check_workspace.py` 仅收集活动测试，第三方源码和历史审查副本不参与发现。服务器执行须先满足[环境约定](README.md#环境与检查)。

详见[项目地图](docs/overview/project_layout.md)和[操作入口](docs/overview/entrypoints.md)。

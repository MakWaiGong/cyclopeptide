# CP-Composer

## 选型角色

纳入主比较：几何约束与后处理成环路线；给定长度和成环条件，不代表自主化学选择。

## 源码与证据

- 上游：https://github.com/jdp22/CP-Composer_final
- 固定 commit：`e134db6e4a3f6daceae1f3b7a5df0b52d03f1e4a`
- 源码位置：`third_party/cp_composer/`
- 源码许可：MIT；保留上游及文件内第三方通知。
- 论文：https://arxiv.org/abs/2507.04225
- 详细评审：`docs/baselines/reviews/generators.md`、`generators.json`

## 已定位入口（未执行）

- `generate.py`：加载测试数据并生成几何约束的全原子肽
- `relaxer/head_tail.py`：对应拓扑的后处理成环/松弛；由Readme.md:48-57定位，未执行
- `relaxer/cys_to_cys.py`：对应拓扑的后处理成环/松弛；由Readme.md:48-57定位，未执行
- `relaxer/k_to_de.py`：对应拓扑的后处理成环/松弛；由Readme.md:48-57定位，未执行

## 运行前条件与阻塞

- Upstream README checkpoint path inconsistency and private absolute path in evaluation config must be separately adapted before running
- Structural linker templates, data and checkpoints excluded from this source-only view

本轮仅获取源码，未安装环境、未获取权重/数据、未运行模型；源码存在不代表复现或科学效果通过。上游源码保持不改，后续修复需独立授权并记录派生版本。

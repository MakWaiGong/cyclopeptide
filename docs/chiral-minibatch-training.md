# 手性速度场的可选小批量训练

本次仅在 lyt1 远程工作树移植纯小批量逻辑，并完成文本与 AST 静态检查；**没有运行测试、训练、项目导入、编译或 CUDA 验证**。以下是 API 接线示例，不是已验证的训练配方，也不提供真实化学声明、数据或模型权重。运行需另获授权。

## 保留的行为与可选配置

`flow.torch_chiral_training.ChiralTrainingOptions` 是冻结配置，显式提供 `device`、`batch_size`、`seed`；其余字段为 `shuffle=True`、`resample_times=True`、`max_grad_norm=None`。

- 不传配置或传 `training_options=None`：保留原有固定样本时间、每轮一次全批量 SGD 更新的路径。保留远端现有 PairedChiralSample 字段、模型参数接口和空中心处理，不引入本地旧分支的 hints 架构或 empty-review 契约。
- 显式配置：在所选 CPU 或 CUDA 设备上训练模型副本，保留模型 dtype，不修改传入模型或数据划分。模型所有参数必须同为 `float32` 或同为 `float64`；半精度或参数间混合 dtype 被明确拒绝，不自动转换，不启用 AMP。请求的设备不可用时不静默回退到 CPU；这里不保证本机 CUDA 可用，也不保证 CPU/CUDA 或不同设备间逐位一致。
- `batch_size` 按图计数，不按原子计数。每张图的分支损失先按现有损失定义归一化，再按当前批次的实际图数平均；每图立即反向、批内累积梯度，每批执行一次 SGD 更新。最后不足一批也用其实际图数归一化，而非补齐或丢弃。
- `shuffle` 控制更新顺序。`resample_times=True` 时训练更新为每图的全局／修复分支独立采样 `U[0,1)` 时间；顺序与时间使用分开的私有 CPU 随机源，由配置中的 `seed` 派生，不以它初始化模型。设为 `False` 使用原样本时间；两种方式都不重建训练对、不刷新坐标噪声起点。
- 每轮 train/val 评分仍用原样本固定时间，不消耗更新随机源；它不是当轮随机时间损失的均值。history 中的中心有效性 mask 也对应这些固定时间探针，不是随机优化步骤的 mask，更不是终点手性成功率。epoch 0 是初始副本，按验证集总损失选模、相同分数保留较早轮次，不读取测试集样本。
- `max_grad_norm=None` 不裁剪；显式正且有限阈值用于批次梯度累积后的范数裁剪。
- 显式配置时，**所有编码后的 train/val 数据仍完整驻留 CPU 内存**，仅按图迁移到训练设备；这不是磁盘流式加载。小批量减少同时保留的计算图，但不消除全数据主机内存成本，也不能保证任意单图都适合设备内存。调用者自己的模型／回调仍可能持有额外 GPU 数据。

配置不会绕过远端原有样本、编码绑定、词表、单位和划分检查。这些声明仍须由调用者核验；接口通过不证明化学有效、无泄漏或训练效果。本次不新增修复提示字段或提示模型权重。

## 已有 model / manifest / fetcher

以下变量均应来自已有、经调用者审核的配置；`model` 必须已经绑定词表、键类别及坐标单位，`fetcher` 返回现有 `PairedChiralSample`。数值仅展示配置形状，不是推荐超参数。

```python
from cyclopeptide.flow.torch_chiral_training import (
    ChiralTrainingOptions,
    train_torch_chiral_velocity,
)

options = ChiralTrainingOptions(
    device="cpu",       # 只有明确具备所需环境时才改为 "cuda:0"
    batch_size=4,
    seed=123,
    shuffle=True,
    resample_times=True,
    max_grad_norm=None,
)
result = train_torch_chiral_velocity(
    manifest,
    fetcher=fetcher,
    model=model,
    vocabularies=vocabularies,
    bond_categories=bond_categories,
    epochs=epochs,
    learning_rate=learning_rate,
    alpha=alpha,
    training_options=options,
)
```

完整 `manifest` 可含测试元数据，但只有 train/val 会被请求。回调仍是可信代码：接口不阻止回调自行读取其他文件。模型初始化、原始数据、编码声明与原始固定时间须由调用者单独保存。

## 尚未激活的包装入口

`train_chiral_from_pair_records` 和 `train_chiral_from_pdb` 的候选实现仅保存在远端隔离区 `.cache/local-handoff-20261223/candidate/`，**尚未进入工作树、不是当前可用 API**。本次只启用上面的 `train_torch_chiral_velocity` 入口；不要把隔离区加入 Python 搜索路径或假定包装入口可导入。PDB 加载、合成提示、hint 编码版本和 empty-review 的旧分支迁移均不在本次范围内。

## 结果与边界

`ChiralTrainingResult` 追加 `training_options` 与 `optimizer_steps`；后者记录实际优化器更新次数，不是最佳轮次。显式配置时 `best_model` 保留在所选训练设备；它是独立、可变的模型副本，后续推理适配器应绑定这个返回模型。结果字段的追加会改变 dataclass 字段枚举、repr 和序列化形状；不承诺旧序列化结果对象的逐字节兼容。

本改动不提供优化器／随机源状态保存或断点续训，不自动保存权重，也没有修改远端模型架构、权重名称、loss 或任何 checkpoint 代码。隔离候选的 checkpoint v3 或 hints 架构不在本次交付中；已有权重的运行加载兼容性未验证。新增结果元数据需要时由调用者另行记录。保留配置与种子不足以构成完整复现包；数据来源、审核记录、模型初始化、软件与设备环境仍须单独记录。静态接线不代表这些运行路径已通过验证。

## 静态验证范围

新增测试文本包含原候选的 9 个小批量测试，并补充 float32/float64、半精度/混合精度提前拒绝、旧样本字段及不传配置等同显式 None 的契约，共 12 个测试方法，**均未执行**。AST 解析只检查语法与选定结构；未导入 torch 或项目模块，没有进行数值、CUDA、性能或回归验收。

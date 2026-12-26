# 真实结构数据的流式 DataLoader

本模块读取真实结构归档和作者划分，解析 PDB 并输出 PyTorch batch。它不是训练启动器，也不会自动产生化学键、环闭合或手性标注。DataLoader 读取成功不证明整库化学有效、无同源泄漏或模型性能。

## 数据范围

- **PepBench**：使用作者 train/valid 索引，不把归档中全部 PDB 都加入训练。LNR test 不在默认支持的训练划分中。
- **ProtFrag**：来自蛋白单体片段与其邻域构造的增广数据；不是独立测得的蛋白—游离肽结合实验。作者 all 索引用于 train，不能随意宣称自带独立验证集。
- **CPCore**：作者 train/valid ID；读取 ZIP 内 `CPCore/CPCore_pdb/CPCore_pdb.tar.00`，再解码对应 `.pdb.gz`。来源标为计算结构；保留封端/非标准残基原名，不将其默认为标准氨基酸。
- **CPSea**：只有完整归档及可验证的来源校验信息才允许加载。当前下载不完整，必须拒绝；不能把 `.part` 或试传片段送入解析器。完整数据到位后仍需提供正确索引和归档布局。

所有读取均不修改原始归档，不把归档路径直接解包到文件系统，不执行归档内代码，不加载 pickle。默认输入根为项目下 `data/raw/acquired-20261223`。

## 环境与真实批次检查

在 lyt1 运行：

```bash
source /data/L202500335/miniconda3/etc/profile.d/conda.sh
conda activate cyclopeptide
[ "$CONDA_PREFIX" = /data/L202500335/miniconda3/envs/cyclopeptide ] || exit 1
cd /data_yutian/mwj/cyclopeptide || exit 1

python -B methods/ringweave/scripts/inspect_real_data.py --dataset pepbench --split train --batch-size 2 --batches 2
python -B methods/ringweave/scripts/inspect_real_data.py --dataset protfrag --split train --batch-size 2 --batches 2
python -B methods/ringweave/scripts/inspect_real_data.py --dataset cpcore --split train --receptor-chain R --peptide-chain L --batch-size 2 --batches 2
```

这三条是**数据读取检查，不是训练命令**。输出样本 ID、真实原子数、坐标 tensor 形状与 mask 校验结果。`--output` 可写一个新 JSON 报告，不覆盖已有文件。`--num-workers 0` 为默认；多 worker 虽不重复交付样本，但各 worker 各自扫描压缩归档，会增加 I/O，不能假定越多越快。

CPSea 不完整时，下面的命令应非零退出并报告原因，而不是跳过完整性校验：

```bash
python -B methods/ringweave/scripts/inspect_real_data.py --dataset cpsea --split train --batch-size 2 --batches 1
```

## Python 接口

```python
from ringweave.data import build_dataset, make_dataloader

root = '/data_yutian/mwj/cyclopeptide/data/raw/acquired-20261223'
dataset = build_dataset(root, 'pepbench', 'train', shuffle_buffer=128, seed=42)
loader = make_dataloader(dataset, batch_size=4, num_workers=0)

for epoch in range(2):
    dataset.set_epoch(epoch)
    for batch in loader:
        receptor_xyz = batch['receptor']['coordinates']
        receptor_mask = batch['receptor']['atom_mask']
        peptide_xyz = batch['peptide']['coordinates']
        peptide_mask = batch['peptide']['atom_mask']
        # 在这里接入与这些特征匹配的模型；本示例不执行训练。
```

`shuffle_buffer=0` 为归档顺序；正值为有界缓冲打乱，不等于全库均匀随机排列。相同 seed/epoch/worker 设置产生可重复次序；改变 worker 数可能改变次序。使用 `set_epoch` 时须让新的迭代器获得更新后的 dataset，不以持久 worker 隐式保证 epoch 更新。

Batch 包含：

- `sample_ids`、`sources`、`splits`：样本身份、来源和作者划分。
- `samples`：解析后样本，保留原始原子名、残基名、链、残基编号及插入码等身份。
- `receptor`、`peptide`：各自 `coordinates[B,N,3]`、布尔 `atom_mask[B,N]`、`residue_tokens`、`element_tokens`、`residue_indices`。坐标为原始 PDB 的 Å，不自动居中或旋转；padding 不属于结构，residue index 使用 -1。

`--integrity-cache` 是可选 JSON 文件路径，不是目录。首次仍读取完整归档计算 MD5；后续仅在来源路径、stat、来源回执及 MD5 绑定均匹配时复用。每个归档使用独立缓存文件，不在并发进程间共用一个可写缓存。缓存是性能优化，不提供针对恶意保留 stat 修改文件的保护；不可信存储应禁用缓存并重新计算完整摘要。

作者索引采用逐行读取和增量 SHA-256，默认限额为 512 MiB、500 万物理行、每行 4096 字节；可用 `--max-index-bytes`、`--max-index-lines`、`--max-index-line-bytes` 显式调整。只去掉整份原文的内存占用，解析后的索引条目和 ID 集合仍保留在内存。默认作者划分的摘要固定验证；显式 `--index-path` 标为 `explicit-custom-index`，不宣称它自动具备作者划分或无泄漏保证。

CPSea 支持未来完整下载器的 `archive_bytes_verified_in_place` 终态回执：须完整长度、流与磁盘 MD5/SHA256 相符、退出码 0 且路径对应。它也支持现有 `verified`/`complete` 回执；只有退出码 0 或预提交状态不算完整。仍需显式提供实际索引、链和归档布局，不能把尚未确认的 CPSea tar 分片假定为独立完整 tar。

完整性准备检查和每轮读取前的文件变化检查不同：已校验归档仍可能被外部修改；修改后应重建数据对象/校验缓存。逐样本解析错误必须显式抛出，不能静默减少训练分母。提前停止迭代只证明已读取前缀；不代表扫描并验证了全部样本。

## 与现有训练 API 的边界

现有 `train_torch_chiral_velocity` 需要 `PairedChiralSample`，包含明确绑定的原子图、受体类型、立体化学声明和流匹配起点。仅凭 PDB 原子坐标不能可靠地补全这些化学声明。这里不靠距离猜键，不擅自把所有样本宣布为同一种环拓扑，不将 endpoint 真值混入盲测输入。

本 DataLoader 可提供真实解析样本及批次，并允许调用者提供显式 transform；要接入上述手性训练器，还须提供经核对的化学编码/训练对转换。该训练器本身仍会预编码全部 train/val 样本；新增流式 DataLoader 不会自动把旧训练器改为磁盘流式训练。正式训练启动、优化器状态、断点保存和真实化学标签不在本模块中伪造。

## 验证

针对性测试：

```bash
PYTHONPATH=methods/ringweave/src python -B -m unittest discover -s methods/ringweave/tests -p 'test_real_data_loading.py' -v
```

真实批次检查只取有限样本，不训练模型。实测证据位于 `runs/real-data-loader-20261224T0418/`。PepBench 已完成全部 4157 条 train 和 114 条 val 的结构解析、batch 和索引覆盖检查；ProtFrag/CPCore 验证范围以各 JSON 报告为准，不能外推整库。测试只验证软件和数据读取，不证明科学模型性能。

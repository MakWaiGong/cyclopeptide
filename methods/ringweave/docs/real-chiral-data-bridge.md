# 真实结构到手性模型的转换

本入口将现有真实结构加载器的 `ParsedComplex` 转为现有手性模型所需的
`AtomGraph`、`BoundCoordinates`、`StereoCondition`、`TypedTarget` 和
`PairedChiralSample`。它不是完整化学有效性证明、盲测协议或正式训练启动器。

## 数据流与职责

1. `data.loading.build_dataset`：核验归档/下载回执，按已有划分逐例读取。
2. `data.pdb.parse_pdb`：固定列解析第一 MODEL、blank/A altloc，保留
   `CONECT`/`LINK`/`SSBOND` 与 `TER` 断点；不按距离推断化学键。
3. `data.chemical_bridge.load_reference_library`：按来源清单检查本地 CCD 字节，
   复用已有 CIF 解析器，读取模板原子、键、参考电荷及理想坐标。
4. `build_chemical_complex`：保持观测肽重原子顺序，构建图及逐原子坐标绑定，
   生成来自独立参考的有序手性方向，构建完整受体重原子条件。
5. `data.chiral_loading.build_chemical_pair`：使用固定词表及既有配对编码器，
   生成 global/repair 两条路径的训练样本。
6. 现有 `chiral_cfm_loss`/`train_torch_chiral_velocity` 可消费这些样本。
   原 trainer 仍会将全部已授权 train/val 编码样本保存在 CPU 内存；本次没有
   将它改成完整磁盘流式训练器，也没有新增正式训练/断点恢复命令。

## 化学与真值边界

- 采用明确的**重原子表示**；不补缺失坐标，不将游离单体的氢照搬到肽中。
- 模板按精确 CCD 残基 ID 和原子名匹配。未知模板、未支持连接、歧义、
  缺失必要重原子会报错，不能默默跳过或映射为通用 UNK。
- 线性主链仅在显式接受 polymer 策略后，依据连续残基身份及端口连接；
  不跨 `TER` 或编号缺口猜键。环化需额外显式连接证据。
- ACE/NME 使用对应重原子模板及封端连接策略。
- Lys.NZ–Asp.CG 内酰胺规则须显式启用且存在源连接证据；只在该反应成立时
  允许 Asp.OD2 缺失。它不是“任意缺失原子均可删除”的规则。
- `OXT` 未观测的允许策略独立记录；不得把未知端基视为已完成质子化校验。
- CCD 芳香标志与键级共同决定固定的数值键级编码，不能仅凭距离或原子类型猜测。
- 图中的电荷来自**参考单体声明**，不是最终成肽后的独立质子化/价态验证。
  当前速度模型不编码这些电荷字段；不能将参考电荷导出后当成力场拓扑使用。

手性方向的唯一约定是：

```text
sign((a-o) dot ((b-o) cross (c-o)))
```

其中 `o` 是中心，`a,b,c` 是固定顺序的真实相邻重原子。方向从 CCD 的
`pdbx_model_Cartn_{x,y,z}_ideal` 读取和计算，记录模板 SHA256 和邻居顺序。
**不是 R/S 到正负号的映射，也不是从训练终点坐标生成标签。**
ILE/THR 的 CA/CB 两个中心分别保留；L 型不等于统一 S。
终点坐标仅接受独立一致性检查，退化或反向的终点不能修改标签后继续通过。
`review_status='verified'` 在此仅表示参考几何数值及图映射经过程序校验，
不是人工化学审定、CIP 重新计算或实验真值认证。
现有 adapter 要求至少一个中心，全 Gly 等无中心样本会明确拒绝。

CCD 来源目录为 `data/raw/ccd-bridge-20261224`：44 份历史文件逐一匹配原冻结
下载回执，另有 ACE/NME 官方下载与回读记录，总计 46 份。
`verification-manifest.json` 的状态明确为字节已验证、**非化学准入**。
目录中有文件不代表所有衍生物及反应类型均已得到支持。

## 接入已有模型

环境使用项目的 `ccd`（Gemmi）与 `training`（PyTorch）可选依赖。
在 lyt1 上必须激活已有 `cyclopeptide` 环境，且从新布局工程根设 `PYTHONPATH=methods/ringweave/src`，
避免安装版本遮蔽工作区代码。

```python
from ringweave.data.chemical_bridge import (
    ChemicalBridgePolicy, load_reference_library, build_chemical_complex,
)
from ringweave.data.chiral_loading import (
    fixed_model_dimensions, fixed_vocabularies, fixed_bond_categories,
    bind_chemical_model, create_chemical_adapter, build_chemical_pair,
)
from ringweave.flow.torch_chiral_adapter import ChiralDiagnosticSink
from ringweave.flow.torch_chiral_velocity import TorchChiralAtomVelocity

library = load_reference_library('data/raw/ccd-bridge-20261224')
policy = ChemicalBridgePolicy(
    accept_polymer_backbone=True,
    allow_unobserved_terminal_oxt=True,
    allow_asp_lys_lactam=True,
)
# observed 是现有 build_dataset 读取的一个 ParsedComplex。
chemical = build_chemical_complex(observed, library, policy=policy)
model = TorchChiralAtomVelocity(
    **fixed_model_dimensions(), hidden=16,
    length_eps=1e-6, area_eps=1e-6, volume_eps=1e-6,
    coordinate_unit='angstrom',
)
bind_chemical_model(model)
adapter = create_chemical_adapter(model, chemical, sink=ChiralDiagnosticSink())
pair = build_chemical_pair(
    adapter, chemical, seed=123, source_id=source_id, parent_id=parent_id,
    retained_indices=retained_indices, t_global=0.35, t_repair=0.65,
    noise_scale=5.0, training_endpoint_corruption=True,
)
```

`source_id`、`parent_id` 必须由调用方明确给定。正式 train/val/test 应使用已审查
的实体/同源分组清单；不能把示例编号不同当成无同源泄漏证明。
`retained_indices` 是非空且非全体的显式子集。
该助手使用终点子集构造 repair 的已知部分，属于**训练 corruption**；不能将
这种输入声称为盲推理输入。global 起点及 repair 其余位置来自受体上下文中心
加独立噪声，不从完整终点居中，也不通过终点接触距离选择受体界面。
受体条件使用全部观测重原子，不声称已知真实结合界面。

`iter_chemical_complexes` 可惰性消费真实样本；model 在主进程构建一次，逐图创建
adapter/训练对，勿把 model 放进 DataLoader worker。

## 有界真实样本验收（不训练）

```bash
source /data/L202500335/miniconda3/etc/profile.d/conda.sh
conda activate cyclopeptide
cd /data_yutian/mwj/cyclopeptide
PYTHONPATH=methods/ringweave/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B methods/ringweave/scripts/inspect_chiral_data.py \
  --dataset pepbench --max-samples 1 \
  --accept-polymer-backbone --allow-terminal-oxt-absence \
  --integrity-cache runs/real-data-loader-20261224T0418/pepbench-integrity.json \
  --output /tmp/pepbench-chiral-inspection-new.json
```

CPCore 使用 `--dataset cpcore --receptor-chain R --peptide-chain L`
并加 `--allow-asp-lys-lactam`，缓存换成该目录的 `cpcore-integrity.json`。
ProtFrag 使用 `--dataset protfrag` 及 `protfrag-integrity.json`。
缓存只有在归档与回执绑定未改变时才复用；不是绕过校验的开关。

入口每次最多 16 例，首个错误即停，不静默寻找“能通过”的样本。
逐例报告原始 ID、原子/键/中心数、图行映射与参考来源、两分支损失及有限梯度；
还校验模型参数未改变。**没有 optimizer step，没有权重训练/保存。**
中间几何 mask 不是预测手性成功率，随机模型损失不是模型质量指标。
现有报告拒绝覆盖。CPSea 归档未完整，验收入口不提供其隐式布局。

完整数据集的化学转换覆盖率、未支持残基/反应清单、同源去重及最终化学审定
仍须单独完成；不能把少量真实样本端到端通过推广为全库可训练。

## 本次已完成的验收

最终版本证据位于 `runs/real-chiral-bridge-20261224T0455`。
回归共 224 项：**223 通过、0 失败、1 跳过**。
跳过项是既有 `real_admission_expansion` 测试，原因是环境没有 RDKit；
本桥接使用的 Gemmi 0.7.5 和 PyTorch 2.14.1+cu130 均已实测。
源文件在回归与最终整链运行前后哈希一致，独立工程复审通过。

最终整链使用每个原始训练索引的首例，没有失败后换样本：

| 来源 | 肽重原子 | 图边 | 手性中心 | 受体重原子 | 双路径损失/反传 |
| --- | ---: | ---: | ---: | ---: | --- |
| PepBench | 79 | 82 | 9 | 528 | 有限 |
| ProtFrag | 204 | 209 | 23 | 516 | 有限 |
| CPCore | 71 | 73 | 9 | 1210 | 有限 |

三例均核验参数未改变、optimizer steps=0。
CPCore 的 Lys.NZ(serial 25)–Asp.CG(serial 140) 显式连接进入 lactam 规则，
并记录 Asp.OD2 的反应例外；不是普通缺原子容忍。
这三个来源总计仅验证 **3 个不同样本**，不把多次回归重复计为新增样本。

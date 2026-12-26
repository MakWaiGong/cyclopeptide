# 联合流：数据、训练、采样与搜索

本入口对应 `methods/ringweave/docs/joint-flow-v1.md` 的离散—连续联合流，不是旧坐标流改名。旧 `methods/ringweave/scripts/train_chiral.py` 保留为固定图对照；旧 checkpoint 不能直接加载到新模型。

## 模型在学什么

- `D`：标准残基身份、PAD 后缀定义的长度，以及 HT/SS 闭环类别。
- `X`：每个 `(位置, 残基模板, 原子名)` 固定槽的三维坐标。不存在的槽使用独立 Gaussian ghost 标签，不参与最终分子图，但参与全槽坐标流损失和积分。
- 同一次网络前向预测坐标速度及离散端点 logits；二者共用几何主干。当前坐标影响类别，当前身份影响速度。
- 全局采样从 all-MASK 开始；离散揭示事件之间积分坐标，在事件左侧重新前向并更新单个 token。不是先完整生成图再生成坐标。
- repair 使用同一模型，子代图从起点已知且保持固定；继承/保留坐标可移动，不硬冻结。

## 哪些数据能用

V1 仅接受 20 种标准氨基酸组成、单 HT 或单 SS 闭环、实际重原子完整、共坐标系的肽—靶点记录。GLY 可以没有手性中心。D 型、非标准、内酰胺、多环、未知共价连接、缺真实原子均拒绝；不把普通线性肽改标成环肽。

`encode_joint_complex` 消费已有 `ParsedComplex`，调用方必须显式给出 N→C 残基顺序、界面原子 serial，以及是否允许严格文件主链规则。HT/SS 闭环仍须有显式连接证据，不能按距离猜键。它验证图与 catalog 解码图、原子行映射及独立模板手性，然后用 `record_to_json` 输出训练记录。它不会扫描档案、下载数据或自动建立实验划分。

训练 JSON 记录包含真实端点 `tokens/slot_indices/coordinates`、完整目标及预先声明的界面掩码。标签只用于训练路径构造，不作为未知状态下的模型条件。通用 JSON/直接记录同样须满足 catalog 手性检查，声明 Å、共同 frame、train/val split 和完整目标词表；清单与记录须一致。声明和哈希只能检查内部一致性，不认证来源、独立划分或化学真实性。

真实 CCD 的 20 模板能编译，不等于现有数据中已有可直接训练的合格 HT/SS 复合物。旧数据条数、旧坐标流预检成功和新联合流训练样本数不能混用。

## 冻结清单

清单格式为 `joint-training-manifest-v1`：

```json
{
  "schema": "joint-training-manifest-v1",
  "records": [
    {"source_id": "sample-train", "parent_id": "parent-A", "split": "train", "path": "records/train.json", "sha256": "填写该文件真实SHA256"},
    {"source_id": "sample-val", "parent_id": "parent-B", "split": "val", "path": "records/val.json", "sha256": "填写该文件真实SHA256"}
  ]
}
```

示例不是可执行数据。记录路径相对清单目录；不接受路径穿越、符号链接或不可信可变输入树。先审完整 source/parent/split 元数据，再取 train/val；test 文件不读取。`--trust-local-inputs` 只声明本地输入信任和不并发修改，不代表科学准入。

## 运行方式

远端项目为 `/data_yutian/mwj/cyclopeptide`；shell 包装器使用既有 `cyclopeptide` Conda 环境。以下变量必须由调用方按冻结方案设置，不是推荐超参数：

```bash
cd /data_yutian/mwj/cyclopeptide
bash methods/ringweave/scripts/train_joint.sh preflight \
  --ccd-library "$CCD_LIBRARY" --manifest "$MANIFEST" \
  --min-residues "$MIN_RESIDUES" --max-residues "$MAX_RESIDUES" \
  --noise-scale "$PRIOR_SIGMA_ANGSTROM" \
  --output-dir "$NEW_PREFLIGHT_DIR" --trust-local-inputs
```

省略模式也仅预检。预检检查记录、固定探针损失、两目标共享梯度，**不创建优化器、不更新参数**。通过后若明确授权优化，使用同参数加 `train` 模式（或 `--train`）和新的输出目录。可显式设置 epochs、lr、batch-size、alpha、ghost-scale、repair-noise-scale、retained-fraction、max-grad-norm 等；CLI 默认值只是工程起点，完整实际配置会保存。输出目录必须不存在。

训练内部使用私有随机流，每次样本访问重采 t、离散揭示、初始坐标及 ghost；以图为单位平均梯度，余批按实际图数归一化。固定独立 train/val 路径探针用于记录和选模；epoch 0 也可能成为 best。训练返回实际优化步数和最终参数变化，不支持优化器断点续训。失败不会假报零步成功。

## 采样与搜索

```bash
bash methods/ringweave/scripts/train_joint.sh sample \
  --ccd-library "$CCD_LIBRARY" --checkpoint "$JOINT_CHECKPOINT" \
  --target "$TARGET_ONLY_JSON" \
  --min-residues "$MIN_RESIDUES" --max-residues "$MAX_RESIDUES" \
  --noise-scale "$PRIOR_SIGMA_ANGSTROM" \
  --max-step "$EULER_MAX_STEP" --max-model-calls "$MODEL_CALL_BUDGET" \
  --output-dir "$NEW_SAMPLE_DIR" --trust-local-inputs --trust-local-checkpoint
```

采样 JSON 是 `joint-target-v1`，只允许目标坐标、固定词表类别、显式界面及编码/单位/frame 声明，不允许真实肽图或真实肽坐标。checkpoint 使用 state-only、`weights_only=True` 并核对架构/catalog/layout/目标词表；信任开关不使不可信 checkpoint 安全。

保存全槽状态与事件轨迹；合法 token 可解码成真实原子坐标与 slot 映射，仍标为 `decoded-unvalidated`。非法组合保留失败，不投影、不伪造化学有效性。Euler 是有限步近似，步长和调用预算必须记录。

`evolution.joint_search.run_joint_search` 将真实联合 sampler 接到已有搜索/评分契约。`JointGlobalAttempt` 做全局生成；`JointRepairAttempt` 接受调用方已经编辑并映射的 child graph/tokens，固定图修复。评分与父代回调只得到实际原子；ghost 只在轨迹中保存。化学、全靶点碰撞及代理评分器仍须调用方明确提供，未评分/被拒候选不能成为已评分父代。

旧交叉/变异的完整供体谱系和提示没有自动转换：调用方须显式进行原子/槽映射，不按同号槽假定同一原子。候选身份是有序图与精确条件的工程缓存键，不是分子规范化或环旋转等价去重。预算范围见 API，不能把逐 attempt 调用上限当整个搜索的全局资源上限。

搜索必须显式提供 `max_initial_evaluations`：初始候选按完整身份去重并在任何评分器运行前整批核对预算；实际调用（包括化学拒绝）单列为 `initial_evaluations`。后代仍使用既有 `max_attempts/max_completed_scores`，两组计数分开。真实 `TorchJointFlow` 必须已绑定目标词表且与评分单位一致；调用方仍负责按绑定映射编码条件，不从整数本身推断词表来源。

## 应报告哪些结果

1. 工程：未跳过的测试、双向条件敏感性、共享梯度、SE(3)、事件正确性、模式/RNG/参数隔离、异常与预算。
2. 数据：逐例准入与拒绝原因、完整分母、身份/parent/split/词表/catalog/source 摘要。
3. 训练：实际 optimizer steps、参数变化、固定探针 coordinate/discrete/global/repair loss。它们不是生成质量。
4. 独立生成评测：合法 token/图率、实际几何闭环、立体一致性、完整靶点碰撞、结构/结合指标；有合格真值和独立协议才计分。

本次改造的最终冻结验收以单独验收报告为准；合成优化测试不等于真实数据训练，更不构成算法效果提升结论。

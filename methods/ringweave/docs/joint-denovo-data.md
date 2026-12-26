# 靶点条件从头联合数据：有界来源审计与构建

该入口只准备数据，不导入模型、训练器或优化器。默认 `audit`，正式优化另行授权。代码通过不表示数据足够训练、实验结合有效、闭环物理几何合格或独立同源验证完成。

## 严格范围

- 20种标准AA、单HT或单SS、真实全重原子及独立CCD目录手性。HT删除供体OXT；SS末端OXT必须实际存在。缺失坐标不补、线性肽不环化、其他交联不降格解释。
- PDB保留LINK/SSBOND/CONECT；新管线要求肽完整SEQRES与实际残基一一相符，并验证SEQRES的numRes、连续serNum及各行长度一致。受体有SEQRES时，其观测残基须为声明的有序子序列（允许自然缺失）；无SEQRES时明确仅为observed序列，不宣称完整序列验证。无SEQRES的处理文件明确拒绝，不假装其末端完整。旧PDB读取/旧训练编码API和其拒绝行为不改变。
- mmCIF保留原生struct_conn（covale/disulf）、atom_site.id、label/auth链/残基/原子、entity、model、altloc；强制label/auth残基与聚合物链双射、无重复author原子，并核对struct_conn显式author残基、insertion/model/atom声明。不伪装成PDB LINK。标准模板内部键与明确接受的聚合物序列相邻连接语义构成源图，再与解码图完整双射。
- 默认拒绝任何所选原子的非空altloc、重复原子与非正occupancy。不以最高occupancy事后挑出“通过”构象。
- 输入界面是所有声明受体蛋白链的全部观测重原子，mask全部true；不使用native肽接触、PRETZEL target_chains/non_contacting_chains选择区域。源模型所有polymer链都必须有ligand/receptor/excluded角色，不静默省略另一蛋白链。
- 水、金属、糖、其他配体排除并报告；不展开生物组装或晶体对称。conn_type_id按casefold解释但保留原始证据。仅metalc/hydrog/saltbr是已知非共价白名单，covale/disulf是当前支持的共价类型；触及受体的任何其他或未知类型（包括covale_sugar/base/phosphate和modres）均拒绝，不静默忽略。受体与受体范围外实体有显式支持共价连接时，target-only直接拒绝，不能先裁掉附属化学再导出可评估靶点。端点转换也保守拒绝连接到排除实体。受体自然缺失不补，所选观测protein-heavy不宣称完整受体化学或全环境。
- target-only读取与肽的闭环/完整性/手性检查分开，受体坐标和选区不因肽geometry质量改变。test不改标train，不经过训练record构造。

## 输入exact schema

顶层恰为：

```json
{
  "schema": "joint-denovo-source-manifest-v1",
  "interface_policy": "all-receptor-heavy-atoms",
  "heldout_registry": {"source_datasets": [], "parent_ids": [], "source_ids": []},
  "homology_evidence": {"status": "not-performed", "method": "none", "provenance": "not run", "summary": {}},
  "records": []
}
```

`records`必须非空，每项恰为：

```json
{
  "source_id": "source:chain",
  "parent_id": "pdb:accession",
  "split": "test",
  "source": {"path": "/trusted/local/reference.cif", "sha256": "64 lowercase hex", "format": "mmcif", "dataset": "pretzel", "license": "MIT metadata; wwPDB CC0 structure", "origin": "pinned upstream source"},
  "model": 1,
  "ligand_chain": "B",
  "receptor_chains": ["A"],
  "excluded_polymer_chains": {},
  "nonpolymer_policy": "exclude-and-report",
  "accept_polymer_backbone": true,
  "homology_group": null,
  "scope": {"role_evidence": "explicit caller-reviewed source roles"}
}
```

CIF链用label_asym_id，不是auth链。原始auth身份另外无损保留。路径允许可信绝对本地路径，或源清单目录内无点段的相对POSIX路径；禁止symlink/reparse/网络路径。输入树必须可信且无并发修改，代码不是抵抗敌对文件系统竞争的sandbox。原始byte SHA、来源、许可均进入逐例audit，缺失文件/哈希不符/配置失败中止，不记成化学失败。

PRETZEL、LNR、monomer/HighFold/MODPEP/CABS、CREMP及registry锁定身份禁止改入train/val。按所有候选（包括端点拒绝项）检查跨split parent、源bytes、受体逐链声明exact序列、observed序列、声明homology group重叠。不能仅检查通过后的子集。

### 外部同源证据

`provided`只表示上游证据声明；summary必须恰为 `{"evidence_path": "...", "evidence_sha256": "..."}`。有界文件精确字段：

```json
{
  "schema": "joint-denovo-homology-evidence-v1",
  "method": "upstream tool/method matching homology_evidence.method",
  "parameters": {},
  "source_bindings": [{"source_id": "...", "source_sha256": "...", "group_id": "..."}],
  "scope": {}
}
```

所有候选恰好覆盖、源hash与group绑定一致，无重复或遗漏。验证只证明文件完整性、分组声明一致和无跨split组复用，不独立重算同源、不认证来源、不宣称未见蛋白家族。无文件、未全覆盖、仅填写group字符串均不能ready。

## CLI

```bash
PYTHONPATH=methods/ringweave/src python -B methods/ringweave/scripts/prepare_joint_data.py \
  --manifest /trusted/sources.json --ccd-library /trusted/ccd \
  --output-dir /new/audit-output --trust-local-inputs

PYTHONPATH=methods/ringweave/src python -B methods/ringweave/scripts/prepare_joint_data.py build \
  --manifest /trusted/sources.json --ccd-library /trusted/ccd \
  --min-residues EXPLICIT_MIN --max-residues EXPLICIT_MAX \
  --output-dir /new/build-output --trust-local-inputs
```

`audit`禁止min/max，仅逐例用观测长度建临时catalog，输出通过/拒绝分母和有偏的通过长度分布，不导出训练清单或推荐长度。默认不导出target；显式 `--export-test-targets` 允许audit导出heldout target-only工件，仍无训练、无科学长度冻结、不能交给训练wrapper。该flag在build模式拒绝；build本来会导出test target。`build`必须显式min/max，不以扫描结果私自定范围；输出目录必须全新。默认20例、结构总读5,000,000B、单文件5,000,000B、100000原子行、120秒批次wall检查。结构按manifest计入读取预算；无archive读取。parser在单文件内部不提供硬时限，严苛作业应由外层timeout限时。

## 输出与对接

- `audit.json`：`joint-denovo-data-audit-v1`，逐例保留source_id/parent/split/source/homology_group、endpoint_status、target_status、status、reasons，哈希绑定原子/连接旁文件及受体每条声明与观测序列SHA。`candidate_split_counts`覆盖全部候选；`accepted_length_distribution`仅status passed项；不把未解析变成零。
- build的`training-manifest.json`采用现有 `joint-training-manifest-v1`，仅train/val合格记录。跨split冲突或heldout改标时不导出；可只有一个split但receipt必须not-ready，不能直接进入优化。
- `target-manifest.json`：精确 `{schema:'joint-denovo-target-manifest-v1', interface_policy, targets}`。每项 `{target_id:source_id,parent_id,split:'test',target:{path,sha256},diagnostics:{path,sha256}}`；相对安全路径。
- target采用原 `joint-target-v1`，无真实肽图/token/坐标。diagnostics精确 `{schema:'joint-denovo-target-context-v1',target_sha256,coordinate_unit,coordinate_frame,atoms,model_to_full_rows,scope}`；atom恰为 `{row_id,element,coordinates}`，mapping是全覆盖双射，target和context坐标/元素一致。该context仅选定受体protein-heavy，不是被排除非polymer的全环境；半径和阈值不在数据侧填。
- PDB训练record保留 `provenance.pdb_sha256`；CIF使用 `provenance.source_sha256`。统一可读 `provenance.source_observation.source.sha256/format/license/origin`。`source_observation`仅紧凑来源/范围，完整CIF原生连接与映射位于 `source-observation-NNNN.json`，由训练record与audit的 `source_observation_ref={path,sha256}` 绑定；target与context对应 `target_observation_ref`。不伪称PDB来源。
- `receipt.json`：build schema `joint-denovo-build-receipt-v1`，audit schema `joint-denovo-audit-receipt-v1`。包含mode、source_manifest_sha256、ccd_manifest_sha256、min/max（audit null）、interface_policy、training_ready/readiness_reasons、homology_status、artifacts及counts；始终training_started=false、optimizer_steps=0。
- counts.candidates = endpoint_passed + endpoint_rejected；train/val是实际训练manifest条数，test是所有test候选数，targets是导出的testtarget数。不要假设train+val+test=candidates，训练候选可能被拒。target-only工件可在肽端点失败时输出。
- ready要求build、train和val均非空、无训练候选拒绝、全部候选受体序列审计完成、无split/heldout冲突、有hash绑定全覆盖同源声明；仍不代表独立科学准入或正式训练授权。没有训练数据不阻塞heldout输出。
- 基础设施错误写failure.json并中止，没有成功receipt；先前写出的partial文件不能被当最终数据集。

### 无损旁文件与序列对象

旁文件schema为 `joint-source-observation-v1`，保留source/source_id/parent_id/original_split、atom_mapping、connection_evidence、receptor_sequences、scope/caller_scope/source_format。atom_mapping为 `joint-source-atom-map-v1`：精确 `schema,residue_fields,atom_fields,residues,atoms`；每个atoms行首项为residue表索引，其余按atom_fields排列。`unpack_atom_mapping`恢复每个原始键值，内部编码逐行验证完全相等；不删raw atom id、label/auth、entity、icode、altloc、occupancy或PDB行号。不提高旧8MiB record和200000 JSON节点上限；旁文件有64MiB写出上限。序列化/元数据预算失败为基础设施中止，不计为化学拒绝，也无成功receipt。

每个receptor_sequences对象恰有8字段：`chain,residue_codes,exact_sequence_sha256,standard_residues_only,residue_identities,observed_residue_codes,observed_sequence_sha256,sequence_scope`。两个SHA算法均为 `sha256('-'.join(codes).encode())`。CIF声明序列用entity_poly_seq并逐label编号绑定；PDB声明用SEQRES，否则回退observed且scope明确未验证full sequence。observed序列始终按链残基观测次序去重，不受声明插入缺失残基改变。跨split检查两种hash；这是一种保守排重，不是同源比对。

## 已完成的真实有界试验

旧5例与25例v1证据只作历史；它们的target-only covalent-appendage处理及大映射元数据预算分类已被修复，不能继续引用旧分母作为最终结果。最终25例审计使用冻结PRETZEL source-plan-v2：25源共28,861,760B、最大单文件5,992,696B，均保持test；另1个超预算9IFM未读，不计入25分母。该次结果见v3源码冻结回执指向的pretzel25-audit-v2，不做模型forward/backward/优化、不给出训练充分性或物理质量结论。

v3同版实测：94项catalog/loading/source/dataset回归通过；25例在24.82秒完成，端点4通过（8G8N：9aa SS；9CDT：16aa HT；9CDU：14aa HT；9KKU：43aa SS）、21拒绝；12个target-only导出，train/val均0，training_ready=false。45份target/context/observation旁文件哈希与target全观测重原子/元素/坐标/全true mask及双射索引核验通过。旧3个metadata-budget失败中8G8N转为化学通过，7XTG/9S3E因真实原子库存不完整拒绝；未提高旧record限制。9PHQ及9NCN因受体外共价附属结构不再导出靶点。上述仅数据/catalog一致性，不是物理接受率、结合效果或训练规模结论。

### v4最小修复与旧工件适用边界

v4仅收紧/规范化struct_conn类型处理，另加5项边界测试；source/dataset共51项针对性回归通过，未将v3的94项结果称作v4全量重跑。v3生成的25例审计和12个靶点工件保持原字节，不宣称在v4重新完成源图/几何审计。v4只对同一25个哈希一致的CIF抽取连接类别（28,861,760B，0.61秒）：触及受体为disulf 131、metalc 46、covale 16，均规范小写且属旧/新共同类别；全部所选链连接也无大小写变化，受本次类别补丁影响来源为空。因此只对这次最小类别变更建立准入语义不变覆盖，不替代完整审计或独立物理评价。证据由final-source-v4及v4-connection-type-inventory绑定。

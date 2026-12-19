# 首批残基与合成服务：来源核查

核查时间：2026-12-19（Asia/Shanghai）。本记录是公开来源核查，不是候选模板、采购库存、厂家报价或成功交付的证明；不含训练或评测结果。

## 结构条目

- RCSB [1CWA 聚合物实体 2](https://data.rcsb.org/rest/v1/core/polymer_entity/1CWA/2) 的原始单体序列包含 DAL、MLE、MVA、ABA 和 SAR。其标准化单字母序列会丢失这些非标准单体信息，不能拿它代替化学身份。
- RCSB [4M6E 聚合物实体 1](https://data.rcsb.org/rest/v1/core/polymer_entity/4M6E/1) 的原始单体序列包含 DPN 和 ORN。
- RCSB [9I8X 聚合物实体 2](https://data.rcsb.org/rest/v1/core/polymer_entity/9I8X/2) 包含 DPR，同时还包含 [BAL](https://data.rcsb.org/rest/v1/core/chemcomp/BAL)（β-丙氨酸）。因此它可以作为 DPR 结构先例，但不能未经适配就当作只含当前 41／44 种 α-氨基酸的完整训练样本。
- RCSB [1L5G 聚合物实体 3](https://data.rcsb.org/rest/v1/core/polymer_entity/1L5G/3) 的原始单体序列包含 MVA；其 F 记为标准 PHE，不能按其他环状 RGD 肽的常见写法自行改记为 DPN。

RCSB CCD 分别给出 [DAL](https://data.rcsb.org/rest/v1/core/chemcomp/DAL)、[DPN](https://data.rcsb.org/rest/v1/core/chemcomp/DPN)、[DPR](https://data.rcsb.org/rest/v1/core/chemcomp/DPR)、[SAR](https://data.rcsb.org/rest/v1/core/chemcomp/SAR)、[MVA](https://data.rcsb.org/rest/v1/core/chemcomp/MVA)、[MLE](https://data.rcsb.org/rest/v1/core/chemcomp/MLE)、[ORN](https://data.rcsb.org/rest/v1/core/chemcomp/ORN) 和 [ABA](https://data.rcsb.org/rest/v1/core/chemcomp/ABA) 的组分记录。原始组分不等于已验证的聚合残基模板：成键时可能需要处理离去原子、氢、形式电荷和立体信息，不能直接依名称拼接并宣布化学正确。

## 公开服务目录

[金斯瑞中国站多肽修饰目录](https://www.genscript.com.cn/peptide_modification.html)列有 19 种常见氨基酸的 D 型，另外单列 D-Allo-Ile；还列有 ABU、ORN、NMe-Gly、NMe-Val 和 NMe-Leu。页面对 ABU 明示 L-α-氨基丁酸；ORN 和后两种 N-甲基条目的展示文字没有明确 L/D 构型，不能只凭名称确认特定立体异构体、保护形式或库存。

[金斯瑞中国站环肽服务](https://www.genscript.com.cn/cyclic-peptide-service.html)列有头尾及侧链酰胺成环、二硫键和定制内酯环肽服务；适用范围、具体序列和交付条件仍须厂家评估。目录列项不等于单体商品库存、对完整候选接受报价、确定价格或实际交付。

对用户列出的 Chem-Impex 商品，前三个页面返回 HTTP 429；本次停止访问该站，未核实各货号、保护形式、立体身份、库存或中国供应，不得将其记为已确认。未联系厂家、询价或下单。

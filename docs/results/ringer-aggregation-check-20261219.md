# RINGER 聚合函数：合成矩阵对照

核查日期：2026-12-19（Asia/Shanghai）。这是针对**已给定距离矩阵**的有限数值对照，不是 CREMP 模型评测，不涉及真实结构、模型权重或训练数据。

## 范围与来源

- 服务器项目 HEAD 为 `926bd766564d61f2ee322b2e24be3a66e2d0ad34`；其 `src/cyclopeptide/evaluation/metrics.py` SHA-256 为 `a9e3a85f95b0e7e2afaf7e65f25409079b477592c4b13f4e50579d3f45a228f7`。
- RINGER 子模块提交为 [`33c1223563c0c2177da2f11a229a22a6b3a53fea`](https://github.com/Genentech/ringer/tree/33c1223563c0c2177da2f11a229a22a6b3a53fea)，其 `ringer/utils/evaluation.py` SHA-256 为 `ff5d6fdb878bedb778f5998c9cdaacca7632914c27444e30dd7da8d834f89e6b`。上游代码以 MIT 许可发布，版权和许可见其 [LICENSE](https://github.com/Genentech/ringer/blob/33c1223563c0c2177da2f11a229a22a6b3a53fea/LICENSE)；该许可不代表数据或权重的许可。
- 运行使用服务器默认 Python 3.10.12 和 NumPy 1.24.4。由于正常 RINGER 导入的依赖/资产尚不齐全，实验用 Python AST **只抽取两边现有聚合函数及本地校验函数在内存执行**；它不是正常包导入，也不是官方完整流水线回放。

## 对照方法与结果

RINGER 的 `compute_cov_mat_metrics` 和项目的 `coverage_matching` 均将行解释为参考构象、列解释为生成构象，分别沿行、列取最小距离。下列固定合成矩阵共比较 12 个阈值，四项 COV-R、COV-P、MAT-R、MAT-P 在绝对及相对容差 `1e-14` 内一致：

| 矩阵 | 阈值 |
|---|---|
| `[[0.1,0.3,0.8],[0.5,0.2,0.9]]` | 0、0.1、0.2、0.5、1 |
| `[[0,0],[0,0]]` | 0、0.01 |
| `[[0.3]]` | 0.2、0.3、0.4 |
| `[[0,0.8,0.8]]` | 0、0.8 |

两者在这些测试中采用 `距离 ≤ 阈值`。RINGER 可一次传入阈值数组，项目函数每次只传一个阈值；对比时必须指定同样阈值。额外反例中，项目函数拒绝负数、NaN 和布尔值，官方聚合函数在对应示例中接受，故**输入验证行为不等价**。

## 不支持的结论

RINGER 完整评价还包括去氢、原子对应及对称匹配、结构对齐得到 RMSD、环相关指标和协议指定的后处理；项目的矩阵汇总函数不负责这些步骤。上述对照没有验证这些步骤、CREMP 文件或化学身份，也没有执行任何模型。CREMP 的数据来源、2K 预算及拒绝过滤等限制仍以 [准入说明](cremp-readiness-20261219.md) 为准。该测试不可用作模型性能、速度优势或正式复现的证据。

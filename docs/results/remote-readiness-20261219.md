# 远端项目只读核查

核查时间：2026-12-19（Asia/Shanghai）。本次使用已配置的 SSH 连接，读取仓库状态、目录和环境信息；没有修改远端仓库或下载数据，没有运行模型训练、推理或正式基准。另有不写文件的合成矩阵聚合对照，见 [RINGER 聚合核查](ringer-aggregation-check-20261219.md)。

## 版本与工作区

- 服务器项目目录为 `/data_yutian/mwj/cyclopeptide`，`main` 的 HEAD 是 `926bd766564d61f2ee322b2e24be3a66e2d0ad34`。GitHub 审计副本在核查时是 `cf305ba7145ba41f935d6ff8bb8cf5f66ddfcf87`；在后者的对象库中核验前者是其祖先。这不表示远端工作树已同步。
- 服务器 `README.md` 有未提交改动，另有监控、评测相关未跟踪源码和文档。因此不能直接覆盖工作树、强制重置或将本地镜像当成其完整状态；需先单独核对并保留已有内容，再计划集成。
- 六个 `third_party` 子模块在服务器均显示固定提交；源码存在不等于权重、数据、模型运行或正式复现已具备。

## 环境与资源

指定 conda 环境中的 Python 为 3.10.22，PyTorch 为 2.14.1+cu130，NumPy 为 1.26.4；PyTorch 报告 CUDA 可用。本次 Python 模块发现结果显示 `rdkit` 和 `pandas` 不可导入，不能据此推断其他环境情况，也没有尝试安装。固定版本 RINGER 的评价代码导入链还引用 `ringer/utils/data/amino_acids.csv`，在服务器和本地检查的对应路径均不存在；因此目前未能直接导入和验收该官方计分器，不应仅凭源码存在宣称可运行。

服务器项目中的 `data/processed`、`data/targets`、`configs/training`、`checkpoints/pretrained` 和 `checkpoints/trained` 在本次目录核查中只有占位文件；`data/splits` 只有说明文件，`manifests/weights.yaml` 为 `weights: []`。项目内另有合成多项式监控自检的 safetensors 检查点，并非环肽生成模型。服务器存在四份公开数值补表及历史复算记录，报告明确 `model_runs=0`、`project_model_evaluated=false`；它们不是自研模型预测或真实结构重评分。

因此，本次仍未找到可直接支持八组同协议自研评测的已冻结结构、划分、环肽模型权重与独立结构计分器。核查仅覆盖上述路径与已查看记录；不排除其他路径或受限资源存在。本次未测试 GPU 计算、安装依赖或执行模型。

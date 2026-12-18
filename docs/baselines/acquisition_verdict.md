# 源码获取验收

> 以下为 2026-12-13 获取时的记录。末尾的推送阻塞已解除，基线提交 [5eaaca9](https://github.com/MakWaiGong/cyclopeptide/commit/5eaaca9c64e582327ba29774ad7a82f3448f5d1e) 已发布。新工作树的逐库验收和本地检查见[第三方源码说明](../../third_party/README.md)。

验收范围为源码、版本和资产边界，不是模型运行或性能验收。

| 仓库 | 固定commit | 文件数 | 源码字节 | 排除条目 |
| --- | --- | --- | --- | --- |
| rfdiffusion | `86507b6538f51fce57b5a72477165f03999ed7ae` | 113 | 765448 | 76 |
| cp_composer | `e134db6e4a3f6daceae1f3b7a5df0b52d03f1e4a` | 100 | 574719 | 20 |
| dcflow | `db79a55d59bbf3b2133c794ba34287b901749a9d` | 55 | 336961 | 10 |
| colabdesign | `8fd167defd1b0f98e29f00584ff4f3987e6935dc` | 138 | 1546971 | 17 |
| ringer | `33c1223563c0c2177da2f11a229a22a6b3a53fea` | 45 | 323815 | 73 |
| pepflow_multimodal | `16e0d267c2dbd96cdacbe5ac07c4dada0d61169b` | 106 | 1022586 | 4 |

独立检查通过：实际HEAD、gitlink和manifest一致；逐文件Git blob SHA与字节数一致；本地对象不含未选择的blob；排除路径均未落盘；子模块工作树干净且update=none。状态检查关闭promisor以避免隐式获取。共享空文件blob按内容寻址，不误报为数据文件下载。

RFdiffusion/ColabDesign使用Git元数据+HTTP HEAD大小；其余四库使用已评审源码集合和小于2MiB的总量上界，获取后逐文件复核实际大小、SHA及总量。四份必要的.gitignore由主代理明确纳入源码元数据清单，不属于权重或数据。

API限流、HTTP头部超时、后台时限和HTTP/2错误均通过保留成功结果/缓存、有限重试及必要的HTTP/1.1传输处理；恢复已有固定提交不重复联网，没有退回全量clone。

15项仓库检查通过。未安装环境、未下载权重/数据、未运行模型。PepFlow执行阻塞，三项暂缓理由见selection.md。GitHub推送仍待登录凭据，未修改SSH主机信任。

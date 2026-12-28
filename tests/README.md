# 跨模块测试

从工程根按[环境约定](../README.md#环境与检查)执行 `python -B tools/verification/check_workspace.py --layout`。在 Linux 上去掉 `--layout` 运行完整离线回归，按目录分别发现方法、公共数据、评测、工具和跨模块测试。断点与模型文件的读写测试依赖 `O_NOFOLLOW`、硬链接及目录 `fsync`，原生 Windows 不具备这些完整语义。可选依赖或真实资料未就位的用例以实际跳过理由为准。测试夹具使用临时路径；不将历史记录、缓存或上游源码作为测试目录。

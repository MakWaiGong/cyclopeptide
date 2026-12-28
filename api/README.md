# 平台目录 API

这是本地 Python 接口，不是常驻服务。使用 Python 3.10+，从源码根目录导入即可。根目录默认由模块位置推断，不随工作目录改变；使用安装包时，将 `CYCLOPEPTIDE_ROOT` 指向含方法表和任务表的工程绝对路径。没有有效根目录时会报错，不会猜测其他磁盘的位置。

```python
from cyclopeptide import lab

print(lab.paths.root())
print(lab.methods.list())                       # ID → 名称、来源、目录
print(lab.methods.directory('cp-composer'))     # methods/cp_composer
print(lab.tasks.list())                         # 任务元数据，当前只有合成示例
print(lab.data.list())                          # 数据清单文件名，非原始数据
print(lab.weights.list(method='ringweave'))     # 版本 → 本地权重声明
print(lab.runs.list(experiment='generation_comparison'))
```

以上查询不写文件。空字典表示没有匹配的新格式记录，不代表历史上从未运行。登记表使用 YAML 兼容的 JSON 写法，以便标准库直接读取。方法和任务只认[方法表](../methods/registry.yaml)与[任务表](../benchmarks/registry.yaml)，不导入算法、加载权重或读取测试真值。

**唯一的写入口**是显式调用 `lab.runs.create('r_review_01', experiment='review', stage='audit')`。它只新建计划目录与清单，返回目录路径；重复 ID 会报错，不会启动任务。方法可传稳定 ID，父运行可传 `parents=('r_previous',)`。详见[运行规范](../runs/README.md)。

这些接口负责定位和登记，不是授权、数据加载、权重认证或调度服务。不要将完整资产根交给无权访问真值的进程。实际访问控制和独立评测需另行配置。

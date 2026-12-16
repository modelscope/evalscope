# 定义你的 Schema

如果希望 ARC 占综合成绩的 40%，C-Eval 占 60%，可以把两者的权重设为 2 和 3。用下面的 Python 示例检查分配结果，再去[采样](sample.md)。这一步只定义数据集及其占比，不下载数据或调用模型。

## 核心概念与对象

`CollectionSchema` 把多个数据集放在一组，也可以包含其他分组。用 `DatasetInfo` 指定每个数据集。调用 `flatten()` 就能看到每个数据集最终的权重和所在分组。

## 字段速览

| 字段 | 用法 |
| --- | --- |
| `name` | 分组名或 EvalScope 已注册的数据集名 |
| `weight` | 同级的相对权重，默认为 1.0，建议填写正数 |
| `datasets` | 分组包含的数据集或子组 |
| `task_type` | 数据集的任务类型，用于按能力汇总 |
| `tags` | 数据集的自定义标签，例如语言。分组名另存为 `hierarchy` |
| `args` | 数据集参数，例如用 `subset_list` 选择子集，或用 `local_path` 指定本地数据 |

## 为什么要设置权重

同一组内，每项的份额等于它的权重除以同级权重之和。嵌套时沿路径逐层相乘。例如根下一个组和一个独立数据集等权，各占 50%。组内两个等权数据集各占总分的 25%。增加组内成员只会重新分配该组的份额。

加权采样按这些份额分配题量。选择其他采样策略时，题量比例可以变化，计算 `weighted_avg.` 时仍使用设定的权重。请检查各组是否都有有效得分，缺失的题目不参与加权。

## 最小 Python 示例
```python
from evalscope.collections import CollectionSchema, DatasetInfo

simple_schema = CollectionSchema(
    name='reasoning_index',
    datasets=[
        DatasetInfo(name='arc', weight=2.0, task_type='reasoning', tags=['en']),
        DatasetInfo(name='ceval', weight=3.0, task_type='reasoning', tags=['zh'], args={'subset_list': ['logic']}),
    ],
)
```


## 嵌套与多能力示例
```python
from evalscope.collections import CollectionSchema, DatasetInfo

complex_schema = CollectionSchema(name='math_index', datasets=[
    CollectionSchema(name='math', weight=3.0, datasets=[
        DatasetInfo(name='gsm8k', weight=1.0, task_type='math', tags=['en']),
        DatasetInfo(name='aime25', weight=1.0, task_type='math', tags=['en']),
    ]),
    CollectionSchema(name='reasoning', weight=1.0, datasets=[
        DatasetInfo(name='arc', weight=1.0, task_type='reasoning', tags=['en']),
        DatasetInfo(name='ceval', weight=1.0, task_type='reasoning', tags=['zh'], args={'subset_list': ['logic']}),
    ]),
])
```
数学组占 3/4，组内 GSM8K 和 AIME25 平分，各占 37.5%。推理组占 1/4，组内 ARC 和 C-Eval 各占 12.5%。

## 展开 / 序列化 / 还原

接着运行，保存嵌套配置并检查重新加载后的权重。

```python
from pathlib import Path

Path('outputs').mkdir(exist_ok=True)
complex_schema.dump_json('outputs/complex_schema.json')
loaded = CollectionSchema.from_json('outputs/complex_schema.json')
for schema in (simple_schema, loaded):
    print([(item.name, item.weight) for item in schema.flatten()])
```

```text
[('arc', 0.4), ('ceval', 0.6)]
[('gsm8k', 0.375), ('aime25', 0.375), ('arc', 0.125), ('ceval', 0.125)]
```

## 常见问题
- 权重必须 > 0，=0 的条目请直接删除。
- 深层嵌套容易导致某些叶子权重被“稀释”，建议先手动展开验证。
- tags 过多会影响后续可视化维度，保持简短（如 en / zh / math / rag）。
- args 需与对应数据集适配器字段匹配，错误字段会被忽略或触发警告。
- 大量能力塞进一个 Schema 不利于迭代，建议拆分多个版本并对比。


## 案例参考

以下示例只演示如何组织权重。知识、长文本和指令遵循测试可以辅助选型，实际检索效果还要用自己的查询和文档评测。正式运行前请分别确认各项所需的裁判模型和代码执行环境。

### 案例 A：企业级 RAG 助手指数
- 痛点：通用榜单分高，但内部知识检索不准。
- 思路：知识类 + 长文本检索集 + 指令遵循。
- 配置示例：
```python
from evalscope.collections import CollectionSchema, DatasetInfo

schema = CollectionSchema(name='rag_index', datasets=[
    DatasetInfo(name='chinese_simpleqa', weight=0.3, task_type='knowledge', tags=['rag']),
    DatasetInfo(name='aa_lcr', weight=0.3, task_type='long_context', tags=['rag']),
    DatasetInfo(name='ifeval', weight=0.4, task_type='instruction_following', tags=['rag']),
])
```


### 案例 B：代码补全与分析指数
- 痛点：通用榜单无法全面反映代码理解与生成能力。
- 思路：比较两组代码生成任务。
- 配置示例：
```python
from evalscope.collections import CollectionSchema, DatasetInfo

schema = CollectionSchema(name='code_index', datasets=[
    DatasetInfo(name='humaneval', weight=2.0, task_type='code', tags=['python']),
    DatasetInfo(name='live_code_bench', weight=1.0, task_type='code', tags=['python']),
])
```

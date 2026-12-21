# 采样你的指数数据

本文从 ARC 和 C-Eval 的逻辑子集共抽取 10 道题，生成一个可供多个模型重复使用的 JSONL 文件。首次运行需要下载所选数据集。要让各个模型回答同一批题，请保存并复用生成的文件。

## 产出物

下面三种方法任选一种，与前置配置放在同一个 Python 脚本中。每种方法各写一个文件。下一页的[评测示例](evaluate.md)读取 `outputs/stratified_mixed_data.jsonl`，如选择加权或均匀采样，请把评测命令中的 `local_path` 换成对应文件。

## 前置示例 Schema
```python
from collections import Counter
from evalscope.collections import CollectionSchema, DatasetInfo

schema = CollectionSchema(
    name='reasoning_index',
    datasets=[
        DatasetInfo(name='arc', weight=2.0, task_type='reasoning', tags=['en']),
        DatasetInfo(name='ceval', weight=3.0, task_type='reasoning', tags=['zh'], args={'subset_list': ['logic']}),
    ],
)
```

### 加权采样（突出业务重要性）
```python
from evalscope.collections import WeightedSampler
from evalscope.utils.io_utils import dump_jsonl_data

sampler = WeightedSampler(schema)
mixed_data = sampler.sample(10)  # N=10
dump_jsonl_data(mixed_data, 'outputs/weighted_mixed_data.jsonl')

print(Counter(row['dataset_name'] for row in mixed_data))
```
预期：arc : ceval ≈ 2 : 3 → 4 : 6

### 分层采样（保持源数据规模分布）
```python
from evalscope.collections import StratifiedSampler
from evalscope.utils.io_utils import dump_jsonl_data

sampler = StratifiedSampler(schema)
mixed_data = sampler.sample(10)
dump_jsonl_data(mixed_data, 'outputs/stratified_mixed_data.jsonl')
```
预期：按各数据集原始样本量近似分配（示例：若 arc=2000, ceval=10 → 约 9 : 1）

### 均匀采样（对齐能力对比）
```python
from evalscope.collections import UniformSampler
from evalscope.utils.io_utils import dump_jsonl_data

sampler = UniformSampler(schema)
mixed_data = sampler.sample(10)
dump_jsonl_data(mixed_data, 'outputs/uniform_mixed_data.jsonl')
```
预期：arc : ceval = 5 : 5

## 字段说明

查看文件时，可以用下面这条简化的模拟选择题对照各字段。实际评测直接使用采样器生成的完整文件，保留原题、选项、参考答案及元数据。

```json
{"index":0,"prompt":{"input":[{"role":"user","content":"Which is a gas? A) Ice B) Water vapor C) Iron D) Salt"}],"choices":["Ice","Water vapor","Iron","Salt"],"target":"B","metadata":{"id":"demo"}},"tags":["en"],"categories":["reasoning_index"],"task_type":"reasoning","weight":0.1,"dataset_name":"arc","subset_name":"ARC-Easy"}
```

| 字段 | 说明 |
| --- | --- |
| `index` | 混合文件内从 0 开始的序号 |
| `prompt` | 标准化样本，包含 `input` 和评分所需的内容 |
| `tags`、`categories` | 自定义标签、从根到当前分组的路径 |
| `task_type` | 任务类型 |
| `weight` | 该数据集的归一化权重除以实际抽到的题数 |
| `dataset_name`、`subset_name` | 题目所属的数据集和子集 |

ARC 的份额为 0.4。加权采样抽到 4 题时每题权重为 0.1，均匀采样抽到 5 题时每题权重为 0.08。两种情况下，ARC 的总权重都是 0.4。

## 三种采样策略（公式与适用场景）

设：
- 总采样量：$N$
- 数据集数：$K$
- Schema 权重：$w_i$
- 数据集原始样本量：$m_i$

### 1. 加权采样 (Weighted)
公式（期望样本数）：
$$
n_i \approx N \cdot \frac{w_i}{\sum_{j=1}^{K} w_j}
$$
适合希望把更多题量分配给高权重数据集的场景。

### 2. 分层采样 (Stratified)
公式：
$$
n_i \approx N \cdot \frac{m_i}{\sum_{j=1}^{K} m_j}
$$
适用：保留原始分布（例如让语料规模大的数据集更具代表性）。
预算充足时，每个非空数据集至少分到 1 条样本。如果预算小于非空数据集数，则优先从样本数最多的数据集各抽取 1 条，样本数相同时按 schema 中的顺序选择。

### 3. 均匀采样 (Uniform)
公式：
$$
n_i \approx \frac{N}{K}
$$
适合用相近的样本量比较各数据集上的表现。

## 常见问题

三种策略都不放回抽样。加权或均匀采样时，某个数据集题量不足可能使总题数少于预算。分层采样的预算超过可用总量时会返回全部题目。分配单位是数据集，不能保证每个难度或子集都入选。正式评测前，请检查各数据集和子集的实际题数。

# Defining Your Schema

To give ARC 40% and C-Eval 60% of a combined score, set their weights to 2 and 3. Check the shares with the Python examples below before [sampling](sample.md). Defining the schema requires no dataset downloads or model calls.

## Core Concepts & Objects

Use `CollectionSchema` to group datasets or other groups. Each `DatasetInfo` describes one dataset. Call `flatten()` to see its final weight and group path.

## Field Overview

| Field | Usage |
| --- | --- |
| `name` | Group name or registered EvalScope dataset name |
| `weight` | Relative weight among siblings, default 1.0. Use positive values. |
| `datasets` | Datasets or subgroups within this group |
| `task_type` | Task label for comparing results by capability |
| `tags` | Custom dataset labels such as language. Group names are stored separately in `hierarchy`. |
| `args` | Dataset settings such as `subset_list` for subset selection or `local_path` for local data |

## Why Set Weights?

Within each group, divide each weight by the sum of its siblings’ weights including its own. Multiply these shares along each path. For example, a group and a standalone dataset with equal weights each receive 50%. Two equal members of that group each receive 25% of the total. Adding more members redistributes only that group’s share.

Weighted sampling uses these shares to allocate questions. Other sampling strategies may change the question counts, but `weighted_avg.` still uses the configured weights. Check that every group has valid scores, since excluded samples contribute no weight.

## Minimal Python Example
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


## Nested & Multi-Capability Example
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
The math group receives 3/4. GSM8K and AIME25 each get 37.5% of the total. The reasoning group receives 1/4, giving ARC and C-Eval 12.5% each.

## Flatten / Serialize / Restore

Continue in the same script to save the nested schema and verify the weights after reloading it.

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

## Common Issues
- Weights must be > 0; directly remove entries with weight = 0.
- Deep nesting can easily cause some leaf weights to be "diluted"; verify manually by flattening first.
- Too many tags affect downstream visualization dimensions; keep them concise (e.g., en / zh / math / rag).
- `args` must match corresponding dataset adapter fields; incorrect fields will be ignored or trigger warnings.
- Cramming too many capabilities into one Schema hinders iteration; split into multiple versions for comparison.


## Reference Cases

These examples illustrate weight allocation. To test retrieval itself, use your own queries and documents in addition to the capability tests shown here. Check each benchmark’s judge and code execution requirements before evaluating.

### Case A: Enterprise RAG Assistant Index
- **Pain Point**: High scores on general leaderboards, but inaccurate internal knowledge retrieval.
- **Approach**: Knowledge tasks + long-context retrieval + instruction following.
- **Configuration Example**:
```python
from evalscope.collections import CollectionSchema, DatasetInfo

schema = CollectionSchema(name='rag_index', datasets=[
    DatasetInfo(name='chinese_simpleqa', weight=0.3, task_type='knowledge', tags=['rag']),
    DatasetInfo(name='aa_lcr', weight=0.3, task_type='long_context', tags=['rag']),
    DatasetInfo(name='ifeval', weight=0.4, task_type='instruction_following', tags=['rag']),
])
```


### Case B: Code Completion & Analysis Index
- **Pain Point**: General leaderboards cannot comprehensively reflect code understanding and generation capabilities.
- **Approach**: Compare two sets of code generation tasks.
- **Configuration Example**:
```python
from evalscope.collections import CollectionSchema, DatasetInfo

schema = CollectionSchema(name='code_index', datasets=[
    DatasetInfo(name='humaneval', weight=2.0, task_type='code', tags=['python']),
    DatasetInfo(name='live_code_bench', weight=1.0, task_type='code', tags=['python']),
])
```

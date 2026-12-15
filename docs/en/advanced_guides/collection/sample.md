# Sampling Your Index Data

Draw 10 questions in total from ARC and the logic subset of C-Eval. The first run downloads the selected datasets. Save the resulting JSONL file and reuse it to compare models on exactly the same questions.

## Output

Run the schema and one of the three sampling examples in the same Python script. Each method writes a separate file. The [evaluation example](evaluate.md) reads `outputs/stratified_mixed_data.jsonl`. If you choose weighted or uniform sampling, change `local_path` in that example to your file.

## Prerequisite Schema Example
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

### Weighted Sampling (Emphasizing Business Importance)
```python
from evalscope.collections import WeightedSampler
from evalscope.utils.io_utils import dump_jsonl_data

sampler = WeightedSampler(schema)
mixed_data = sampler.sample(10)  # N=10
dump_jsonl_data(mixed_data, 'outputs/weighted_mixed_data.jsonl')

print(Counter(row['dataset_name'] for row in mixed_data))
```
Expected: arc : ceval ≈ 2 : 3 → 4 : 6

### Stratified Sampling (Preserving Source Data Size Distribution)
```python
from evalscope.collections import StratifiedSampler
from evalscope.utils.io_utils import dump_jsonl_data

sampler = StratifiedSampler(schema)
mixed_data = sampler.sample(10)
dump_jsonl_data(mixed_data, 'outputs/stratified_mixed_data.jsonl')
```
Expected: Approximately allocated by original sample sizes (example: if arc=2000, ceval=10 → roughly 9 : 1)

### Uniform Sampling (Aligning Capability Comparison)
```python
from evalscope.collections import UniformSampler
from evalscope.utils.io_utils import dump_jsonl_data

sampler = UniformSampler(schema)
mixed_data = sampler.sample(10)
dump_jsonl_data(mixed_data, 'outputs/uniform_mixed_data.jsonl')
```
Expected: arc : ceval = 5 : 5

## Field Description

Use this simplified, synthetic multiple-choice question to identify the fields in a row. Evaluate the complete file from the sampler so that each question retains its choices, reference and metadata.

```json
{"index":0,"prompt":{"input":[{"role":"user","content":"Which is a gas? A) Ice B) Water vapor C) Iron D) Salt"}],"choices":["Ice","Water vapor","Iron","Salt"],"target":"B","metadata":{"id":"demo"}},"tags":["en"],"categories":["reasoning_index"],"task_type":"reasoning","weight":0.1,"dataset_name":"arc","subset_name":"ARC-Easy"}
```

| Field | Meaning |
| --- | --- |
| `index` | Zero-based position in the mixed file |
| `prompt` | Standardized sample containing `input` and the information needed for scoring |
| `tags`, `categories` | Custom labels and the path from the root to this group |
| `task_type` | Task label |
| `weight` | Normalized dataset weight divided by the actual number of samples drawn from it |
| `dataset_name`, `subset_name` | Source dataset and subset |

ARC has a share of 0.4. Its four questions under weighted sampling carry 0.1 each. Its five questions under uniform sampling carry 0.08 each. Both add up to 0.4.

## Three Sampling Strategies (Formulas & Use Cases)

Given:
- Total sample size: $N$
- Number of datasets: $K$
- Schema weights: $w_i$
- Original dataset sample size: $m_i$

### 1. Weighted Sampling
Formula (expected sample count):
$$
n_i \approx N \cdot \frac{w_i}{\sum_{j=1}^{K} w_j}
$$
Use this to allocate more questions to higher-weight datasets.

### 2. Stratified Sampling
Formula:
$$
n_i \approx N \cdot \frac{m_i}{\sum_{j=1}^{K} m_j}
$$
**Use case**: Preserve original distribution (e.g., let datasets with larger corpus sizes be more representative).
Each nonempty dataset receives at least one sample when the budget allows. If the budget is smaller than the number of nonempty datasets, the largest datasets receive one sample each, with ties resolved in schema order.

### 3. Uniform Sampling
Formula:
$$
n_i \approx \frac{N}{K}
$$
Use this to compare datasets with similar sample counts.

## Common Issues

All three strategies sample without replacement. Weighted and uniform sampling can return fewer questions than requested when a dataset runs short. Stratified sampling returns all available questions if the budget exceeds the total. Allocation is by dataset, so a difficulty level or subset may be absent. Check the counts for each dataset and subset before running evaluation.

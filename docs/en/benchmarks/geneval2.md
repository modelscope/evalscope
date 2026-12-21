# GenEval 2


## Overview

GenEval 2 measures text-to-image prompt alignment through atomic VQA questions with soft
probability scoring, addressing the benchmark drift of the original GenEval.

## Task Description

- **Task Type**: Text-to-image generation
- **Input**: A prompt decomposed into atomic visual questions
- **Output**: Image scored through Soft-TIFA over the atomic questions
- **Domain**: Object, attribute, count, position, and verb alignment skills

## Key Features

- 800 official prompts with 3-10 atoms each and per-question skill labels.
- Soft-TIFA GM: the judge's probability mass of the accepted answers, aggregated per prompt
  with a geometric mean; per-skill atomic scores are pooled corpus-level with the mean.
- By default, the adapter loads the `test` split from [shi-labs/GenEval2](https://huggingface.co/datasets/shi-labs/GenEval2)
  at revision `f54cd910012a5476120ed82706fac964689eda9f`. The [ModelScope mirror](https://modelscope.cn/datasets/evalscope/GenEval2)
  contains the same Parquet file. Both copies preserve all 800 records in the
  [original JSONL](https://github.com/facebookresearch/GenEval2/blob/a6e82d2289e8d418f27f0adee77908b07060eea3/geneval2_data.jsonl).
- GenEval 2 is available for noncommercial use under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

## Evaluation Notes

To load the dataset from ModelScope, set `dataset_hub='modelscope'` and pass these `dataset_args` to `TaskConfig`.

```python
dataset_args = {
    'geneval2': {
        'dataset_id': 'evalscope/GenEval2',
        'dataset_revision': '0cda187f896b93abc0bee7fb5472fab54751c71e',
    }
}
```

- Scoring runs the ``SoftTIFAScore`` metric with a local transformers judge; the official
  judge is Qwen/Qwen3-VL-8B-Instruct and requires transformers >= 4.57 and a GPU runtime.
- Set `metric_list` to ``[{'SoftTIFAScore': {'aggregation': 'am'}}]`` for the
  arithmetic-mean variant of the paper.
- For offline runs or an exact official copy, point `dataset_args.dataset_id` at the
  official ``geneval2_data.jsonl`` (github.com/facebookresearch/GenEval2) and it is loaded
  in memory without any hub download.


## Properties

| Property | Value |
|----------|-------|
| **Benchmark Name** | `geneval2` |
| **Dataset ID** | [shi-labs/GenEval2](https://huggingface.co/datasets/shi-labs/GenEval2) |
| **Paper** | [Paper](https://arxiv.org/abs/2512.16853) |
| **Tags** | `TextToImage` |
| **Metrics** | `SoftTIFAScore` |
| **Default Shots** | 0-shot |
| **Evaluation Split** | `test` |


## Data Statistics

| Metric | Value |
|--------|-------|
| Total Samples | 800 |
| Prompt Length (Mean) | 50.82 chars |
| Prompt Length (Min/Max) | 13 / 93 chars |

## Sample Example

**Subset**: `default`

```json
{
  "input": [
    {
      "id": "1f278e60",
      "content": "a green backpack and a pig"
    }
  ],
  "target": "",
  "id": 0,
  "group_id": 0,
  "metadata": {
    "prompt": "a green backpack and a pig",
    "atom_count": 3,
    "vqa_list": [
      [
        "How many backpacks are in the image?",
        "one"
      ],
      [
        "Is the backpack green?",
        "Yes"
      ],
      [
        "Are there any backpacks in the image?",
        "Yes"
      ],
      [
        "How many pigs are in the image?",
        "one"
      ],
      [
        "Are there any pigs in the image?",
        "Yes"
      ]
    ],
    "skills": [
      "count",
      "attribute",
      "object",
      "count",
      "object"
    ],
    "category": "",
    "tags": [],
    "id": "",
    "image_path": ""
  }
}
```

## Prompt Template

*No prompt template defined.*

## Usage

### Using CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --model-task image_generation \
    --eval-type text2image \
    --api-url http://127.0.0.1:18131/v1 \
    --api-key EMPTY_TOKEN \
    --datasets geneval2 \
    --limit 10  # Remove this line for formal evaluation
```

### Using Python

```python
from evalscope import run_task
from evalscope.config import TaskConfig

task_cfg = TaskConfig(
    model='YOUR_MODEL',
    eval_type='text2image',
    model_task='image_generation',
    api_url='http://127.0.0.1:18131/v1',
    api_key='EMPTY_TOKEN',
    datasets=['geneval2'],
    limit=10,  # Remove this line for formal evaluation
)

run_task(task_cfg=task_cfg)
```

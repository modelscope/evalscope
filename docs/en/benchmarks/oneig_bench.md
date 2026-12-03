# OneIG-Bench


## Overview

OneIG-Bench measures prompt alignment and text rendering in generated images.

## Task Description

- **Task Type**: Text-to-image generation
- **Input**: An English or Chinese prompt
- **Output**: A generated image
- **Domain**: Anime, portraits, objects, and rendered text

## Key Features

- 695 Alignment and 200 Text prompts per language. Other OneIG dimensions and multilingual cultural prompts are outside this integration.

## Evaluation Notes

- Configure a vision judge with `--judge`. The official judge is Qwen2.5-VL-7B; results depend on the judge.
- Alignment checks parent answers before crediting dependent questions, then averages the image scores.
- Text combines edit distance, exact matches, and word or character accuracy separately for English and Chinese.


## Properties

| Property | Value |
|----------|-------|
| **Benchmark Name** | `oneig_bench` |
| **Dataset ID** | [evalscope/OneIG-Bench](https://modelscope.cn/datasets/evalscope/OneIG-Bench/summary) |
| **Paper** | [Paper](https://arxiv.org/abs/2506.07977) |
| **Tags** | `TextToImage` |
| **Metrics** | `oneig_alignment_score`, `oneig_text_score` |
| **Default Shots** | 0-shot |
| **Evaluation Split** | `test` |


## Data Statistics

| Metric | Value |
|--------|-------|
| Total Samples | 1,790 |
| Prompt Length (Mean) | 220.51 chars |
| Prompt Length (Min/Max) | 11 / 1475 chars |

**Per-Subset Statistics:**

| Subset | Samples | Prompt Mean | Prompt Min | Prompt Max |
|--------|---------|-------------|------------|------------|
| `en_alignment` | 695 | 334.86 | 33 | 1221 |
| `en_text` | 200 | 336.18 | 69 | 1475 |
| `zh_alignment` | 695 | 103.73 | 11 | 427 |
| `zh_text` | 200 | 113.31 | 25 | 560 |

## Sample Example

*Sample example not available.*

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
    --datasets oneig_bench \
    --judge '{"strategy":"llm","models":[{"model_id":"YOUR_JUDGE_MODEL"}]}' \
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
    datasets=['oneig_bench'],
    judge={'strategy': 'llm', 'models': [{'model_id': 'YOUR_JUDGE_MODEL'}]},
    dataset_args={
        'oneig_bench': {
            # subset_list: ['en_alignment', 'en_text', 'zh_alignment']  # optional, evaluate specific subsets
        }
    },
    limit=10,  # Remove this line for formal evaluation
)

run_task(task_cfg=task_cfg)
```

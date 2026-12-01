# BEAM


## Overview

BEAM evaluates whether a model can recall and apply information from very long multi-session conversations. This adapter runs the full-context baseline.

## Task Description

- **Task Type**: Long-context conversational memory question answering
- **Input**: Original user and assistant turns followed by one probing question
- **Output**: A short answer. Event-ordering questions use one event per line.
- **Domain**: Recall, preference following, temporal reasoning, and seven other memory abilities

## Key Features

- 100 conversations and 2,000 probing questions across four published scales.
- The default `100K` split is called 128K in the paper. Set `dataset_args.beam.subset_list` to select one or more scales from `100K`, `500K`, `1M`, and `10M`.
- The ModelScope mirror preserves both official releases. Each question sees the same original history independently.
- The sample limit counts conversations. Start with `--limit 1` for the 20 probes from one conversation.

## Evaluation Notes

- The [reference grader](https://github.com/mohammadtavakoli78/BEAM/tree/b2da22eac88bb0874c64665f13457eb99835774a/src/evaluation) assigns 0, 0.5, or 1 per rubric criterion. Event ordering uses normalized Kendall tau-b after the judge aligns events one-to-one. Undefined rank correlation is scored zero.
- The report shows the mean overall and for each memory ability. The reference uses one `gpt-4.1-mini` judge at temperature 0. The report excludes questions when a rubric grade or a judge response needed for greedy event alignment is invalid.
- Event ordering stops comparing a line after its first match. Responses longer than 32 lines are excluded to bound judge requests.
- Choose a model and transport that can accept the full conversation and output budget. EvalScope sends the complete history and starts each probe independently, so reference runs that trim history or carry over earlier probes use different inputs. This adapter covers the full-context baseline.


## Properties

| Property | Value |
|----------|-------|
| **Benchmark Name** | `beam` |
| **Dataset ID** | [evalscope/BEAM](https://modelscope.cn/datasets/evalscope/BEAM/summary) |
| **Paper** | N/A |
| **Tags** | `LongContext`, `QA` |
| **Metrics** | `beam_score` |
| **Default Shots** | 0-shot |
| **Evaluation Split** | `100K` |


## Data Statistics

| Metric | Value |
|--------|-------|
| Total Samples | 400 |
| Prompt Length (Mean) | 611803.27 chars |
| Prompt Length (Min/Max) | 401299 / 901235 chars |

## Sample Example

*Sample example not available.*

## Prompt Template

*No prompt template defined.*

## Usage

### Using CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets beam \
    --judge '{"strategy":"llm","models":[{"model_id":"YOUR_JUDGE_MODEL"}]}' \
    --limit 10  # Remove this line for formal evaluation
```

### Using Python

```python
from evalscope import run_task
from evalscope.config import TaskConfig

task_cfg = TaskConfig(
    model='YOUR_MODEL',
    api_url='OPENAI_API_COMPAT_URL',
    api_key='EMPTY_TOKEN',
    datasets=['beam'],
    judge={'strategy': 'llm', 'models': [{'model_id': 'YOUR_JUDGE_MODEL'}]},
    limit=10,  # Remove this line for formal evaluation
)

run_task(task_cfg=task_cfg)
```

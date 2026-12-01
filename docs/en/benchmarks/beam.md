# BEAM


## Overview

BEAM tests whether a model remembers and applies information from long conversations spanning multiple sessions.

## Task Description

- **Task Type**: Long-context conversational memory question answering
- **Input**: A complete conversation followed by a question
- **Output**: A short answer, with one event per line for event-ordering questions
- **Domain**: Conversational memory, including recall, preference following, and temporal reasoning

## Key Features

- Evaluates ten memory abilities across four conversation lengths. Each question uses the same full history independently.
- The default `100K` split is called 128K in the paper. Use `dataset_args.beam.subset_list` to select `100K`, `500K`, `1M`, or `10M`.

## Evaluation Notes

- Each ability score gives equal weight to each conversation. Within a context length, the overall score averages the reported abilities.
- The [official grader](https://github.com/mohammadtavakoli78/BEAM/tree/b2da22eac88bb0874c64665f13457eb99835774a/src/evaluation) uses one `gpt-4.1-mini` judge at temperature 0. Invalid judge replies exclude the affected questions.
- Choose a model endpoint whose context window can fit the full conversation and the answer. Start with `--limit 1` to evaluate one conversation.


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

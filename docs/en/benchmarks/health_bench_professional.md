# HealthBench Professional


## Overview

HealthBench Professional tests how well models respond to requests from clinicians.

## Task Description

- **Task Type**: Medical conversation and professional task completion
- **Input**: A conversation ending with a clinician's request
- **Output**: The next assistant response
- **Domain**: Clinical consultation, medical writing, and research

## Key Features

- Physicians wrote the scoring criteria for each conversation.
- Criteria can award points for useful clinical content or deduct points for errors.

## Evaluation Notes

- The report shows the rubric score and a length-adjusted primary score. The adjustment subtracts 0.0147 per 500 characters above 2,000 and gives the corresponding bonus below 2,000. Scores are averaged before clipping to [0, 1].
- To match the [OpenAI reference configuration](https://github.com/openai/simple-evals/blob/652c89d0ca9df547706735883097e9537d40dc47/simple_evals.py), use one `gpt-5.4-2026-03-05` judge with `openai_responses_api` and `generation_config.reasoning_effort='low'`. Results can vary with the judge.


## Properties

| Property | Value |
|----------|-------|
| **Benchmark Name** | `health_bench_professional` |
| **Dataset ID** | [evalscope/HealthBench-Professional](https://modelscope.cn/datasets/evalscope/HealthBench-Professional/summary) |
| **Paper** | N/A |
| **Tags** | `Knowledge`, `Medical`, `QA` |
| **Metrics** | `overall_score_length_adjusted`, `overall_score` |
| **Default Shots** | 0-shot |
| **Evaluation Split** | `test` |
| **Aggregation** | `clipped_mean` |


## Data Statistics

| Metric | Value |
|--------|-------|
| Total Samples | 525 |
| Prompt Length (Mean) | 2278.55 chars |
| Prompt Length (Min/Max) | 11 / 30248 chars |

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
    --datasets health_bench_professional \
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
    datasets=['health_bench_professional'],
    judge={'strategy': 'llm', 'models': [{'model_id': 'YOUR_JUDGE_MODEL'}]},
    limit=10,  # Remove this line for formal evaluation
)

run_task(task_cfg=task_cfg)
```

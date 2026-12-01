# HealthBench Professional


## Overview

HealthBench Professional evaluates model responses to questions and tasks from clinicians. The public benchmark contains 525 conversations with physician-written rubrics.

## Task Description

- **Task Type**: Medical conversation and professional task completion
- **Input**: The original conversation ending in a request from a clinician
- **Output**: The next assistant response
- **Domain**: Clinical consultation, medical writing, and research

## Key Features

- The ModelScope mirror contains all 525 public examples with the original conversations and rubric criteria.
- Physician responses and benchmark canary strings are excluded from the model and judge prompts.

## Evaluation Notes

- The judge marks each criterion as met or unmet. Add the points for all met criteria, including negative points.
  Divide that total by the sum of all positive points in the rubric.
- The primary score subtracts 0.0147 for every 500 final-answer characters above 2,000, with the corresponding bonus for shorter answers. Both scores are averaged over examples before clipping to [0, 1].
- For the [public OpenAI reference configuration](https://github.com/openai/simple-evals/blob/652c89d0ca9df547706735883097e9537d40dc47/simple_evals.py), configure one judge with model ID `gpt-5.4-2026-03-05`, evaluation type `openai_responses_api`, and `generation_config.reasoning_effort` set to `low`.
- A judge failure excludes the sample. Results with other judge models can differ from the OpenAI results.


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

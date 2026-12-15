# Project Eval

## Overview
Evaluate externally generated business-agent eval sets against the end-state checks their harness reports.

## Task Description
- **Task Type**: Business-agent conversation with optional multi-turn user scripts.
- **Input**: A JSONL task with a required question, optional user messages and checks.
- **Output**: Agent reply and end-state check evidence.
- **Domain**: Enterprise business agents with local or remote business state.

## Key Features
- Consumes externally authored eval sets; EvalScope does not read project source.
- The harness executes the declared checks and reports structured results.

## Evaluation Notes
- Metric: task_pass.
- A failed check scores 0; missing evidence leaves the sample out of the pass rate.


## Properties

| Property | Value |
|----------|-------|
| **Benchmark Name** | `project_eval` |
| **Dataset ID** | `project_eval` |
| **Paper** | N/A |
| **Tags** | `Agent` |
| **Metrics** | `task_pass` |
| **Default Shots** | 0-shot |
| **Evaluation Split** | `N/A` |


## Data Statistics

*Statistics not available.*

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
    --datasets project_eval \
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
    datasets=['project_eval'],
    judge={'strategy': 'llm', 'models': [{'model_id': 'YOUR_JUDGE_MODEL'}]},
    limit=10,  # Remove this line for formal evaluation
)

run_task(task_cfg=task_cfg)
```

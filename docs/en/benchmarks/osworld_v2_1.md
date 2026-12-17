# OSWorld 2.1


## Overview

OSWorld 2.1 tests whether a vision model can complete multi-step tasks on an Ubuntu desktop.

## Task Description

- **Task Type**: Desktop control
- **Input**: A task description and screenshots
- **Output**: One tool call per turn to control the desktop or ask the simulated user
- **Domain**: File management, spreadsheets, image editing and web research

## Key Features

- Start with five desktop tasks on the shared OSWorld-Verified E2B template. No local Docker or image build is needed.
- The official 82-task `offline` and 108-task `all` lists are available for separately provisioned environments.
- Each attempt starts on a fresh desktop. Set `task_ids` to select tasks and `agent_config.max_steps` to change the 50-turn limit per phase.

## Evaluation Notes

- Official task evaluators check the final desktop state and award 0–1 points. The report averages valid rewards.
- Report the subset, step budget and number of valid tasks. The shared template alone cannot run all 108 tasks.
- Some tasks require additional apps, disk space, a simulator, judges or self-hosted websites, even in the offline list.
- Install `e2b>=2.63.0` and use a vision model with function calling. Allow one E2B sandbox for the official evaluator plus one per active desktop.
- Request access to both ModelScope datasets and sign in. [Setup guide](../third_party/osworld_v2_1.md).


## Properties

| Property | Value |
|----------|-------|
| **Benchmark Name** | `osworld_v2_1` |
| **Dataset ID** | [evalscope/osworld_v2_tasks](https://modelscope.cn/datasets/evalscope/osworld_v2_tasks/summary) |
| **Paper** | N/A |
| **Tags** | `Agent`, `FunctionCalling`, `MultiModal`, `MultiTurn` |
| **Metrics** | `reward` |
| **Default Shots** | 0-shot |
| **Evaluation Split** | `test` |


## Data Statistics

| Metric | Value |
|--------|-------|
| Total Samples | 5 |
| Prompt Length (Mean) | 549 chars |
| Prompt Length (Min/Max) | 234 / 776 chars |

## Sample Example

*Sample example not available.*

## Prompt Template

**Prompt Template:**
```text
{question}
```

## Extra Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `task_ids` | `list` | `None` | Three-digit task IDs in the selected subset. |

## Usage

### Using CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets osworld_v2_1 \
    --agent-config '{"mode":"native","strategy":"function_calling","max_steps":50}' \
    --limit 10  # Remove this line for formal evaluation
```

### Using Python

```python
from evalscope import TaskConfig, run_task
from evalscope.api.agent import NativeAgentConfig

task_cfg = TaskConfig(
    model='YOUR_MODEL',
    api_url='OPENAI_API_COMPAT_URL',
    api_key='EMPTY_TOKEN',
    datasets=['osworld_v2_1'],
    agent_config=NativeAgentConfig(
        strategy='function_calling',
        max_steps=50,
    ),
    dataset_args={
        'osworld_v2_1': {
            # extra_params: {}  # uses default extra parameters
        }
    },
    limit=10,  # Remove this line for formal evaluation
)

run_task(task_cfg=task_cfg)
```

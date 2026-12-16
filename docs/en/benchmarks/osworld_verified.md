# OSWorld-Verified


## Overview

OSWorld-Verified evaluates how well a visual agent completes tasks on a real Ubuntu desktop.
Each episode uses a fresh E2B sandbox and the upstream OSWorld evaluator.

## Task Description

- **Task Type**: Interactive desktop control
- **Input**: A task instruction and a 1920 × 1080 screenshot after each action
- **Output**: One structured desktop tool call per turn, ending with DONE or FAIL
- **Domain**: Web browsing, office documents, development tools, media and operating system tasks

## Key Features

- The default split contains 312 tasks without a declared proxy or Google Drive requirement.
  It still needs network access for task assets and some websites.
- Select the `nogdrive` subset to include another 49 proxy-dependent tasks (361 total).
  Both subsets exclude the eight Google Drive tasks.
- The task definitions are pinned to [OSWorld](https://github.com/xlang-ai/OSWorld) commit `fc31a904`.
  These are v1 subsets and cannot be compared directly with full-suite or OSWorld 2.1 scores.

## Evaluation Notes

- The score is the mean official reward, including fractional credit. Invalid sessions are excluded.
  FAIL can earn credit on infeasible tasks. Setup or transport errors never generate FAIL.
- Use a vision model with native function calling. The default budget is 50 turns.
- Prepare the [E2B runner](https://github.com/e2b-dev/osworld-e2b) and set `OSWORLD_ROOT` and `E2B_API_KEY`.
  The `nogdrive` subset also requires `PROXY_CONFIG_FILE`.
- See the [setup and validation guide](https://github.com/modelscope/evalscope/blob/main/docs/en/third_party/osworld_verified.md).


## Properties

| Property | Value |
|----------|-------|
| **Benchmark Name** | `osworld_verified` |
| **Dataset ID** | [OSWorld](https://github.com/xlang-ai/OSWorld) |
| **Paper** | N/A |
| **Tags** | `Agent`, `FunctionCalling`, `MultiModal`, `MultiTurn` |
| **Metrics** | `reward` |
| **Default Shots** | 0-shot |
| **Evaluation Split** | `test` |


## Data Statistics

| Metric | Value |
|--------|-------|
| Total Samples | 312 |
| Prompt Length (Mean) | 167.14 chars |
| Prompt Length (Min/Max) | 36 / 769 chars |

## Sample Example

**Subset**: `default`

```json
{
  "input": [
    {
      "id": "e06fcf8a",
      "content": "Can you make Bing the main search engine when I look stuff up on the internet?"
    }
  ],
  "target": "1",
  "id": 0,
  "group_id": 0,
  "tools": [
    {
      "name": "desktop",
      "description": "Perform one desktop action. Use absolute screenshot pixel coordinates. DRAG_TO starts at the current pointer. SCROLL dy is positive up, negative down. Use key names like enter, ctrl, tab, or HOTKEY keys [\"ctrl\",\"s\"]. Only provide the parameters listed for the selected action. MOVE_TO(x, y), CLICK(x, y), RIGHT_CLICK(x, y), DOUBLE_CLICK(x, y), DRAG_TO(x, y), MOUSE_DOWN(), MOUSE_UP(), SCROLL(dy), TYPING(text), PRESS(key), KEY_DOWN(key), KEY_UP(key), HOTKEY(keys), WAIT(), DONE(), FAIL()",
      "parameters": {
        "properties": {
          "action": {
            "type": "string",
            "enum": [
              "MOVE_TO",
              "CLICK",
              "RIGHT_CLICK",
              "DOUBLE_CLICK",
              "DRAG_TO",
              "MOUSE_DOWN",
              "MOUSE_UP",
              "SCROLL",
              "TYPING",
              "PRESS",
              "... [TRUNCATED 6 more items] ..."
            ]
          },
          "x": {
            "type": "integer"
          },
          "y": {
            "type": "integer"
          },
          "dy": {
            "type": "integer"
          },
          "text": {
            "type": "string"
          },
          "key": {
            "type": "string"
          },
          "keys": {
            "type": "array",
            "items": {
              "type": "string"
            }
          }
        },
        "required": [
          "action"
        ]
      }
    }
  ],
  "metadata": {
    "domain": "chrome",
    "id": "bb5e4c0d-f964-439c-97b6-bdb9747de3f4",
    "proxy": false,
    "task_sha256": "810d924383e9723f8e59cef2ddf03a0ea4858cd40e1f2c801d4b110d6a4ae684",
    "subset": "default"
  }
}
```

*Note: Some content was truncated for display.*

## Prompt Template

**Prompt Template:**
```text
{question}
```

## Extra Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `task_ids` | `list` | `None` | Optional task UUIDs within the selected subset. |

## Usage

### Using CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets osworld_verified \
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
    datasets=['osworld_verified'],
    agent_config=NativeAgentConfig(
        strategy='function_calling',
        max_steps=50,
    ),
    dataset_args={
        'osworld_verified': {
            # extra_params: {}  # uses default extra parameters
        }
    },
    limit=10,  # Remove this line for formal evaluation
)

run_task(task_cfg=task_cfg)
```

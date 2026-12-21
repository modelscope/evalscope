# OSWorld-Verified


## Overview

OSWorld-Verified tests whether a model can use Ubuntu to edit documents, change settings and complete other everyday tasks.

## Task Description

- **Task Type**: Desktop control
- **Input**: A task instruction and desktop screenshots
- **Output**: One tool call per turn to click, type, use a shortcut or finish
- **Domain**: Browsers, office apps, coding, media and system settings

## Key Features

- Run 312 tasks by default, or 361 with a proxy and the `nogdrive` subset. Both sets exclude Google Drive.
- Task files and reference outputs come from ModelScope. Each task starts on a fresh E2B desktop. The default limit is 50 turns per task.

## Evaluation Notes

- The official evaluator checks the final desktop state. Scores average valid task rewards (0–1), including partial credit.
- If a task is impossible, only the `FAIL` action earns credit.
- Install `e2b>=2.63.0` and use a vision model with function calling. An E2B key with at least two sandbox slots is required.
- EvalScope prepares the official evaluator in a separate E2B sandbox and reuses it for the run. No local OSWorld or Docker is needed.
  [Try one task](../third_party/osworld_verified.md).


## Properties

| Property | Value |
|----------|-------|
| **Benchmark Name** | `osworld_verified` |
| **Dataset ID** | [xlangai/ubuntu_osworld_file_cache](https://modelscope.cn/datasets/xlangai/ubuntu_osworld_file_cache/summary) |
| **Paper** | N/A |
| **Tags** | `Agent`, `FunctionCalling`, `MultiModal`, `MultiTurn` |
| **Metrics** | `reward` |
| **Default Shots** | 0-shot |
| **Evaluation Split** | `test` |


## Data Statistics

| Metric | Value |
|--------|-------|
| Total Samples | 312 |
| Prompt Length (Mean) | 167.27 chars |
| Prompt Length (Min/Max) | 36 / 769 chars |

## Sample Example

**Subset**: `default`

```json
{
  "input": [
    {
      "id": "4a2739d1",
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

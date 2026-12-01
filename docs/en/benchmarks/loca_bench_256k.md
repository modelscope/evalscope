# LOCA-Bench 256K


## Overview

LOCA-Bench evaluates agents working in simulated applications as tool results expand the conversation context.
This adapter runs the official ReAct harness against the 256K configurations.

## Task Description

- **Task Type**: Multi-step agent tasks in simulated workplaces
- **Input**: A seeded environment, its task instructions, and its mock MCP tools
- **Output**: Task completion and a trajectory of model and tool messages
- **Domain**: Simulated administration, data analysis, finance, and commerce workflows

## Key Features

- The ModelScope `test` split contains all 75 official 256K configurations across 15 task families.
- The [pinned official harness](https://github.com/hkust-nlp/LOCA-bench/tree/8b6fac49d9edd92922593e703b74ea255357c3ec)
  creates environments and evaluates their final state.

## Evaluation Notes

- Configure `extra_params.harness_launcher` with the argv of a trusted launcher for the pinned official CLI in an
  isolated runtime. The launcher receives the `loca run` arguments and needs access to the per-sample working
  directory and a scoped OpenAI-compatible model endpoint. Keep the harness and its Python and terminal tools
  isolated from host files, credentials, and network services. Use a task-scoped model credential.
  Preinstall the harness dependencies and any MCP server packages before disabling outbound network access.
- For a smoke run, replace the example's API URL and key with the scoped relay, set `--limit 1`, and add the
  options below. In Python, pass the same subset and launcher in `TaskConfig.dataset_args`.

```bash
--dataset-args '{"loca_bench_256k":{"subset_list":["CanvasListTestS2LEnv"],"extra_params":{"harness_launcher":["/path/to/isolated-loca"],"max_tool_uses":8}}}'
```
- `extra_params.max_context_size` defaults to 262,144 tokens. Adjust it to the model's context window and allow
  memory and time for long tool results. The adapter runs the official ReAct strategy.
- The report uses the official per-task accuracy and the mean number of agent steps. Runtime and grading errors
  surface as evaluation errors.


## Properties

| Property | Value |
|----------|-------|
| **Benchmark Name** | `loca_bench_256k` |
| **Dataset ID** | [evalscope/LOCA-Bench-256K](https://modelscope.cn/datasets/evalscope/LOCA-Bench-256K/summary) |
| **Paper** | [Paper](https://arxiv.org/abs/2602.07962) |
| **Tags** | `Agent` |
| **Metrics** | `accuracy`, `steps` |
| **Default Shots** | 0-shot |
| **Evaluation Split** | `test` |


## Data Statistics

| Metric | Value |
|--------|-------|
| Total Samples | 75 |
| Prompt Length (Mean) | 33.93 chars |
| Prompt Length (Min/Max) | 25 / 42 chars |

**Per-Subset Statistics:**

| Subset | Samples | Prompt Mean | Prompt Min | Prompt Max |
|--------|---------|-------------|------------|------------|
| `CanvasArrangeExamS2LEnv` | 5 | 34 | 33 | 35 |
| `CanvasListTestS2LEnv` | 5 | 31 | 30 | 32 |
| `CourseAssistantS2LEnv` | 5 | 32 | 31 | 33 |
| `ABTestingS2LEnv` | 5 | 26 | 25 | 27 |
| `AcademicWarningS2LEnv` | 5 | 32 | 31 | 33 |
| `ApplyPhDEmailS2LEnv` | 5 | 30 | 29 | 31 |
| `MachineOperatingS2LEnv` | 5 | 33 | 32 | 34 |
| `SetConfCrDdlS2LEnv` | 5 | 29 | 28 | 30 |
| `ExcelMarketResearchS2LEnv` | 5 | 36 | 35 | 37 |
| `FilterLowSellingProductsS2LEnv` | 5 | 41 | 40 | 42 |
| `UpdateMaterialInventoryS2LEnv` | 5 | 40 | 39 | 41 |
| `WoocommerceNewWelcomeS2LEnv` | 5 | 38 | 37 | 39 |
| `WoocommerceStockAlertS2LEnv` | 5 | 38 | 37 | 39 |
| `NhlB2bAnalysisS2LEnv` | 5 | 31 | 30 | 32 |
| `PayableInvoiceCheckerS2LEnv` | 5 | 38 | 37 | 39 |

## Sample Example

**Subset**: `CanvasArrangeExamS2LEnv`

```json
{
  "input": [
    {
      "id": "fcf4d6bb",
      "content": "CanvasArrangeExamS2LEnv (seed 42)"
    }
  ],
  "id": 0,
  "group_id": 0,
  "subset_key": "CanvasArrangeExamS2LEnv",
  "metadata": {
    "configuration": {
      "name": "CanvasArrangeExamS2LEnv",
      "env_class": "gem.envs.canvas_arrange_exam_s2l.canvas_arrange_exam_s2l.CanvasArrangeExamS2LEnv",
      "env_params": {
        "seed": 42,
        "num_courses": 160,
        "canvas_exam_rate": 0.8,
        "email_exam_rate": 0.2
      },
      "mcp_servers": {
        "canvas": {
          "enabled": true,
          "type": "canvas",
          "params": {
            "data_dir": "{task_workspace}/local_db/canvas",
            "login_id": "rkelly27@mcp.com",
            "password": "student_password_123"
          }
        },
        "email": {
          "enabled": true,
          "type": "email",
          "params": {
            "data_dir": "{task_workspace}/local_db/emails",
            "email": "rkelly27@mcp.com",
            "password": "ronald_81q2O"
          }
        },
        "excel": {
          "enabled": true,
          "type": "excel",
          "params": {
            "excel_files_path": "{agent_workspace}"
          }
        },
        "filesystem": {
          "enabled": true,
          "type": "filesystem",
          "params": {
            "workspace_path": "{agent_workspace}"
          }
        },
        "python_execute": {
          "enabled": true,
          "type": "python_execute",
          "params": {
            "workspace_dir": "{agent_workspace}"
          }
        },
        "claim_done": {
          "enabled": true,
          "type": "claim_done",
          "params": {}
        },
        "memory": {
          "enabled": true,
          "type": "memory",
          "params": {
            "memory_file_path": "{agent_workspace}/memory/memory.json"
          }
        }
      }
    },
    "seed": 42
  }
}
```

## Prompt Template

*No prompt template defined.*

## Extra Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `harness_launcher` | `list` | `[]` | Argument vector of the trusted, isolated official LOCA CLI launcher. |
| `max_context_size` | `int` | `262144` | Context window passed to the official ReAct runner. |
| `max_tool_uses` | `int` | `500` | Maximum number of tool uses per episode. |
| `harness_timeout` | `int` | `3600` | Overall timeout in seconds for the per-sample harness process. |

## Usage

### Using CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets loca_bench_256k \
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
    datasets=['loca_bench_256k'],
    dataset_args={
        'loca_bench_256k': {
            # subset_list: ['CanvasArrangeExamS2LEnv', 'CanvasListTestS2LEnv', 'CourseAssistantS2LEnv']  # optional, evaluate specific subsets
            # extra_params: {}  # uses default extra parameters
        }
    },
    limit=10,  # Remove this line for formal evaluation
)

run_task(task_cfg=task_cfg)
```

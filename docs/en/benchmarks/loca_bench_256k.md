# LOCA-Bench 256K


## Overview

LOCA-Bench 256K tests whether agents can complete realistic multi-step tasks as tool outputs grow the conversation context.

## Task Description

- **Task Type**: Agent tasks in simulated applications
- **Input**: A task instruction and access to the application's tools
- **Output**: A completed task and its interaction history
- **Domain**: Education, administration, data analysis, finance, and commerce

## Key Features

- Uses the official 256K environment configurations and the ReAct strategy, which alternates model decisions and tool calls.
- The official runner creates each environment, provides its tools, and grades the final state.

## Evaluation Notes

- The report shows official task accuracy and average agent steps.
- Install `evalscope[sandbox]` and build the Docker image from EvalScope's repository root. The [official LOCA CLI](https://github.com/hkust-nlp/LOCA-bench/tree/8b6fac49d9edd92922593e703b74ea255357c3ec), Node.js, and MCP tools are installed in the image.
- Each task runs in its own ms-enclave sandbox. Use an OpenAI-compatible chat endpoint reachable from the sandbox with a task-scoped credential.

```bash
docker build -t evalscope-loca-bench:8b6fac4 evalscope/benchmarks/loca_bench_256k
```

For a smoke test, set `--limit 1` and add the option below. In Python, pass the same options in `TaskConfig.dataset_args`.

```bash
--dataset-args '{"loca_bench_256k":{"subset_list":["CanvasListTestS2LEnv"]}}'
```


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
      "id": "1fe48302",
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
| `max_context_size` | `int` | `262144` | Context window passed to the official ReAct runner. |
| `max_tool_uses` | `int` | `500` | Maximum number of tool uses per episode. |
| `harness_timeout` | `int` | `3600` | Overall timeout in seconds for the per-sample harness process. |

## Sandbox Configuration

This benchmark requires a sandbox environment for code execution.

```json
{
  "image": "evalscope-loca-bench:8b6fac4",
  "working_dir": "/workspace",
  "tools_config": [
    "shell_executor"
  ]
}
```

## Usage

### Using CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets loca_bench_256k \
    --sandbox '{"enabled": true}' \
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
    sandbox={'enabled': True},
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

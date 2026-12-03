# ProgramBench


## Overview

ProgramBench evaluates whether an agent can rebuild an existing program from its executable and documentation.
The official task catalog and grading tool are from [ProgramBench](https://github.com/facebookresearch/ProgramBench).

## Task Description

- **Task Type**: Cleanroom program reconstruction
- **Input**: A reference executable and bundled documentation in an offline sandbox
- **Output**: Source code and a compile script that produces the reconstructed executable
- **Domain**: Software engineering across command-line and terminal programs

## Key Features

- 200 official tasks loaded from ProgramBench 1.2.5, with image tag `task_cleanroom_v6`.
- EvalScope's native Bash agent runs as the task image's unprivileged `agent` user and can execute the reference
  without reading its binary. EvalScope exports the workspace to the official grader.
- A second remote sandbox runs the official compilation and test containers. The evaluation client can run on ARM.

## Evaluation Notes

- `resolved` is the primary metric. A task is resolved when all its active, non-ignored tests pass.
  `test_pass_rate` captures partial progress. Both metrics are averaged across evaluated tasks.
  Infrastructure failures are excluded.
- Install `evalscope[programbench]` and enable the E2B sandbox engine with either the official endpoint or Aliyun.
- Set `extra_params.grader_template` to a remote x86-64 sandbox template that can run Docker containers,
  with Docker running and a Python environment containing `programbench==1.2.5`.
  Set `extra_params.grader_python` to that environment's Python executable if it differs from `python3`.
  Aliyun Agent Sandbox requires the second-generation runtime for Docker inside the grader sandbox.
- The grader needs access to the task image registry and test dependencies. Aliyun uses the migrated ACR image.
  EvalScope downloads the pinned official test archives and uploads them only to the grading sandbox.
- Source archives and detailed evaluator reports are saved in the run's `artifacts/programbench` directory.

For example, with provider credentials configured as described in the
[sandbox guide](https://evalscope.readthedocs.io/en/latest/user_guides/sandbox.html#e2b):

```python
import os

from evalscope import TaskConfig, run_task

run_task(TaskConfig(
    model='qwen3.8-flash',
    eval_type='openai_api',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    datasets=['programbench'],
    sandbox={'enabled': True, 'engine': 'e2b'},
    dataset_args={'programbench': {'extra_params': {
        'instance_id': 'ajeetdsouza__zoxide.67ca1bc',
        'grader_template': 'YOUR_GRADER_TEMPLATE',
    }}},
))
```


## Properties

| Property | Value |
|----------|-------|
| **Benchmark Name** | `programbench` |
| **Dataset ID** | [programbench/ProgramBench-Tests](https://modelscope.cn/datasets/programbench/ProgramBench-Tests/summary) |
| **Paper** | [Paper](https://arxiv.org/abs/2605.03546) |
| **Tags** | `Agent`, `Coding` |
| **Metrics** | `test_pass_rate`, `resolved` |
| **Default Shots** | 0-shot |
| **Evaluation Split** | `test` |


## Data Statistics

| Metric | Value |
|--------|-------|
| Total Samples | 200 |
| Prompt Length (Mean) | 657 chars |
| Prompt Length (Min/Max) | 657 / 657 chars |

## Sample Example

**Subset**: `default`

```json
{
  "input": [
    {
      "id": "f2eb030e",
      "content": "Reimplement the program independently using its observable behavior and bundled documentation.\n\nThe reference program is ./executable in /workspace. Use its normal interface and read the bundled documentation.\nThe sandbox is offline. Use only ... [TRUNCATED 173 chars] ... ace its execution.\n\nWrite your source files in /workspace. Provide ./compile.sh in that directory. It must build a fresh ./executable\nfrom your submission without internet access. When your implementation is ready, end with a final response.\n"
    }
  ],
  "target": "",
  "id": 0,
  "group_id": 0,
  "tools": [
    {
      "name": "bash",
      "description": "Execute a bash command inside the sandbox environment. Returns the combined stdout / stderr output of the command.",
      "parameters": {
        "properties": {
          "command": {
            "type": "string",
            "description": "The bash command to execute."
          },
          "timeout": {
            "type": "number",
            "description": "Maximum execution time in seconds (default: 60).",
            "default": 60
          }
        },
        "required": [
          "command"
        ]
      }
    }
  ],
  "metadata": {
    "instance_id": "abishekvashok__cmatrix.5c082c6"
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
| `instance_id` | `str` | `None` | Optional exact official task identifier. |
| `grader_template` | `str` | `None` | Remote grading template with a running Docker daemon. |
| `grader_python` | `str` | `python3` | Python executable with the pinned ProgramBench package. |
| `grader_timeout` | `int` | `1800` | Maximum seconds for the grading command. |

## Usage

### Using CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets programbench \
    --agent-config '{"mode":"native","strategy":"function_calling","max_steps":200}' \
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
    datasets=['programbench'],
    agent_config=NativeAgentConfig(
        strategy='function_calling',
        max_steps=200,
    ),
    dataset_args={
        'programbench': {
            # extra_params: {}  # uses default extra parameters
        }
    },
    limit=10,  # Remove this line for formal evaluation
)

run_task(task_cfg=task_cfg)
```

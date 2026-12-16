# ProgramBench


## Overview

[ProgramBench](https://github.com/facebookresearch/ProgramBench) evaluates whether an agent can rebuild a program
from its observable behavior and documentation.

## Task Description

- **Task Type**: Cleanroom program reconstruction
- **Input**: An execute-only reference program and its documentation
- **Output**: Source files and a `compile.sh` script that builds the replacement executable
- **Domain**: Command-line and terminal software

## Key Features

- 200 official tasks from ProgramBench 1.2.5.
- The native Bash agent runs offline. The official evaluator compiles and tests its submission in a separate remote sandbox.

## Evaluation Notes

- `resolved` is the primary metric and measures the share of tasks that pass all scored tests.
  `test_pass_rate` averages the share of tests passed per task.
- Test archives load from ModelScope by default. Set `dataset_hub='huggingface'` to use the upstream repository.
- Install `evalscope[programbench]` and set `TaskConfig.sandbox.engine='e2b'` for official E2B or Aliyun Agent Sandbox.
  See the [sandbox guide](https://evalscope.readthedocs.io/en/latest/user_guides/sandbox.html#programbench-e2b)
  to configure the remote grading template.


## Properties

| Property | Value |
|----------|-------|
| **Benchmark Name** | `programbench` |
| **Dataset ID** | [evalscope/ProgramBench-Tests](https://modelscope.cn/datasets/evalscope/ProgramBench-Tests/summary) |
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
      "id": "f417bd99",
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

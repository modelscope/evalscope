# NL2RepoBench


## Overview

[NL2RepoBench](https://github.com/multimodal-art-projection/NL2RepoBench) evaluates whether coding agents can
build a Python repository from a natural-language specification and an empty project directory.

## Task Description

- **Task Type**: Repository generation with a native Bash agent
- **Input**: An upstream project specification in `start.md`
- **Output**: The completed Python source tree
- **Domain**: Python libraries

## Key Features

- The EvalScope pilot covers `aiofiles`, `justext`, and `python-slugify`. The ModelScope index catalogs all 104
  upstream tasks. Each repository is a named subset with its own prediction cache.
- The agent reads the specification from the pinned upstream Git revision. Hidden tests run in a separate sandbox.

## Evaluation Notes

- `test_pass_rate` divides the number of passed hidden tests by the expected test count for the repository.
  `resolved` requires all expected tests to pass. The grader imports the submitted source directly and runs the
  task's original hidden tests. Tests still run when the package entry point is missing, and the grader prevents
  fallback to an installed version of the package. The upstream workflow also runs an editable install.
- Collection errors are reported separately from individual test failures. A submission that reaches the pytest
  time limit scores zero. Failures to start the grader or retrieve its report leave the score unavailable.
- The grading image protects hidden test sources and leaves required test resources writable. The outer process
  records the unprivileged pytest run and checks its structured results against the terminal counts and exit status.
  Pytest imports the submission in the same Python process as the tests, so these checks cover ordinary model submissions.
- Install `evalscope[sandbox]`, enable the E2B sandbox engine, and set `extra_params.grader_template` to a template
  with a running x86-64 Docker daemon. It can pull the pinned image from GHCR or use a preloaded copy with the same
  Docker image ID. The inference environment uses the provider's `base` template by default and runs offline.
- Set shared `sandbox_timeout` and `env_vars` in `sandbox.default_config`. Set CPU, memory and disk when building
  the E2B templates. The coding environment accepts `interpreter` and `expected_duration` in
  `agent_config.environment_extra`; use `agent_config.command_timeout` for the Bash tool's default timeout.


## Properties

| Property | Value |
|----------|-------|
| **Benchmark Name** | `nl2repobench` |
| **Dataset ID** | [evalscope/NL2RepoBench-Index](https://modelscope.cn/datasets/evalscope/NL2RepoBench-Index/summary) |
| **Paper** | [Paper](https://proceedings.mlr.press/v306/ding26j.html) |
| **Tags** | `Agent`, `Coding` |
| **Metrics** | `test_pass_rate`, `resolved` |
| **Default Shots** | 0-shot |
| **Evaluation Split** | `test` |


## Data Statistics

| Metric | Value |
|--------|-------|
| Total Samples | 3 |
| Prompt Length (Mean) | 263.33 chars |
| Prompt Length (Min/Max) | 259 / 266 chars |

**Per-Subset Statistics:**

| Subset | Samples | Prompt Mean | Prompt Min | Prompt Max |
|--------|---------|-------------|------------|------------|
| `aiofiles` | 1 | 265 | 265 | 265 |
| `justext` | 1 | 259 | 259 | 259 |
| `python-slugify` | 1 | 266 | 266 | 266 |

## Sample Example

**Subset**: `aiofiles`

```json
{
  "input": [
    {
      "id": "8a63130e",
      "content": "Implement the complete Python project described in start.md in the current working directory. Read start.md with Bash and put the aiofiles implementation under src/aiofiles. The coding sandbox is offline. End with a final response once your implementation is ready."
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
  "subset_key": "aiofiles",
  "metadata": {
    "instance_id": "aiofiles"
  }
}
```

## Prompt Template

**Prompt Template:**
```text
{question}
```

## Extra Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `instance_id` | `str` | `None` | Legacy alias for selecting one subset. |
| `agent_template` | `str` | `base` | Clean E2B Python agent template. |
| `grader_template` | `str` | `None` | E2B template with a running Docker daemon. |
| `grader_timeout` | `int` | `600` | Time limit in seconds for the hidden pytest run and for pulling the image. |

## Usage

Set `E2B_API_KEY` and `DASHSCOPE_API_KEY` in the environment to run these examples on official E2B.
Use `dataset_args.nl2repobench.subset_list` to select repositories by name. The limit applies per subset.

### Using CLI

```bash
evalscope eval \
    --model qwen3.8-flash \
    --api-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
    --api-key "$DASHSCOPE_API_KEY" \
    --datasets nl2repobench \
    --sandbox '{"enabled":true,"engine":"e2b"}' \
    --dataset-args '{"nl2repobench":{"extra_params":{"grader_template":"e2b-with-docker"}}}' \
    --agent-config '{"mode":"native","max_steps":25}' \
    --generation-config '{"temperature":0.0,"max_tokens":6144,"extra_body":{"enable_thinking":false}}' \
    --limit 1
```

### Using Python

```python
import os

from evalscope import TaskConfig, run_task

run_task(TaskConfig(
    model='qwen3.8-flash',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    datasets=['nl2repobench'],
    sandbox={'enabled': True, 'engine': 'e2b'},
    dataset_args={'nl2repobench': {'extra_params': {'grader_template': 'e2b-with-docker'}}},
    agent_config={'mode': 'native', 'max_steps': 25},
    generation_config={'temperature': 0.0, 'max_tokens': 6144, 'extra_body': {'enable_thinking': False}},
    limit=1,
))
```

# Terminal-Bench-4.1


## Overview

Terminal-Bench 4.1 evaluates agents on 66 challenging terminal tasks using the official Harbor harness. It is the
verifier-hardened revision of Terminal-Bench 4.0: the task set is unchanged, while verifiers, artifact sanitization,
and reproducibility were hardened. Tasks run in isolated environments and are scored by the official verifier.

## Task Description

- **Task Type**: Command-Line Agent Evaluation
- **Input**: Task instructions and an isolated runtime environment
- **Output**: Agent-produced artifacts and task completion, checked by the official verifier
- **Domain**: Software engineering, machine learning, security, science, and operations

## Key Features

- 66 tasks, unchanged from 4.0; all 66 task definitions were revised for verifier hardening
- Task definitions are mirrored to ModelScope (`evalscope/terminal-bench`, branch `v4.1.0`) in the official prebuilt
  form, so environments, verifiers, and Compose sidecars reference digest-pinned Docker Hub images
- 11 multi-container tasks and 3 tasks requiring an H100 GPU (`fp8-rmsnorm-gemm`, `jax-speedrun-gpu`,
  `math-eval-grader`)
- Separate verifier environments for all tasks
- Official agent timeout of 8 hours per task; task-specific CPU, memory, and verifier budgets

## Evaluation Notes

- Requires **Python>=3.12**, **Harbor>=0.28.0,<1.0.0**, and `pip install 'evalscope[terminal_bench]'`
- Loads the dataset from ModelScope and hands the snapshot's `tasks` directory to Harbor's local-path dataset loader,
  so no Harbor Hub account is required
- Scores are the mean of valid official verifier rewards (0/1); failed trials and invalid rewards are not valid scores
- Defaults to Docker and terminus-2; terminus-2 uses the configured EvalScope model, while external CLI agents use
  their own API credentials
- With E2B, Harbor imports the pinned images for single-container tasks and runs Docker Compose inside the sandbox
  for multi-container tasks. Leave `environment_kwargs.kwargs.prebuilt_template_id` unset so the separate verifier
  uses its official image. E2B requires excluding the GPU tasks.
- Full evaluation requires a Docker host with H100 GPU access and multi-container support
- Use `task_names` / `exclude_task_names` for explicit subsets and `repeats` for repeated trials; subset results are
  not comparable to a full 4.1 evaluation
- [Usage Example](https://evalscope.readthedocs.io/en/latest/third_party/terminal_bench.html)


## Properties

| Property | Value |
|----------|-------|
| **Benchmark Name** | `terminal_bench_v4_1` |
| **Dataset ID** | [evalscope/terminal-bench](https://modelscope.cn/datasets/evalscope/terminal-bench/summary) |
| **Paper** | N/A |
| **Tags** | `Coding` |
| **Metrics** | `accuracy` |
| **Default Shots** | 0-shot |
| **Evaluation Split** | `test` |


## Data Statistics

| Metric | Value |
|--------|-------|
| Total Samples | 66 |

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
| `environment_type` | `str` | `docker` | Environment type for running the benchmark. Choices: ['docker', 'daytona', 'e2b', 'modal'] |
| `agent_name` | `str` | `terminus-2` | Agent type to be used in Harbor. Only terminus-2 uses the evalscope model for inference; other agents (claude-code, codex, etc.) run as standalone CLI tools with their own API keys. Choices: ['oracle', 'terminus-2', 'claude-code', 'codex', 'qwen-coder', 'openhands', 'opencode', 'mini-swe-agent'] |
| `timeout_multiplier` | `float` | `1.0` | Timeout multiplier. If timeout errors occur, consider increasing this value. |
| `agent_timeout_sec` | `float` | `None` | Final agent timeout in seconds. Cannot be combined with agent_timeout_multiplier. |
| `verifier_timeout_sec` | `float` | `None` | Final verifier timeout in seconds. Cannot be combined with verifier_timeout_multiplier. |
| `agent_timeout_multiplier` | `float` | `None` | Agent timeout multiplier. Overrides timeout_multiplier for the agent phase. |
| `verifier_timeout_multiplier` | `float` | `None` | Verifier timeout multiplier. Overrides timeout_multiplier for the verifier phase. |
| `max_turns` | `int` | `None` | Maximum agent turns. None uses the Harbor agent default. |
| `environment_kwargs` | `dict` | `{}` | Extra kwargs passed to Harbor EnvironmentConfig. Supported keys: override_cpus, override_memory_mb, override_storage_mb, override_gpus, force_build, delete, env, etc. E2B provider options such as docker_host go under `kwargs`. Leave prebuilt_template_id unset to preserve the official verifier image. |
| `task_names` | `list` | `None` | Optional task directory names or glob patterns, e.g. bun-sourcemap-leak or ctr-*. |
| `exclude_task_names` | `list` | `None` | Optional task directory names or glob patterns to exclude, e.g. the GPU tasks of the CPU-only subset. |

## Usage

### Using CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets terminal_bench_v4_1 \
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
    datasets=['terminal_bench_v4_1'],
    dataset_args={
        'terminal_bench_v4_1': {
            # extra_params: {}  # uses default extra parameters
        }
    },
    limit=10,  # Remove this line for formal evaluation
)

run_task(task_cfg=task_cfg)
```

# Terminal-Bench-Science-0.1


## Overview

Terminal-Bench-Science 0.1 evaluates agents on 70 scientific research workflow tasks across five domains using the official Harbor harness.

## Task Description

- **Task Type**: Command-line agent evaluation
- **Input**: Scientific task instructions, datasets, and an isolated container environment
- **Output**: Research artifacts and task completion checked by the official separate verifier
- **Domain**: Life sciences, physical sciences, mathematical sciences, engineering sciences, and earth sciences

## Key Features

- Pinned to Harbor Hub release **0.1.0** with content-addressed task versions.
- 70 CPU-only tasks (0 GPU tasks), all using separate verifier environments, including 5 Docker Compose multi-container tasks.
- Task budgets inherit upstream settings (8-hour agent timeout, 1–4 CPUs, 2–16 GB RAM, 2–50 GB storage with a 10 GB median and 50 GB maximum on `terminal-bench-science/onsager-ising-lean`).

## Evaluation Notes

- Accuracy is the mean of valid official verifier rewards (0 or 1); failed trials and invalid rewards are excluded as errors.
- Requires Python 3.12+, Harbor 0.28.0 to below 1.0.0, and `pip install 'evalscope[terminal_bench]'`.
  The default setup uses Docker and terminus-2.
- Tasks build from Dockerfiles/Compose definitions rather than prebuilt images; on E2B, leave `environment_kwargs.kwargs.prebuilt_template_id` unset so Harbor preserves the separate verifier environment.
- Use `task_names` or `exclude_task_names` with Harbor Hub task names (for example `terminal-bench-science/symbolic-regression` or `terminal-bench-science/onsager-ising-lean`) for subset runs or lower-storage hosts.
- [Setup and usage](https://evalscope.readthedocs.io/en/latest/third_party/terminal_bench.html)


## Properties

| Property | Value |
|----------|-------|
| **Benchmark Name** | `terminal_bench_science_v0_1` |
| **Dataset ID** | [0.1.0](https://hub.harborframework.com/datasets/terminal-bench-science/terminal-bench-science/0.1.0) |
| **Paper** | N/A |
| **Tags** | `Coding` |
| **Metrics** | `accuracy` |
| **Default Shots** | 0-shot |
| **Evaluation Split** | `test` |


## Data Statistics

| Metric | Value |
|--------|-------|
| Total Samples | 70 |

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
| `task_names` | `list` | `None` | Optional Harbor task names or glob patterns, e.g. terminal-bench-science/symbolic-regression or terminal-bench-science/inverse-*. |
| `exclude_task_names` | `list` | `None` | Optional Harbor task names or glob patterns to exclude, e.g. terminal-bench-science/onsager-ising-lean for lower-storage environments. |

## Usage

### Using CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets terminal_bench_science_v0_1 \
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
    datasets=['terminal_bench_science_v0_1'],
    dataset_args={
        'terminal_bench_science_v0_1': {
            # extra_params: {}  # uses default extra parameters
        }
    },
    limit=10,  # Remove this line for formal evaluation
)

run_task(task_cfg=task_cfg)
```

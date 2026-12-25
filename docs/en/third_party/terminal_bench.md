# Terminal-Bench

## Introduction

Terminal-Bench is a command-line benchmark suite designed to evaluate AI agents on real-world multi-step terminal tasks. These tasks cover a wide range of scenarios from compilation and debugging to system administration, all executed in isolated containers. Each task is rigorously validated and automatically scored (0/1), aiming to push frontier models to prove they can not only answer questions but also take action.

EvalScope supports five versions:

- **`terminal_bench_v2`**: The original 89-task benchmark (Terminal-Bench 2.0).
- **`terminal_bench_v2_1`**: An improved iteration with 26 task fixes addressing bugs, timeout adjustments, and reward hacking prevention (Terminal-Bench 2.1, recommended).
- **`terminal_bench_v4`**: Terminal-Bench 4.0, pinned to upstream revision **4.0.0**, with 66 tasks and separate verifier environments. Results are not directly comparable to 2.0/2.1.
- **`terminal_bench_v4_1`**: Terminal-Bench 4.1, pinned to upstream revision **4.1.0** with the same 66 tasks and hardened verifiers. Task definitions are loaded from ModelScope instead of Harbor Hub.
- **`terminal_bench_science_v0_1`**: Terminal-Bench-Science 0.1, pinned to Harbor Hub release **0.1.0**, with 70 CPU-only scientific research tasks across five domains and separate verifier environments.

Links:

- Project Repository: [harbor](https://github.com/harbor-framework/harbor)
- Dataset (Hub): [terminal-bench-2](https://hub.harborframework.com/datasets/terminal-bench/terminal-bench-2/latest) | [terminal-bench-2-1](https://hub.harborframework.com/datasets/terminal-bench/terminal-bench-2-1/latest) | [terminal-bench 4.0](https://hub.harborframework.com/datasets/terminal-bench/terminal-bench/4) | [terminal-bench-science 0.1.0](https://hub.harborframework.com/datasets/terminal-bench-science/terminal-bench-science/0.1.0)
- Dataset (ModelScope, 4.1): [evalscope/terminal-bench](https://modelscope.cn/datasets/evalscope/terminal-bench) (branch `v4.1.0`)

## Requirements

```{important}
- **Python Version**: Must use **Python >= 3.12**.
- **Harbor Version**: Requires **Harbor >= 0.14.0, < 1.0.0** for 2.0/2.1/4.0, and **Harbor >= 0.28.0, < 1.0.0** for 4.1 and Science 0.1. Earlier versions cannot handle 4.0's sidecar artifacts and verifier collection hooks, and 4.1 / Science 0.1 need the newer provider options.
- **Docker Environment**: Docker is used by default for evaluation. Please ensure Docker Engine, Docker Compose, and the `docker` CLI are installed and available in the environment running EvalScope.
- **Network Connection**:
  - 2.0/2.1/4.0 and Science 0.1 download the dataset from Harbor Hub; 4.1 downloads it from ModelScope. Please ensure network connectivity.
  - Container building and runtime may require internet access to download dependencies. Ensure a stable network environment.
- **Model Requirements**: Only the `terminus-2` agent uses your configured model for inference. Other agents (claude-code, codex, etc.) are standalone CLI tools that use their own API keys.
```

## Installation

```bash
pip install --upgrade 'evalscope[terminal_bench]'
```

## Usage

Set the `DASHSCOPE_API_KEY` environment variable to your DashScope API key. The examples call a model service and may incur charges.

### Terminal-Bench 4.1

Task definitions are mirrored to ModelScope (`evalscope/terminal-bench`, branch `v4.1.0`) in the official prebuilt
form: environments, verifiers, and Compose sidecars reference digest-pinned Docker Hub images, so no local image build
is needed. EvalScope downloads the snapshot and hands its `tasks` directory to Harbor's local-path dataset loader.
The task set is the same 66 tasks as 4.0; 11 use Docker Compose and 3 require an H100 GPU.

```python
import os
from evalscope import TaskConfig, run_task

run_task(TaskConfig(
    model='qwen3-coder-plus',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.getenv('DASHSCOPE_API_KEY'),
    eval_type='openai_api',
    datasets=['terminal_bench_v4_1'],
    dataset_args={
        'terminal_bench_v4_1': {
            'extra_params': {
                'task_names': ['bun-sourcemap-leak'],
            },
        },
    },
    eval_batch_size=1,
))
```

Task filters match the task directory names in the snapshot, so use `bun-sourcemap-leak` or a glob such as
`ctr-*` rather than the `terminal-bench/` prefixed Hub name. Use `exclude_task_names` for a CPU-only run, for
example `['fp8-rmsnorm-gemm', 'jax-speedrun-gpu', 'math-eval-grader']`.

For `e2b`, Harbor imports the pinned images as templates for single-container tasks and runs Docker Compose inside
the sandbox for multi-container tasks. Leave `environment_kwargs.kwargs.prebuilt_template_id` unset. EvalScope rejects
it for 4.1 because Harbor can reuse the agent's template for the separate verifier, replacing the official verifier
image. Exclude the GPU tasks when running on E2B.

### Terminal-Bench 4.0

The default configuration loads all **66 tasks** from revision **4.0.0**. It uses Docker and `terminus-2`, inherits the official task resources and timeouts (8 hours for the agent), and uses Harbor's default turn limit (`max_turns=None`). All tasks use a separate verifier; 11 have Docker Compose services and 3 require an H100 GPU. A full run needs a Linux Docker host with H100 access, enough resources for concurrent services, and network access for dependencies.

For a local CPU smoke, explicitly select a task rather than relying on `limit` to exclude GPU or multi-container tasks:

```python
import os
from evalscope import TaskConfig, run_task

run_task(TaskConfig(
    model='qwen3-coder-plus',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.getenv('DASHSCOPE_API_KEY'),
    eval_type='openai_api',
    datasets=['terminal_bench_v4'],
    dataset_args={
        'terminal_bench_v4': {
            'extra_params': {
                'task_names': ['terminal-bench/bun-sourcemap-leak'],
            },
        },
    },
    eval_batch_size=1,
))
```

`task_names` accepts Harbor task names or glob patterns, such as `terminal-bench/ctr-*`. Filtering runs before EvalScope's shuffle, limit, repeats, and indexing. Remove `task_names` for all 66 tasks. Use `repeats=5` on `TaskConfig` for five independent trials per task; the report averages valid rewards. Subset results are debugging results, not a full benchmark score.

For Modal, install the extra and configure account credentials:

```bash
pip install --upgrade 'harbor[modal]>=0.14.0,<1.0.0'
modal token new
```

Then set `'environment_type': 'modal'` in `extra_params`. Harbor selects the task's GPU and manages separate verifier environments and Compose services. The account must have access to the requested resources.

To switch agents on the same model, follow the [single-task example](../user_guides/agent/execution.md). Set `agent_config` to `'codex'`, `'claude-code'`, `'dsh'` or `'terminus-2'` and select Docker or E2B with `sandbox`. Harbor prepares the task environment and runs the official tests. By default, EvalScope runs the first three CLIs in that environment.
Use `eval_type='mock_llm'` to avoid creating an unused EvalScope API client, set `model` to a model supported by the selected CLI, and configure its credentials before starting EvalScope. The model name is still forwarded to Harbor; `api_url` and `api_key` do not configure the external CLI.

### Terminal-Bench 2.0 / 2.1

Run five Terminal-Bench 2.1 tasks one at a time with Docker and `terminus-2` to check that the agent can work in the container and receive a score. Each task uses its default resources and timeouts.

```python
import os
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    model='qwen3-coder-plus',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.getenv('DASHSCOPE_API_KEY'),
    eval_type='openai_api',
    datasets=['terminal_bench_v2_1'],
    eval_batch_size=1,
    limit=5,
)
run_task(task_cfg)
```

For version 2.0, replace `terminal_bench_v2_1` with `terminal_bench_v2`. Remove `limit=5` to run all tasks in the selected version.

### Terminal-Bench-Science 0.1

`terminal_bench_science_v0_1` loads all **70 CPU-only scientific research tasks** across five domains (life, physical,
mathematical, engineering, and earth sciences) from the pinned Harbor Hub release **0.1.0**
(`terminal-bench-science/terminal-bench-science`). It requires **Harbor >= 0.28.0, < 1.0.0**, uses Docker and
`terminus-2` by default, inherits upstream task timeouts (8 hours for the agent), and uses Harbor's default turn limit
(`max_turns=None`).

All 70 tasks run with separate verifier environments and build from task Dockerfiles or Compose files rather than
prebuilt images:

- **Compose**: 5 tasks use Docker Compose multi-container setups (requiring Docker Compose on Docker hosts; on E2B,
  Harbor auto-detects Compose for the agent sandbox via Docker-in-Docker, but this auto-detection does not carry over
  to a separately built verifier).
- **Compute & storage limits**: 0 GPU tasks, 1–4 CPUs, 2–16 GB RAM, and **2–50 GB storage** (median **10 GB**; the
  largest task is `terminal-bench-science/onsager-ising-lean` at **50 GB**). On smaller-storage hosts or cloud
  sandboxes with tight disk limits, use `exclude_task_names` to skip large tasks.

For a quick single-task smoke check with Docker and `terminus-2`:

```python
import os
from evalscope import TaskConfig, run_task

run_task(TaskConfig(
    model='qwen3-coder-plus',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.getenv('DASHSCOPE_API_KEY'),
    eval_type='openai_api',
    datasets=['terminal_bench_science_v0_1'],
    dataset_args={
        'terminal_bench_science_v0_1': {
            'extra_params': {
                'task_names': ['terminal-bench-science/symbolic-regression'],
            },
        },
    },
    eval_batch_size=1,
))
```

To verify the container build and separate verifier without calling a model API, set `'agent_name': 'oracle'` in
`extra_params` together with `eval_type='mock_llm'`.

Both `task_names` and `exclude_task_names` match Harbor Hub task names (`terminal-bench-science/<slug>`) or glob
patterns. For example, to exclude the 50 GB task on a lower-storage host:

```python
dataset_args = {
    'terminal_bench_science_v0_1': {
        'extra_params': {
            'exclude_task_names': ['terminal-bench-science/onsager-ising-lean'],
        },
    },
}
```

For `e2b`, leave `environment_kwargs.kwargs.prebuilt_template_id` unset. EvalScope rejects it for Science 0.1 for the
same reason as 4.1: Harbor can otherwise reuse the agent template for the separate verifier, replacing the official
verifier environment.

In addition, E2B's default Dockerfile parser rejects multi-stage builds with multiple `FROM` stages (6 agent builds and
3 separate verifier builds in release 0.1.0, for example `terminal-bench-science/ont-tn-qc` on the agent side and
`terminal-bench-science/masked-spherical-remap` on the verifier side; Compose auto-detection on an agent does not cover
a separately built verifier). Set `environment_kwargs={'kwargs': {'docker_host': True}}` to build both the agent and
separate verifier with Docker inside the E2B sandbox, or exclude those tasks with `exclude_task_names`:

```python
dataset_args = {
    'terminal_bench_science_v0_1': {
        'extra_params': {
            'environment_type': 'e2b',
            'environment_kwargs': {'kwargs': {'docker_host': True}},
            # Or omit docker_host and exclude multi-stage tasks, e.g.:
            # 'exclude_task_names': [
            #     'terminal-bench-science/ont-tn-qc',
            #     'terminal-bench-science/masked-spherical-remap',
            # ],
        },
    },
}
```

## Parameter Description

To change the environment or timeouts, set `extra_params` for the selected version under `dataset_args`. For example, add `dataset_args={'terminal_bench_v2_1': {'extra_params': {'max_turns': 100}}}` to the `TaskConfig` above to allow up to 100 turns per task in version 2.1.

- `environment_type` (str): The environment type for running the benchmark. Default is `docker`. Supports `docker`, `daytona`, `e2b`, `modal`.
- `agent_name` (legacy) selects a Harbor agent and defaults to `terminus-2`. Harbor’s own CLIs use their respective credentials. For new runs, select the Harbor implementation with `agent_config='harbor:codex'` and omit `agent_name`.
- `timeout_multiplier` (float): Timeout multiplier. Default is 1.0.
- `agent_timeout_sec` / `verifier_timeout_sec` (float): Final phase timeout in seconds. An absolute timeout is not
  multiplied again by `timeout_multiplier`.
- `agent_timeout_multiplier` / `verifier_timeout_multiplier` (float): Per-phase multiplier overriding the global
  multiplier. Do not set a phase multiplier together with that phase's absolute timeout.
- `max_turns` (int or None): Maximum interaction turns. Defaults to 200 for 2.0/2.1 and None (Harbor default) for 4.0/4.1 and Science 0.1.
- `task_names` (list, 4.0/4.1/Science 0.1): Optional task names or glob patterns. Defaults to None, loading all tasks. 4.0 matches Harbor Hub names (`terminal-bench/<slug>`); 4.1 matches snapshot task directory names (`<slug>`); Science 0.1 matches Harbor Hub names (`terminal-bench-science/<slug>`).
- `exclude_task_names` (list, 4.1/Science 0.1): Optional task names or glob patterns to exclude, e.g. GPU tasks in 4.1 (`<slug>`) or high-storage tasks in Science 0.1 (`terminal-bench-science/<slug>`).
- `environment_kwargs` (dict): Extra kwargs passed to Harbor `EnvironmentConfig` for container resource limits. Supported keys: `override_cpus`, `override_memory_mb`, `override_storage_mb`, `override_gpus`, `force_build`, `delete`, `env`, etc. Provider options such as E2B's `docker_host` go under `kwargs` and require Harbor >= 0.28.0.

`override_storage_mb` is only effective when the Docker storage driver and host filesystem support container quotas.
Container builds and verifier scripts may download dependencies; configure any approved mirror or proxy with
`environment_kwargs.env`. EvalScope does not infer infrastructure failure from verifier output: a verifier that writes
a valid reward of `0` is still scored as a model failure.

## Result Example

The terminal report displays `terminal_bench_v2_1` as `Terminal-Bench-2.1`. If all five tasks in the example receive valid scores and one passes, the result looks like this.

| Model | Dataset | Metric | Subset | Num | Correct | Score |
| --- | --- | --- | --- | ---: | ---: | ---: |
| qwen3-coder-plus | Terminal-Bench-2.1 | Accuracy ↑ | test | 5 | 1 | 20% |

`Num` counts the tasks included in the score. A verifier reward of 0 counts as a failed task and stays in the denominator. If a trial encounters an error or has no valid score, check its records under `outputs/<timestamp>/trials/`. The summary is in the same run’s `reports/` directory.

## Troubleshooting

1. **Docker Connection Failed**: Please check if Docker Desktop or Docker Engine is running and the current user has permission to access the Docker socket.
2. **Docker CLI Not Found**: If EvalScope runs inside a container, mounting `/var/run/docker.sock` is not enough. The container also needs the `docker` command-line client installed.
3. **Dataset Download Failed**: 2.0/2.1/4.0 and Science 0.1 download the dataset via Harbor Hub and 4.1 via ModelScope. Please check network connectivity or configure a proxy.
4. **Python Version Error**: If you encounter syntax errors or package compatibility issues, please confirm you are using Python 3.12+.

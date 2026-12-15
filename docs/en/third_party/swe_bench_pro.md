# SWE-bench_Pro

## Introduction

[SWE-bench_Pro](https://github.com/scaleapi/SWE-bench_Pro-os) is a more challenging benchmark built by Scale AI on top of SWE-bench, designed to evaluate LLMs / agents on **long-horizon, multilingual, real-world** software engineering tasks. Given a codebase and an issue description, the model drives a multi-turn agent loop inside a per-instance Docker container, autonomously exploring the repository, editing source files and submitting a patch that must pass the hidden unit tests.

Choose Pro for multi-turn repairs across languages. To reproduce a Verified or Lite result, use the [matching SWE-bench dataset](swe_bench.md). The tasks and test environments differ.

## Task Description

- **Task type**: Automated software engineering / bug fixing (agentic)
- **Input**: GitHub issue description (`problem_statement`)
- **Output**: Code patch in unified-diff format, collected after autonomous editing
- **Languages**: Multiple (`repo_language` field; e.g. JavaScript/TypeScript, Python, Go)

## Key Features

The model edits a repository in a separate container for each issue. Its patch must fix designated failing tests and keep designated passing tests green. Docker pulls the images on demand without a local build.

## Install Dependencies

SWE-bench_Pro uses Docker to ensure reproducibility.

1. **Install Docker**: see the [Docker Installation Guide](https://docs.docker.com/engine/install/).
2. **Linux users**: follow the [post-installation steps](https://docs.docker.com/engine/install/linux-postinstall/) so you don't need `sudo` every time.
3. Install Python dependencies:

```bash
pip install 'evalscope[sandbox]'
```

`evalscope[sandbox]` installs [`ms-enclave`](https://pypi.org/project/ms-enclave/) and the docker SDK.

```{note}
On the first run, EvalScope will pull each instance's image from DockerHub on demand (~1–4 GB per image) and auto-clone `scaleapi/SWE-bench_Pro-os` into `~/.cache/evalscope/swe_bench_pro/SWE-bench_Pro-os` (pinned to commit `ca10a60`) for per-instance `run_script.sh`, `parser.py`, and Dockerfiles.

Make sure you have enough disk space and a stable network.
```

## Run Example

Set `DASHSCOPE_API_KEY` and check that your host can allocate the resources below to one container. This example runs one issue with a budget of 250 agent steps and a separate 1,800-second test timeout.

```python
import os
from evalscope import TaskConfig, run_task
from evalscope.api.agent import NativeAgentConfig
from evalscope.config import SandboxTaskConfig

task_cfg = TaskConfig(
    model='qwen3.8-flash',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    datasets=['swe_bench_pro'],
    agent_config=NativeAgentConfig(max_steps=250, command_timeout=60),
    dataset_args={'swe_bench_pro': {'extra_params': {'eval_timeout': 1800}}},
    sandbox=SandboxTaskConfig(default_config={
        'platform': 'linux/amd64',
        'memory_limit': '12g',
        'cpu_limit': 4.0,
    }),
    eval_batch_size=1,
    limit=1,
)
run_task(task_cfg)
```

Accuracy reports the fraction of issues resolved. For failed cases, check the patch and logs to distinguish test failures from environment setup errors.

Intermediate artifacts are saved under `outputs/<timestamp>/swe_bench_pro_log/<instance_id>/`:
- `workspace/patch.diff`: the patch the model submitted
- `workspace/stdout.log` / `workspace/stderr.log`: test-run logs
- `workspace/output.json`: structured test results parsed by `parser.py`
- `container.log`: container's full execution log

## Parameters

In `agent_config`, `max_steps` limits turns per issue and `command_timeout` sets the default timeout in seconds per command. Tool calling is the default. For a text-only model, set `strategy='swe_bench_backticks'` in `NativeAgentConfig`.

### `extra_params` (dataset-level)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `eval_timeout` | int | `3600` | Per-instance evaluation timeout (seconds) |
| `swe_bench_pro_repo_path` | str | `''` | Local path to an existing `SWE-bench_Pro-os` clone; empty = auto-clone and pin to `ca10a60` |
| `dockerhub_username` | str | `jefzda` | DockerHub user/org hosting the sweap-images repository |

### `sandbox.default_config` (task-level, shared by inference and evaluation)

These limits apply to both editing the repository and running the tests.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `platform` | str | `linux/amd64` | Container platform. sweap-images only ship for amd64; Apple Silicon must keep this default (runs under QEMU). |
| `memory_limit` | str | `4g` (ms-enclave default) | Container memory cap, e.g. `'8g'`, `'12g'`. **Strongly recommended to set explicitly** — some instances (e.g. NodeBB) easily OOM-Kill their test runs. |
| `cpu_limit` | float | `2.0` (ms-enclave default) | Container CPU quota (number of CPUs). On multi-core hosts, raising to 4+ speeds up tests. |
| `network_enabled` | bool | `true` | Whether the container has network access. |

## Troubleshooting

### 1. `OOM-Killed` / container killed mid-test

Change `memory_limit` in the example’s `default_config` to `'16g'` and check the memory available to Docker.

### 2. Very slow on Apple Silicon

sweap-images are amd64-only; on Apple Silicon they run under QEMU emulation, **so a single-instance evaluation may take 10–30 minutes**. This is expected. Mitigations:
- Run on an amd64 Linux box; or
- Raise `eval_timeout` (the 3600 s default may be insufficient);
- Lower `eval_batch_size` to avoid host overload from too many concurrent containers.

### 3. `git clone https://github.com/scaleapi/SWE-bench_Pro-os.git` fails

When the network is restricted, the auto-clone will fail. Clone manually and pass the path:

```bash
git clone https://github.com/scaleapi/SWE-bench_Pro-os.git /path/to/SWE-bench_Pro-os
git -C /path/to/SWE-bench_Pro-os checkout ca10a60
```

Define this dictionary before creating `TaskConfig`. Enter the actual path to your checkout, then pass `dataset_args=dataset_args` to `TaskConfig`.

```python
dataset_args = {
    'swe_bench_pro': {
        'extra_params': {
            'eval_timeout': 1800,
            'swe_bench_pro_repo_path': '/path/to/SWE-bench_Pro-os',
        },
    },
}
```

### 4. DockerHub rate limiting / pull failures

Sign in to Docker Hub and retry.

```bash
docker login
```

Or pre-warm common images with `docker pull jefzda/sweap-images:<tag>`.

### 5. `docker_image missing for instance ...`

Check that the dataset is `ScaleAI/SWE-bench_Pro` and that custom records retain `repo` and `instance_id`.

### 6. `Missing run_script for instance_xxx`

Check that the checkout is at `ca10a60` and contains the instance. Follow step 3 to point `swe_bench_pro_repo_path` to a complete checkout.

### 7. `pip install evalscope[sandbox]` doesn't seem to install the docker SDK

Verify both docker SDK and ms-enclave are present:

```bash
python -c "from importlib.metadata import version; print(version('docker'), version('ms-enclave'))"
```

## Citation

- Paper: [SWE-bench_Pro](https://scale.com/research/swe-bench-pro)
- Repo: <https://github.com/scaleapi/SWE-bench_Pro-os>
- Dataset: <https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro>

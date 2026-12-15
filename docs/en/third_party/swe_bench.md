# SWE-bench

## Introduction

[SWE-bench](https://www.swebench.com/) is a benchmark suite for evaluating Large Language Models (LLMs) on real-world software engineering tasks. Each sample corresponds to a real Issue–PR pair from a GitHub repository, and the model is required to produce a code patch that passes the hidden unit tests.

EvalScope's SWE-bench integration provides two evaluation modes:

- **Oracle single-turn mode**: The retrieved relevant code context is provided to the model in one shot, and the model directly generates a patch.
- **Agentic multi-turn mode**: Only the issue description is provided. The model drives a multi-turn agent loop inside a per-instance SWE-bench Docker container, exploring the codebase via `bash`, editing source files and finally submitting a patch (compatible with the [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) pipeline).

## Comparison Between the Two Modes

| Dimension | Oracle Single-turn | Agentic Multi-turn |
|-----------|--------------------|--------------------|
| Input | `problem_statement` + pre-retrieved code context | `problem_statement` only |
| Context source | Pre-injected via `inference_dataset_id` (oracle / BM25) | Model autonomously explores `/testbed` via `bash` |
| Model interaction | Single request, patch produced directly | Multi-turn agent loop (default cap 250 steps) |
| Tool use | None | `bash` tool, supports `swe_bench_toolcall` / `swe_bench_backticks` protocols |
| Submission mechanism | Model's diff output is the submission | Model prints sentinel `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`, system collects `git diff` |
| Docker stage | Evaluation stage only (running tests) | Both inference and evaluation stages |
| Datasets | `swe_bench_verified` / `swe_bench_verified_mini` / `swe_bench_lite` | `swe_bench_verified_agentic` / `swe_bench_verified_mini_agentic` / `swe_bench_lite_agentic` / `swe_bench_multilingual_agentic` |
| Cost | Lower, single-turn inference | Higher, multi-turn inference + long-running containers |

**When to choose which**

- **Oracle mode**: Suitable for quickly establishing a baseline, comparing different retrieval strategies, or running low-cost trials when compute/time is limited.
- **Agentic mode**: Suitable for evaluating the model's end-to-end capability as a "software engineering agent" (autonomous code exploration, patch authoring, iterative debugging) — closer to a real development workflow.

## Datasets

### Core evaluation datasets (shared name roots)

These datasets evaluate models through Issue–PR pairing and unit-test verification, ranging from full to curated subsets:

- **SWE-bench Verified (`swe_bench_verified`)**: 500 manually verified samples from the SWE-bench test set, with strictly controlled quality.
- **SWE-bench Verified Mini (`swe_bench_verified_mini`)**: A 50-sample lightweight subset, ~5GB storage (vs ~130GB for the full set), preserving the difficulty distribution of the original.
- **SWE-bench Lite (`swe_bench_lite`)**: 300 Issue–PR pairs from 11 popular Python projects.
- **SWE-bench Multilingual**: 300 curated Issue–PR tasks from 42 repositories across 9 programming languages. EvalScope supports this dataset in agentic mode only.

### Oracle-only: inference datasets (`inference_dataset_id`)

Differently-retrieval-formatted SWE-bench versions; they differ in the retrieval method and the size limit on code context:

- **`princeton-nlp/SWE-bench_oracle`**: Oracle retrieval (idealized retrieval as upper-bound baseline). **Default value.**
- **`princeton-nlp/SWE-bench_bm25_13K`**: BM25 retrieval, code context capped at 13,000 tokens (cl100k_base).
- **`princeton-nlp/SWE-bench_bm25_27K`**: BM25 retrieval, capped at 27,000 tokens.
- **`princeton-nlp/SWE-bench_bm25_40K`**: BM25 retrieval, capped at 40,000 tokens.

### Agentic-only: evaluation datasets

Append the `_agentic` suffix to a core dataset name to trigger the agentic multi-turn evaluation:

- **`swe_bench_verified_agentic`** — SWE-bench Verified (500 samples)
- **`swe_bench_verified_mini_agentic`** — SWE-bench Verified Mini (50 samples, ~5GB)
- **`swe_bench_lite_agentic`** — SWE-bench Lite (300 samples)
- **`swe_bench_multilingual_agentic`** — SWE-bench Multilingual (300 samples across 9 programming languages)

`swe_bench_multilingual_agentic` uses the official SWE-bench Multilingual x86_64 instance images. EvalScope automatically runs these containers with the matching `linux/amd64` Docker platform; if another `force_arch` value is provided for this dataset, it is overridden to `x86_64` with a warning.

## Install Dependencies

SWE-bench uses Docker to ensure evaluation reproducibility.

1. **Install Docker**: Refer to the [Docker Installation Guide](https://docs.docker.com/engine/install/) to install Docker on your machine.
2. **Additional configuration for Linux users**: It is recommended to follow the [post-installation steps](https://docs.docker.com/engine/install/linux-postinstall/) for a better experience.
3. Install the Python dependencies:

```bash
pip install 'evalscope[swe_bench]'
```

**Tip**: A properly configured Docker is a prerequisite for running SWE-bench evaluations. Make sure the Docker service is running after installation.

```{note}
On the first run of a swe_bench task, the system needs to build/download the required Docker images, which is resource-intensive:

- **Time**: Building images for the full SWE-bench Verified can take several hours.
- **Storage**: ~130GB for the full set; ~5GB for the Mini set.

**Recommendation**: Make sure you have enough disk space and time budget for the first run, and prefer an environment with a stable network.
```

## Oracle Single-turn Evaluation

Set `DASHSCOPE_API_KEY`. Try one Verified Mini issue to check patch generation and test execution. When changing datasets, update the names in both `datasets` and `dataset_args`.

```python
import os
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    model='qwen3.8-flash',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    datasets=['swe_bench_verified_mini'],
    dataset_args={
        'swe_bench_verified_mini': {
            'extra_params': {
                'build_docker_images': True,
                'pull_remote_images_if_available': True,
                'inference_dataset_id': 'princeton-nlp/SWE-bench_oracle',
            },
        },
    },
    eval_batch_size=1,
    limit=1,
)
run_task(task_cfg)
```

Inspect `outputs/<timestamp>/swebench_log/<instance_id>/patch.diff` and the test logs in the same directory. Accuracy in `reports/` is the fraction of resolved issues. A score of 1 on this run means the patch passed the required tests.

## Agentic Multi-turn Evaluation

The model starts with the issue description and explores and edits the repository inside the container. EvalScope then tests the submitted patch in a clean environment.

### Action Protocol

Choose how the model interacts with the terminal through `NativeAgentConfig`.

| Protocol | Description | Best for |
|----------|-------------|----------|
| `swe_bench_toolcall` (default) | OpenAI function-calling with a single `bash` tool, supports parallel tool calls | Models with function-calling support |
| `swe_bench_backticks` | Model wraps commands in `` ```mswea_bash_command ... ``` `` fenced blocks, one command per turn | Models without function-calling |

### Run Example

This example uses the same API key and defaults to tool calling. For a text-only model, add `strategy='swe_bench_backticks'` inside `NativeAgentConfig`. One issue can require hundreds of model calls, so check the cost of one run before scaling up.

```python
import os
from evalscope import TaskConfig, run_task
from evalscope.api.agent import NativeAgentConfig

task_cfg = TaskConfig(
    model='qwen3.8-flash',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    datasets=['swe_bench_verified_mini_agentic'],
    agent_config=NativeAgentConfig(max_steps=250, command_timeout=60),
    dataset_args={
        'swe_bench_verified_mini_agentic': {
            'extra_params': {
                'build_docker_images': True,
                'pull_remote_images_if_available': True,
            },
        },
    },
    eval_batch_size=1,
    limit=1,
)
run_task(task_cfg)
```

Scoring and log paths match the single-turn mode. If the patch is empty, inspect the conversation in `predictions/` to check whether the model submitted its changes using the selected protocol.

### Parameters

In `agent_config`, use `max_steps` for the step budget per issue and `command_timeout` for the default timeout per command in seconds. The following options go under `extra_params` in `dataset_args`.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `build_docker_images` | bool | `True` | Whether to prepare Docker images (build or pull) |
| `pull_remote_images_if_available` | bool | `True` | Prefer pulling pre-built remote images when available |
| `force_arch` | str | `''` | Force the image architecture: `''` / `arm64` / `x86_64`. Empty means auto-detect. For `swe_bench_multilingual_agentic`, EvalScope always uses `x86_64`. |

```{note}
Agentic mode requires Docker to be running during **both** the inference and evaluation stages. Each sample spawns its own container from a pre-built SWE-bench image, so `eval_batch_size` effectively controls the number of concurrently running containers — tune it according to your machine resources.
```

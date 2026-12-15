# GAIA

## Introduction

[GAIA](https://arxiv.org/abs/2311.12983) (General AI Assistants) is a benchmark of 450+ questions designed to evaluate next-generation LLMs equipped with tool use, web browsing and multi-step reasoning. Each question has a single unambiguous short answer (a number, a short phrase, or a comma-separated list).

Questions are split into three difficulty levels:

| Level | Description |
|-------|-------------|
| `2023_level1` | Should be solvable by capable LLMs with basic tool use |
| `2023_level2` | Requires more autonomous planning and richer tool use |
| `2023_level3` | Indicates a strong jump in agent capability — multi-modal sources, long chains of reasoning |

Each level provides a public `validation` split (with answers) and a private `test` split (answers withheld for the [official leaderboard](https://huggingface.co/spaces/gaia-benchmark/leaderboard)). EvalScope currently supports **`validation` only**.

Each question runs in its own Docker container. By default the model can use `bash` to read attachments, process data or access web pages.

## Install Dependencies

GAIA evaluation runs the agent inside Docker:

1. **Install Docker**: see the [Docker Installation Guide](https://docs.docker.com/engine/install/). Make sure the daemon is running.
2. **Install evalscope**:
   ```bash
   pip install 'evalscope[sandbox]'
   ```

The first run will pull the `python:3.11` image (~1.1GB) and download the GAIA dataset snapshot from ModelScope (~110MB) — these are cached for subsequent runs.

```{note}
The benchmark uses the [`gaia-benchmark/GAIA`](https://www.modelscope.cn/datasets/gaia-benchmark/GAIA) ModelScope mirror by default — no HuggingFace gating, no token required. Set `dataset_hub='huggingface'` if you prefer the original repo (you'll need to accept the dataset terms first).
```

## Datasets

A single benchmark `gaia` covers all three difficulty levels via `subset_list`:

| Configuration | Loads |
|---------------|-------|
| `subset_list=['2023_level1']` | Level 1 only |
| `subset_list=['2023_level1', '2023_level2']` | Levels 1 + 2 |
| `subset_list=['2023_level1', '2023_level2', '2023_level3']` (default) | All three levels |

About 1/3 of GAIA questions reference an attachment file (PDF / xlsx / image / audio / ...). EvalScope mounts the dataset's `2023/validation/` directory **read-only** into the sandbox at `/shared_files`, so the agent can access referenced files via the path hint embedded in the prompt.

## Run Example

Set `DASHSCOPE_API_KEY` and try one Level 1 validation question to check the model service and Docker setup. The limit applies to each selected level.

```python
import os
from evalscope import TaskConfig, run_task
from evalscope.api.agent import NativeAgentConfig
from evalscope.config import SandboxTaskConfig

task_cfg = TaskConfig(
    model='qwen3.8-flash',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    datasets=['gaia'],
    dataset_args={'gaia': {'subset_list': ['2023_level1']}},
    agent_config=NativeAgentConfig(
        max_steps=50,
        command_timeout=180,
    ),
    sandbox=SandboxTaskConfig(default_config={'image': 'python:3.11', 'network_enabled': True}),
    eval_batch_size=1,
    limit=1,
)
run_task(task_cfg)
```

Check accuracy for `2023_level1` under `outputs/<timestamp>/reports/`. A score of 1 means the answer matched. For a 0, compare the reference in `reviews/` with the response and check `predictions/` for tool calls that read the relevant files or pages.

## Parameters

| Where to set it | Example value | Effect |
| --- | --- | --- |
| `agent_config` | `max_steps=50` | Maximum interaction steps per question. |
| `agent_config` | `command_timeout=180` | Allow 180 seconds per command unless the call specifies another timeout. |
| `sandbox.default_config` | `image='python:3.11'` | Check that any replacement image includes the tools you need. |
| `sandbox.default_config` | `network_enabled=True` | Allow network access for questions that require the web. |
| `TaskConfig` | `eval_batch_size=1` | Run one question at a time. Check host capacity before running several containers in parallel. |

## Scoring

Answers are compared with the reference using the [official GAIA rules](https://huggingface.co/spaces/gaia-benchmark/leaderboard/blob/main/scorer.py) (Apache 2.0).

- **Numeric ground truth**: strip `$` / `%` / `,`, parse as float, compare for exact equality.
- **List ground truth** (contains `,` or `;`): split on those delimiters, compare element-wise (number-aware).
- **String ground truth**: strip whitespace, lowercase, remove punctuation, compare for equality.

The model submits its answer with `submit(answer=...)`. Scoring checks the normalized answer directly and needs no judge model.

## Adding web access via MCP

Add Fetch MCP to read known URLs. It runs on the host with the host’s network access. It does not search for URLs or render JavaScript.

```bash
pip install 'evalscope[sandbox,mcp]'
```

```python
import os
import sys
from evalscope import TaskConfig, run_task
from evalscope.api.agent import NativeAgentConfig
from evalscope.api.agent.mcp import MCPServerConfigStdio
from evalscope.config import SandboxTaskConfig

task_cfg = TaskConfig(
    model='qwen3.8-flash',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    datasets=['gaia'],
    dataset_args={'gaia': {'subset_list': ['2023_level1']}},
    agent_config=NativeAgentConfig(
        max_steps=50,
        command_timeout=180,
        mcp_servers=[
            MCPServerConfigStdio(name='fetch', command=sys.executable, args=['-m', 'mcp_server_fetch']),
        ],
    ),
    sandbox=SandboxTaskConfig(default_config={'image': 'python:3.11', 'network_enabled': True}),
    eval_batch_size=1,
    limit=1,
)
run_task(task_cfg)
```

See [Native Agent Loop → MCP server tools](../user_guides/agent/native.md#mcp-server-tools) for the full configuration reference (stdio / HTTP transports, tool whitelist, env vars, etc.).

## Known Limitations

- Record the tool list for each run. Search capabilities and page availability can affect results.
- **No support for `test` split**: only `validation` (which has public answers) is supported. To submit to the official leaderboard you'll need to capture model predictions and format them yourself.

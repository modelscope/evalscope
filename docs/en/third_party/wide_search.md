# WideSearch

## Introduction

[WideSearch](https://github.com/ByteDance-Seed/WideSearch) evaluates whether a search agent can collect a broad,
complete set of facts from the web and return them in a required Markdown table. The ModelScope dataset
[`bytedance-community/WideSearch`](https://modelscope.cn/datasets/bytedance-community/WideSearch) contains 200 tasks in
the `full` split, with 100 English and 100 Chinese tasks. Each task includes a gold CSV and a per-column evaluation
configuration.

EvalScope implements the official single-agent setting. It uses the official language-specific system prompt,
`function_calling`, bash by default, and the official table alignment and hybrid rule/LLM scoring pipeline. The
official multi-agent `create_sub_agents` baseline is not included.

## Installation

```bash
pip install 'evalscope[wide_search]'
```

Install optional runtime integrations as needed:

```bash
pip install 'evalscope[wide_search,mcp]'      # Fetch MCP and other MCP servers
pip install 'evalscope[wide_search,sandbox]'  # Docker sandbox
```

## Default Local Evaluation

The default environment is a temporary local working directory with host network access. It is cleaned after each
sample, but it is not a security sandbox: absolute paths can still access host files. Use it only with trusted models.

Each example runs independently and needs two OpenAI-compatible model configurations. Set `MODEL_ID`, `MODEL_API_URL` and `MODEL_API_KEY` for a model that supports tool calls. Set `JUDGE_MODEL_ID`, `JUDGE_API_URL` and `JUDGE_API_KEY` for the judge that aligns columns and entities. Use service base URLs such as `https://dashscope.aliyuncs.com/compatible-mode/v1`.

```python
import os
from evalscope import TaskConfig, run_task

run_task(TaskConfig(
    model=os.environ['MODEL_ID'],
    api_url=os.environ['MODEL_API_URL'],
    api_key=os.environ['MODEL_API_KEY'],
    datasets=['wide_search'],
    judge={
        'strategy': 'llm',
        'models': {
            'model_id': os.environ['JUDGE_MODEL_ID'],
            'api_url': os.environ['JUDGE_API_URL'],
            'api_key': os.environ['JUDGE_API_KEY'],
            'generation_config': {'temperature': 0.0},
        },
    },
    eval_batch_size=1,
    limit=1,
))
```

The benchmark defaults to 50 AgentLoop steps and a 120-second bash timeout. Override them with
`NativeAgentConfig(max_steps=..., command_timeout=...)`.

## Docker Environment

Enable the unified EvalScope sandbox configuration to run bash inside Docker. The default image is
`python:3.11-slim` with network access.

Docker mode requires a running Docker daemon and `evalscope[sandbox]`.

```python
import os
from evalscope import TaskConfig, run_task
from evalscope.api.agent import NativeAgentConfig
from evalscope.config import SandboxTaskConfig

run_task(TaskConfig(
    model=os.environ['MODEL_ID'],
    api_url=os.environ['MODEL_API_URL'],
    api_key=os.environ['MODEL_API_KEY'],
    datasets=['wide_search'],
    sandbox=SandboxTaskConfig(
        enabled=True,
        default_config={'image': 'python:3.11-slim', 'network_enabled': True},
    ),
    agent_config=NativeAgentConfig(
        max_steps=50,
        command_timeout=120,
    ),
    judge={
        'strategy': 'llm',
        'models': {
            'model_id': os.environ['JUDGE_MODEL_ID'],
            'api_url': os.environ['JUDGE_API_URL'],
            'api_key': os.environ['JUDGE_API_KEY'],
            'generation_config': {'temperature': 0.0},
        },
    },
    eval_batch_size=1,
    limit=1,
))
```

## Fetch MCP and Paper-style Repeats

Run `pip install 'evalscope[wide_search,sandbox,mcp]'`. Bash stays in Docker while Fetch MCP runs on the host to read known URLs. Start with four independent trials of one task. Removing `limit` runs all 200 tasks four times, for 800 trials. Each trial can incur multiple model calls and judge costs.

```python
import os
import sys
from evalscope import TaskConfig, run_task
from evalscope.api.agent import NativeAgentConfig
from evalscope.api.agent.mcp import MCPServerConfigStdio
from evalscope.config import SandboxTaskConfig

run_task(TaskConfig(
    model=os.environ['MODEL_ID'],
    api_url=os.environ['MODEL_API_URL'],
    api_key=os.environ['MODEL_API_KEY'],
    datasets=['wide_search'],
    sandbox=SandboxTaskConfig(
        enabled=True,
        default_config={'image': 'python:3.11-slim', 'network_enabled': True},
    ),
    agent_config=NativeAgentConfig(
        max_steps=50,
        command_timeout=120,
        mcp_servers=[
            MCPServerConfigStdio(name='fetch', command=sys.executable, args=['-m', 'mcp_server_fetch']),
        ],
    ),
    judge={
        'strategy': 'llm',
        'models': {
            'model_id': os.environ['JUDGE_MODEL_ID'],
            'api_url': os.environ['JUDGE_API_URL'],
            'api_key': os.environ['JUDGE_API_KEY'],
            'generation_config': {'temperature': 0.0},
        },
    },
    repeats=4,
    eval_batch_size=1,
    limit=1,
))
```

## Scoring and Reports

Start with the table success rate in `outputs/<timestamp>/reports/`. If a table fails, check `row_recall` for missing rows and `item_f1` for the quality of individual cells.

For each task, the scorer parses the Markdown table, normalizes columns, uses the judge to align semantically equivalent
column names and primary-key entities, joins prediction and gold rows, and applies the configured preprocessors and
metrics. Supported official operations include `norm_str`, `extract_number`, `norm_date`, `exact_match`, `number_near`,
`date_near`, `url_match`, and `llm_judge`.

Each trial produces seven metrics:

- `success_rate`
- `row_precision`, `row_recall`, `row_f1`
- `item_precision`, `item_recall`, `item_f1`

A single full run derives three report scopes without repeating inference: `all`, `en`, and `zh`. Success rate reports
`Avg@N` and `Pass@N`; row/item metrics report `Avg@N` and `Max@N`. Use `repeats=4` for the paper-style report shape.

The judge is also used for schema/entity alignment, so rule-only evaluation is intentionally unsupported. The paper
recommends GPT-4.1-2025-04-14 for comparable judging, but EvalScope does not hard-code a judge model.

## Resources

- [Paper](https://arxiv.org/abs/2508.07999)
- [Official repository](https://github.com/ByteDance-Seed/WideSearch)
- [ModelScope dataset](https://modelscope.cn/datasets/bytedance-community/WideSearch)

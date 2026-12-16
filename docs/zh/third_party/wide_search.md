# WideSearch

## 简介

[WideSearch](https://github.com/ByteDance-Seed/WideSearch) 用于评估搜索 Agent 能否从互联网收集大量且完整的事实，
并按照指定结构输出 Markdown 表格。ModelScope 数据集
[`bytedance-community/WideSearch`](https://modelscope.cn/datasets/bytedance-community/WideSearch) 的 `full` split
包含 200 道题，其中英文和中文各 100 道；每道题都带有 gold CSV 和逐列评分配置。

EvalScope 接入的是官方 single-agent 设置，使用官方中英文 system prompt、`function_calling`、默认 bash 工具，
并严格移植官方表格对齐及规则/LLM 混合评分流程。本接入不包含官方 `create_sub_agents` multi-agent 基线。

## 安装

```bash
pip install 'evalscope[wide_search]'
```

根据运行方式安装可选依赖：

```bash
pip install 'evalscope[wide_search,mcp]'      # Fetch MCP 及其他 MCP server
pip install 'evalscope[wide_search,sandbox]'  # Docker sandbox
```

## 默认本地评测

默认环境是每题独立的临时本地目录，能够使用主机网络，并会在题目完成后清理。该环境不是安全沙箱：模型仍可通过
绝对路径访问主机文件，因此只应运行可信模型。

以下三个示例独立运行，均需配置两个兼容 OpenAI 的服务。被测模型须支持工具调用，设置 `MODEL_ID`、`MODEL_API_URL`、`MODEL_API_KEY`。裁判负责对齐列名和实体，设置 `JUDGE_MODEL_ID`、`JUDGE_API_URL`、`JUDGE_API_KEY`。地址填服务根地址，例如 `https://dashscope.aliyuncs.com/compatible-mode/v1`。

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

默认最多运行 50 个 AgentLoop step，每次 bash 命令超时为 120 秒。可通过
`NativeAgentConfig(max_steps=..., command_timeout=...)` 覆盖。

## Docker 环境

通过 EvalScope 统一的 sandbox 配置启用 Docker。默认镜像为 `python:3.11-slim`，并允许网络访问。

Docker 模式要求 Docker daemon 正常运行，并安装 `evalscope[sandbox]`。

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

## Fetch MCP 与论文 repeats 配置

安装 `pip install 'evalscope[wide_search,sandbox,mcp]'`。这个示例继续在 Docker 中运行 bash，另在宿主机上启动 Fetch MCP 以读取已知网址。先对一题独立运行四次。完整复现时移除 `limit`，200 题将运行 800 次，每次都可能产生多轮模型调用和裁判费用。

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

## 评分与报告

在 `outputs/<timestamp>/reports/` 先看整表成功率。若整表未通过，用 `row_recall` 检查是否漏行，再用 `item_f1` 判断单元格内容是否正确。

评分器会解析 Markdown 表格、归一化列名、使用 judge 对齐语义等价的列名和主键实体、连接预测与 gold 行，并按数据集
配置执行预处理和指标计算。支持的官方操作包括 `norm_str`、`extract_number`、`norm_date`、`exact_match`、
`number_near`、`date_near`、`url_match` 和 `llm_judge`。

每次 trial 输出七项指标：

- `success_rate`
- `row_precision`、`row_recall`、`row_f1`
- `item_precision`、`item_recall`、`item_f1`

一次 full 运行会在不重复推理的情况下派生 `all`、`en`、`zh` 三组报告。Success Rate 输出 `Avg@N` 和
`Pass@N`，Row/Item 指标输出 `Avg@N` 和 `Max@N`。使用 `repeats=4` 可得到论文形式的报告结构。

列名和实体对齐同样依赖 judge，因此本 benchmark 不支持 rule-only 评分。论文推荐使用
GPT-4.1-2025-04-14 以获得可比结果，但 EvalScope 不会硬编码 judge 模型。

## 相关资源

- [论文](https://arxiv.org/abs/2508.07999)
- [官方代码仓库](https://github.com/ByteDance-Seed/WideSearch)
- [ModelScope 数据集](https://modelscope.cn/datasets/bytedance-community/WideSearch)

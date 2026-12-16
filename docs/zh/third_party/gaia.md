# GAIA

## 简介

[GAIA](https://arxiv.org/abs/2311.12983)（General AI Assistants）是一个面向新一代 LLM 的基准，用 450 余道题考察工具使用、网页浏览与多步推理能力。每题都有唯一明确的简短答案（数字、短语，或逗号分隔的列表）。

题目按难度分为三档：

| 难度 | 说明 |
|------|------|
| `2023_level1` | 具备基础工具使用能力的强 LLM 应当能解 |
| `2023_level2` | 需要更自主的规划与更丰富的工具组合 |
| `2023_level3` | agent 能力的明显跃迁——多模态信息源、长链推理 |

每个难度都有公开的 `validation` 划分（带答案）和私有的 `test` 划分（答案保留给[官方 leaderboard](https://huggingface.co/spaces/gaia-benchmark/leaderboard)）。EvalScope 当前**仅支持 `validation`**。

每道题在独立的 Docker 容器里运行。模型默认可以用 `bash` 读取附件、处理数据或访问网页。

## 安装依赖

GAIA 评测在 Docker 中运行：

1. **安装 Docker**：参考 [Docker 安装指南](https://docs.docker.com/engine/install/)，确保守护进程已启动。
2. **安装 evalscope**：
   ```bash
   pip install 'evalscope[sandbox]'
   ```

首次运行会拉取 `python:3.11` 镜像（约 1.1GB），并从 ModelScope 下载 GAIA 数据集快照（约 110MB），都会缓存供后续复用。

```{note}
默认走 [`gaia-benchmark/GAIA`](https://www.modelscope.cn/datasets/gaia-benchmark/GAIA) 的 ModelScope 镜像，无 gating 也无需 token。如需走 HuggingFace 原版，设置 `dataset_hub='huggingface'`（须先在 HF 接受数据集条款）。
```

## 数据集

通过 `subset_list` 在单一 benchmark `gaia` 内切换难度：

| 配置 | 加载内容 |
|------|----------|
| `subset_list=['2023_level1']` | 仅 Level 1 |
| `subset_list=['2023_level1', '2023_level2']` | Level 1 + 2 |
| `subset_list=['2023_level1', '2023_level2', '2023_level3']`（默认）| 全部三档 |

GAIA 约 1/3 题目附带文件（PDF / xlsx / 图片 / 音频 / ...）。EvalScope 会把数据集 `2023/validation/` 目录**只读 mount** 进沙箱的 `/shared_files`，agent 通过 prompt 中嵌入的路径提示访问。

## 运行示例

设置环境变量 `DASHSCOPE_API_KEY`，用一道 Level 1 验证题检查模型服务和 Docker。`limit` 对每个难度分别生效。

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

在 `outputs/<timestamp>/reports/` 查看 `2023_level1` 的准确率。单题得 1 表示答案匹配。得 0 时，在 `reviews/` 对照参考答案，并查看 `predictions/` 中的工具调用，检查是否读到了必要的附件或网页。

## 参数

| 设置位置 | 本例配置 | 作用 |
| --- | --- | --- |
| `agent_config` | `max_steps=50` | 每题的最大交互步数。 |
| `agent_config` | `command_timeout=180` | 未单独指定超时时，每条命令最多运行 180 秒。 |
| `sandbox.default_config` | `image='python:3.11'` | 更换镜像时请确认包含需要的命令行工具。 |
| `sandbox.default_config` | `network_enabled=True` | 允许容器联网，关闭后会影响需要网页的题目。 |
| `TaskConfig` | `eval_batch_size=1` | 一次运行一题。提高并发前请确认主机能同时运行多个容器。 |

## 评分

按 [GAIA 官方规则](https://huggingface.co/spaces/gaia-benchmark/leaderboard/blob/main/scorer.py)（Apache 2.0）比较模型提交的答案与参考答案。

- **数字答案**：去除 `$` / `%` / `,`，按 float 解析，严格相等。
- **列表答案**（含 `,` 或 `;`）：按分隔符切分后逐元素比较（自动判数字 vs 字符串）。
- **字符串答案**：去除空格、小写、去标点，严格相等。

模型通过 `submit(answer=...)` 提交答案。评分只看归一化后的结果是否匹配，无需额外的评审模型。

## 通过 MCP 接入网页能力

需要读取已知网址时，可添加 Fetch MCP。服务运行在宿主机上，使用宿主机的网络权限。它不能搜索未知网址或渲染 JavaScript。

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

完整配置参考见 [Native Agent Loop → MCP 工具接入](../user_guides/agent/native.md#mcp-工具接入)（stdio / HTTP transport、工具白名单、env 变量等）。

## 已知限制

- 使用不同工具时请分别记录工具列表。搜索能力和页面可访问性会影响成绩。
- **不支持 `test` 划分**：仅支持 `validation`（有公开答案）。如需向官方 leaderboard 提交，请自行收集模型预测并按 leaderboard 要求格式化。

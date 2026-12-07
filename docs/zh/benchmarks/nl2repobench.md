# NL2RepoBench

## 概述

[NL2RepoBench](https://github.com/multimodal-art-projection/NL2RepoBench) 评估编码代理是否能够根据自然语言规范和一个空的项目目录构建一个 Python 仓库。

## 任务描述

- **任务类型**：使用原生 Bash agent 进行仓库生成
- **输入**：位于 `start.md` 中的上游项目规范
- **输出**：完成的 Python 源代码树
- **领域**：Python 库

## 主要特点

- EvalScope 试点涵盖 `aiofiles`、`justext` 和 `python-slugify`。ModelScope 索引收录了全部 104 个上游任务。每个仓库都是一个具名子集，并拥有独立的预测缓存。
- 智能体从固定的上游 Git 修订版本中读取规范说明。隐藏测试在单独的沙箱环境中运行。

## 评估说明

- `test_pass_rate` 将通过的隐藏测试数量除以该仓库的预期测试总数。
  `resolved` 要求所有预期测试均通过。评分器直接导入提交的源代码并运行任务的原始隐藏测试。即使缺少包入口点，测试仍会运行，且评分器会防止回退到已安装的包版本。上游工作流还会执行可编辑安装。
- 收集错误与单个测试失败分开报告。达到 pytest 时间限制的提交得分为零。如果无法启动评分器或获取其报告，则分数不可用。
- 评分镜像保护隐藏测试源文件，并保持必需的测试资源可写。外部进程记录非特权 pytest 运行，并将其结构化结果与终端计数和退出状态进行核对。Pytest 在与测试相同的 Python 进程中导入提交内容，因此这些检查涵盖了普通的模型提交。
- 安装 `evalscope[sandbox]`，启用 E2B 沙箱引擎，并将 `extra_params.grader_template` 设置为具有运行中的 x86-64 Docker 守护进程的模板。它可以从 GHCR 拉取固定版本的镜像，或使用具有相同 Docker 镜像 ID 的预加载副本。推理环境默认使用提供方的 `base` 模板并离线运行。
- 在 `sandbox.default_config` 中设置共享的 `sandbox_timeout` 和 `env_vars`。在构建 E2B 模板时设置 CPU、内存和磁盘。编码环境接受 `agent_config.environment_extra` 中的 `interpreter` 和 `expected_duration`；使用 `agent_config.command_timeout` 作为 Bash 工具的默认超时时间。

## 属性

| 属性 | 值 |
|----------|-------|
| **基准测试名称** | `nl2repobench` |
| **数据集ID** | [evalscope/NL2RepoBench-Index](https://modelscope.cn/datasets/evalscope/NL2RepoBench-Index/summary) |
| **论文** | [Paper](https://proceedings.mlr.press/v306/ding26j.html) |
| **标签** | `Agent`, `Coding` |
| **指标** | `test_pass_rate`, `resolved` |
| **默认示例数** | 0-shot |
| **评估划分** | `test` |

## 数据统计

| 指标 | 数值 |
|--------|-------|
| 总样本数 | 3 |
| 提示词长度（平均值） | 263.33 字符 |
| 提示词长度（最小/最大） | 259 / 266 字符 |

**各子集统计：**

| 子集 | 样本数 | 提示词平均值 | 提示词最小值 | 提示词最大值 |
|--------|---------|-------------|------------|------------|
| `aiofiles` | 1 | 265 | 265 | 265 |
| `justext` | 1 | 259 | 259 | 259 |
| `python-slugify` | 1 | 266 | 266 | 266 |

## 样例示例

**子集**: `aiofiles`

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

## 提示模板

**提示模板：**
```text
{question}
```

## 额外参数

| 参数 | 类型 | 默认值 | 描述 |
|-----------|------|---------|-------------|
| `instance_id` | `str` | `None` | 用于选择单个子集的遗留别名。 |
| `agent_template` | `str` | `base` | 纯净的 E2B Python agent 模板。 |
| `grader_template` | `str` | `None` | 包含运行中 Docker daemon 的 E2B 模板。 |
| `grader_timeout` | `int` | `600` | 隐藏 pytest 运行及镜像拉取的时间限制（秒）。 |

## 使用方法

在环境中设置 `E2B_API_KEY` 和 `DASHSCOPE_API_KEY`，以便在官方 E2B 上运行这些示例。
使用 `dataset_args.nl2repobench.subset_list` 按名称选择代码仓库。该限制适用于每个子集。

### 使用 CLI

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

### 使用 Python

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

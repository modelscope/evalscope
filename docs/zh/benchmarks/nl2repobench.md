# NL2RepoBench


## 概述

[NL2RepoBench](https://github.com/multimodal-art-projection/NL2RepoBench) 评估编码代理能否根据自然语言规范和空项目目录构建一个 Python 仓库。

## 任务描述

- **任务类型**：使用原生 Bash 代理进行仓库生成
- **输入**：位于 `start.md` 中的上游项目规范
- **输出**：完成的 Python 源代码树
- **领域**：Python 库

## 主要特点

- EvalScope 试点运行 `aiofiles` 任务。ModelScope 索引收录了全部 104 个上游任务。
- 代理从固定的上游 Git 修订版本读取规范。隐藏测试在单独的沙箱中运行。

## 评估说明

- `test_pass_rate` 将通过的隐藏测试数量除以预期测试总数。`resolved` 要求所有预期测试均通过。试点直接针对提交的 `src/aiofiles` 运行镜像的隐藏 pytest 套件，跳过上游的可编辑安装步骤，并对外层 pytest 运行的结构化结果进行评分。
- 收集错误与单个测试失败分开报告。达到 pytest 时间限制的提交得分为零。若无法启动评分器或获取其报告，则分数不可用。
- 评分镜像保护隐藏测试源文件，同时保持官方测试资源可写。Pytest 在非特权模式下运行。它在与测试相同的 Python 进程中导入提交内容。
- 安装 `evalscope[sandbox]`，启用 E2B 沙箱引擎，并将 `extra_params.grader_template` 设置为具有运行中 x86-64 Docker 守护进程的模板。它可以从 GHCR 拉取固定镜像，或使用具有相同 Docker 镜像 ID 的预加载副本。推理环境默认使用提供商的 `base` 模板并离线运行。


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

| 指标 | 值 |
|--------|-------|
| 总样本数 | 1 |
| 提示词长度（平均值） | 265 字符 |
| 提示词长度（最小/最大值） | 265 / 265 字符 |

## 样例示例

**子集**: `default`

```json
{
  "input": [
    {
      "id": "ce84d882",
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
| `instance_id` | `str` | `aiofiles` | EvalScope 试点支持的任务。 |
| `agent_template` | `str` | `base` | 干净的 E2B Python 代理模板。 |
| `grader_template` | `str` | `None` | 具有运行中 Docker 守护进程的 E2B 模板。 |
| `grader_timeout` | `int` | `600` | 隐藏 pytest 运行和拉取镜像的时间限制（秒）。 |

## 使用方法

在环境中设置 `E2B_API_KEY` 和 `DASHSCOPE_API_KEY` 以在官方 E2B 上运行这些示例。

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

# ProgramBench

## 概述

ProgramBench 评估智能体能否根据可执行文件和文档重建现有程序。
官方任务目录和评分工具来自 [ProgramBench](https://github.com/facebookresearch/ProgramBench)。

## 任务描述

- **任务类型**：净室程序重建
- **输入**：离线沙箱中的参考可执行文件及配套文档
- **输出**：源代码及用于生成重建后可执行文件的编译脚本
- **领域**：涵盖命令行和终端程序的软件工程

## 主要特点

- 从 ProgramBench 1.2.5 加载了 200 个官方任务，镜像标签为 `task_cleanroom_v6`。
- EvalScope 的原生 Bash agent 以任务镜像中的非特权用户 `agent` 身份运行，并可在不读取其二进制文件的情况下执行参考实现。EvalScope 将工作区导出至官方评分器。
- 第二个远程沙箱负责运行官方编译和测试容器。评估客户端可在 ARM 架构上运行。

## 评估说明

- `resolved` 是主要指标。当任务的所有活跃且未被忽略的测试均通过时，视为任务已解决。
  `test_pass_rate` 用于衡量部分进度。这两个指标均在所有评估任务上进行平均计算。
  基础设施故障导致的失败将被排除在外。
- 安装 `evalscope[programbench]` 并通过官方端点或阿里云启用 E2B 沙箱引擎。
- 将 `extra_params.grader_template` 设置为一个远程 x86-64 沙箱模板，该模板需能够运行 Docker 容器，
  并确保其中运行着 Docker 以及包含 `programbench==1.2.5` 的 Python 环境。
  如果该环境的 Python 可执行文件与 `python3` 不同，请将 `extra_params.grader_python` 设置为该可执行文件的路径。
  阿里云 Agent Sandbox 要求使用第二代运行时以支持在评分沙箱内运行 Docker。
- 评分器需要访问任务镜像仓库和测试依赖项。阿里云使用迁移后的 ACR 镜像。
  EvalScope 会下载固定的官方测试归档文件，并仅将其上传至评分沙箱。
- 源归档文件和详细的评估器报告保存在运行目录下的 `artifacts/programbench` 中。

例如，按照[沙箱指南](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/sandbox.html#e2b)中所述配置提供商凭据后：

```python
import os

from evalscope import TaskConfig, run_task

run_task(TaskConfig(
    model='qwen3.8-flash',
    eval_type='openai_api',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    datasets=['programbench'],
    sandbox={'enabled': True, 'engine': 'e2b'},
    dataset_args={'programbench': {'extra_params': {
        'instance_id': 'ajeetdsouza__zoxide.67ca1bc',
        'grader_template': 'YOUR_GRADER_TEMPLATE',
    }}},
))
```

## 属性

| 属性 | 值 |
|----------|-------|
| **基准测试名称** | `programbench` |
| **数据集ID** | [programbench/ProgramBench-Tests](https://modelscope.cn/datasets/programbench/ProgramBench-Tests/summary) |
| **论文** | [Paper](https://arxiv.org/abs/2605.03546) |
| **标签** | `Agent`, `Coding` |
| **指标** | `test_pass_rate`, `resolved` |
| **默认示例数** | 0-shot |
| **评估划分** | `test` |

## 数据统计

| 指标 | 值 |
|--------|-------|
| 总样本数 | 200 |
| 提示词长度（平均值） | 657 字符 |
| 提示词长度（最小/最大值） | 657 / 657 字符 |

## 样例示例

**子集**: `default`

```json
{
  "input": [
    {
      "id": "f2eb030e",
      "content": "Reimplement the program independently using its observable behavior and bundled documentation.\n\nThe reference program is ./executable in /workspace. Use its normal interface and read the bundled documentation.\nThe sandbox is offline. Use only ... [TRUNCATED 173 chars] ... ace its execution.\n\nWrite your source files in /workspace. Provide ./compile.sh in that directory. It must build a fresh ./executable\nfrom your submission without internet access. When your implementation is ready, end with a final response.\n"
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
    "instance_id": "abishekvashok__cmatrix.5c082c6"
  }
}
```

*注：为便于显示，部分内容已截断。*

## 提示模板

**提示模板：**
```text
{question}
```

## 额外参数

| 参数 | 类型 | 默认值 | 描述 |
|-----------|------|---------|-------------|
| `instance_id` | `str` | `None` | 可选的官方任务精确标识符。 |
| `grader_template` | `str` | `None` | 带有运行中 Docker 守护进程的远程评分模板。 |
| `grader_python` | `str` | `python3` | 包含固定版本 ProgramBench 包的 Python 可执行文件。 |
| `grader_timeout` | `int` | `1800` | 评分命令的最大秒数。 |

## 使用方法

### 使用 CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets programbench \
    --agent-config '{"mode":"native","strategy":"function_calling","max_steps":200}' \
    --limit 10  # 正式评估时请删除此行
```

### 使用 Python

```python
from evalscope import TaskConfig, run_task
from evalscope.api.agent import NativeAgentConfig

task_cfg = TaskConfig(
    model='YOUR_MODEL',
    api_url='OPENAI_API_COMPAT_URL',
    api_key='EMPTY_TOKEN',
    datasets=['programbench'],
    agent_config=NativeAgentConfig(
        strategy='function_calling',
        max_steps=200,
    ),
    dataset_args={
        'programbench': {
            # extra_params: {}  # 使用默认额外参数
        }
    },
    limit=10,  # 正式评估时请删除此行
)

run_task(task_cfg=task_cfg)
```

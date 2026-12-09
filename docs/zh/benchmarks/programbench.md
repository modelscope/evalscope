# ProgramBench


## 概述

[ProgramBench](https://github.com/facebookresearch/ProgramBench) 评估智能体能否根据程序的可观察行为和文档重建该程序。

## 任务描述

- **任务类型**：洁净室程序重构
- **输入**：一个仅可执行的参考程序及其文档
- **输出**：源文件以及用于构建替代可执行文件的 `compile.sh` 脚本
- **领域**：命令行和终端软件

## 主要特点

- 包含来自 ProgramBench 1.2.5 的 200 个官方任务。
- 原生 Bash 智能体离线运行。官方评估器在独立的远程沙箱中编译并测试其提交内容。

## 评估说明

- `resolved` 是主要指标，衡量通过所有评分测试的任务比例。
  `test_pass_rate` 计算每个任务通过的测试比例的平均值。
- 测试归档默认从 ModelScope 加载。设置 `dataset_hub='huggingface'` 以使用上游仓库。
- 安装 `evalscope[programbench]` 并设置 `TaskConfig.sandbox.engine='e2b'` 以使用官方 E2B 或阿里云 Agent Sandbox。
  请参阅 [沙箱指南](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/sandbox.html#programbench-e2b)
  配置远程评分模板。


## 属性

| 属性 | 值 |
|----------|-------|
| **基准测试名称** | `programbench` |
| **数据集ID** | [evalscope/ProgramBench-Tests](https://modelscope.cn/datasets/evalscope/ProgramBench-Tests/summary) |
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
      "id": "f417bd99",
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

*注意：为显示目的，部分内容已截断。*

## 提示模板

**提示模板：**
```text
{question}
```

## 额外参数

| 参数 | 类型 | 默认值 | 描述 |
|-----------|------|---------|-------------|
| `instance_id` | `str` | `None` | 可选的精确官方任务标识符。 |
| `grader_template` | `str` | `None` | 带有运行中的 Docker 守护进程的远程评分模板。 |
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

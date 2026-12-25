# Project Eval

## 概述

评估外部生成的业务 Agent 评测集，依据其 harness 上报的终态检查打分。

## 任务描述

- **任务类型**：业务 Agent 对话，支持可选的 user 多轮脚本。
- **输入**：包含必填 question、可选 user messages 和只读终态检查的 JSONL 任务。
- **输出**：Agent 回复和终态检查证据。
- **领域**：拥有本地或远程业务状态的企业业务 Agent。

## 主要特性

- 消费外部编写的评测集；EvalScope 不读取项目源码。
- 检查定义由 harness 执行，并回传结构化结果。

## 评测说明

- 指标：task_pass。
- 任意检查为 `failed` 记 0 分；证据缺失的样本不计入通过率。

## 属性

| 属性 | 值 |
|----------|-------|
| **基准名称** | `project_eval` |
| **数据集 ID** | `project_eval` |
| **论文** | N/A |
| **标签** | `Agent` |
| **指标** | `task_pass` |
| **默认 Shots** | 0-shot |
| **评测 Split** | `N/A` |

## 数据统计

*暂无统计数据。*

## 样本示例

*暂无样本示例。*

## 提示模板

*未定义提示模板。*

## 使用方式

### CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets project_eval \
    --judge '{"strategy":"llm","models":[{"model_id":"YOUR_JUDGE_MODEL"}]}' \
    --limit 10  # 正式评测时删除这一行
```

### Python

```python
from evalscope import run_task
from evalscope.config import TaskConfig

task_cfg = TaskConfig(
    model='YOUR_MODEL',
    api_url='OPENAI_API_COMPAT_URL',
    api_key='EMPTY_TOKEN',
    datasets=['project_eval'],
    judge={'strategy': 'llm', 'models': [{'model_id': 'YOUR_JUDGE_MODEL'}]},
    limit=10,  # 正式评测时删除这一行
)

run_task(task_cfg=task_cfg)
```

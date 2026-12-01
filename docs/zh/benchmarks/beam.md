# BEAM


## 概述

BEAM 测试模型是否能在跨越多个会话的长对话中记住并应用信息。

## 任务描述

- **任务类型**：长上下文对话记忆问答
- **输入**：一段完整的对话，随后是一个问题
- **输出**：一个简短的回答；对于事件排序类问题，每行对应一个事件
- **领域**：对话记忆，包括回忆、偏好遵循和时间推理

## 主要特点

- 在四种对话长度上评估十种记忆能力。每个问题都独立使用相同的完整历史记录。
- 默认的 `100K` 划分在论文中被称为 128K。使用 `dataset_args.beam.subset_list` 来选择 `100K`、`500K`、`1M` 或 `10M`。

## 评估说明

- 每种能力的得分对每个对话赋予相等的权重。在同一上下文长度内，总体得分是所报告各项能力的平均值。
- [官方评分器](https://github.com/mohammadtavakoli78/BEAM/tree/b2da22eac88bb0874c64665f13457eb99835774a/src/evaluation) 使用一个温度为 0 的 `gpt-4.1-mini` 评判模型。无效的评判回复会导致相关题目被排除。
- 选择一个上下文窗口能够容纳完整对话和答案的模型端点。从 `--limit 1` 开始以评估单个对话。


## 属性

| 属性 | 值 |
|----------|-------|
| **基准测试名称** | `beam` |
| **数据集ID** | [evalscope/BEAM](https://modelscope.cn/datasets/evalscope/BEAM/summary) |
| **论文** | N/A |
| **标签** | `LongContext`, `QA` |
| **指标** | `beam_score` |
| **默认示例数** | 0-shot |
| **评估划分** | `100K` |


## 数据统计

| 指标 | 值 |
|--------|-------|
| 总样本数 | 400 |
| 提示词长度（平均） | 611803.27 字符 |
| 提示词长度（最小/最大） | 401299 / 901235 字符 |

## 样例示例

*无可用样例示例。*

## 提示模板

*未定义提示模板。*

## 使用方法

### 使用 CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets beam \
    --judge '{"strategy":"llm","models":[{"model_id":"YOUR_JUDGE_MODEL"}]}' \
    --limit 10  # 正式评估时请删除此行
```

### 使用 Python

```python
from evalscope import run_task
from evalscope.config import TaskConfig

task_cfg = TaskConfig(
    model='YOUR_MODEL',
    api_url='OPENAI_API_COMPAT_URL',
    api_key='EMPTY_TOKEN',
    datasets=['beam'],
    judge={'strategy': 'llm', 'models': [{'model_id': 'YOUR_JUDGE_MODEL'}]},
    limit=10,  # 正式评估时请删除此行
)

run_task(task_cfg=task_cfg)
```

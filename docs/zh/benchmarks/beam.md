# BEAM


## 概述

BEAM 评估模型从极长的多会话对话中回忆和应用信息的能力。此适配器运行全上下文基线。

## 任务描述

- **任务类型**：长上下文对话记忆问答
- **输入**：原始的用户和助手轮次，随后是一个探测问题
- **输出**：简短答案。事件排序问题每行一个事件。
- **领域**：回忆、偏好遵循、时间推理以及其他七种记忆能力

## 主要特点

- 包含 100 个对话和 2,000 个探测问题，涵盖四个已发布的规模。
- 默认的 `100K` 分割在论文中称为 128K。设置 `dataset_args.beam.subset_list` 以从 `100K`、`500K`、`1M` 和 `10M` 中选择一个或多个规模。
- ModelScope 镜像保留了两个官方发布版本。每个问题独立地看到相同的原始历史。
- 样本限制统计的是对话数量。对于来自单个对话的 20 个探测，请从 `--limit 1` 开始。

## 评估说明

- [参考评分器](https://github.com/mohammadtavakoli78/BEAM/tree/b2da22eac88bb0874c64665f13457eb99835774a/src/evaluation)为每个评分标准分配 0、0.5 或 1 分。事件排序使用归一化的 Kendall tau-b，前提是评判者将事件一对一地对齐。未定义的秩相关得分为零。
- 报告显示总体平均值以及每种记忆能力的平均值。参考实现使用一个温度为 0 的 `gpt-4.1-mini` 评判者。当评分标准等级或贪心事件对齐所需的评判者响应无效时，报告将排除这些问题。
- 事件排序在找到某行的第一个匹配项后停止比较该行。为了限制评判者请求的数量，超过 32 行的响应将被排除。
- 选择能够接受完整对话和输出预算的模型和传输方式。EvalScope 发送完整的历史记录并独立启动每个探测，因此修剪历史记录或延续早期探测的参考运行会使用不同的输入。此适配器涵盖了全上下文基线。


## 属性

| 属性 | 值 |
|----------|-------|
| **基准测试名称** | `beam` |
| **数据集ID** | [evalscope/BEAM](https://modelscope.cn/datasets/evalscope/BEAM/summary) |
| **论文** | N/A |
| **标签** | `LongContext`, `QA` |
| **指标** | `beam_score` |
| **默认示例数** | 0-shot |
| **评估分割** | `100K` |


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

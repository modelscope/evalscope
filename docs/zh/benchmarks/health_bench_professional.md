# HealthBench Professional


## 概述

HealthBench Professional 评估模型对临床医生提出的问题和任务的回答。公开基准测试包含 525 段对话，并附有由医师编写的评分标准。

## 任务描述

- **任务类型**：医学对话与专业任务完成
- **输入**：以临床医生请求结尾的原始对话
- **输出**：助手的下一条回复
- **领域**：临床咨询、医学写作和研究

## 主要特点

- ModelScope 镜像包含了全部 525 个公开示例，以及原始对话和评分标准。
- 医师回复和基准测试金丝雀字符串（canary strings）已从模型提示词和评判提示词中排除。

## 评估说明

- 评判器将每个标准标记为“满足”或“未满足”。满足标准的正分之和除以所有正分的总和。
- 主分数会对最终答案超过 2,000 字符的部分进行惩罚：每超出 500 字符扣除 0.0147 分，较短的答案则获得相应加分。两个分数在裁剪到 [0, 1] 区间之前，会先对所有示例取平均值。
- 对于 [OpenAI 公开参考配置](https://github.com/openai/simple-evals/blob/652c89d0ca9df547706735883097e9537d40dc47/simple_evals.py)，请配置一个评判器，其模型 ID 为 `gpt-5.4-2026-03-05`，评估类型为 `openai_responses_api`，并将 `generation_config.reasoning_effort` 设置为 `low`。
- 如果评判器运行失败，该样本将被排除。使用其他评判模型得到的结果可能与 OpenAI 的结果不同。


## 属性

| 属性 | 值 |
|----------|-------|
| **基准测试名称** | `health_bench_professional` |
| **数据集ID** | [evalscope/HealthBench-Professional](https://modelscope.cn/datasets/evalscope/HealthBench-Professional/summary) |
| **论文** | N/A |
| **标签** | `Knowledge`, `Medical`, `QA` |
| **指标** | `overall_score_length_adjusted`, `overall_score` |
| **默认示例数** | 0-shot |
| **评估划分** | `test` |
| **聚合方式** | `clipped_mean` |


## 数据统计

| 指标 | 值 |
|--------|-------|
| 总样本数 | 525 |
| 提示词长度（平均） | 2278.55 字符 |
| 提示词长度（最小/最大） | 11 / 30248 字符 |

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
    --datasets health_bench_professional \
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
    datasets=['health_bench_professional'],
    judge={'strategy': 'llm', 'models': [{'model_id': 'YOUR_JUDGE_MODEL'}]},
    limit=10,  # 正式评估时请删除此行
)

run_task(task_cfg=task_cfg)
```

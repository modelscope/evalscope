# HealthBench Professional


## 概述

HealthBench Professional 评估模型对临床医生提出的问题和任务的回答。公开基准测试包含 525 段对话，并附有由医生编写的评分标准。

## 任务描述

- **任务类型**：医疗对话与专业任务完成
- **输入**：以临床医生请求结尾的原始对话
- **输出**：助手的下一条回复
- **领域**：临床咨询、医学写作和研究

## 主要特点

- ModelScope 镜像包含了全部 525 个公开示例，以及原始对话和评分标准细则。
- 医生回复和基准测试金丝雀字符串（canary strings）已从模型提示词和评审提示词中排除。

## 评估说明

- 评审员将每个标准标记为“满足”或“不满足”。将所有满足标准的分值相加，包括负分。
  将该总分除以评分标准中所有正分的总和。
- 主分数对于最终答案超过 2,000 字符的部分，每 500 个字符扣除 0.0147 分，较短的答案则有相应的加分。两个分数在示例间取平均值后，裁剪至 [0, 1] 区间。
- 对于 [OpenAI 公开参考配置](https://github.com/openai/simple-evals/blob/652c89d0ca9df547706735883097e9537d40dc47/simple_evals.py)，请配置一个评审员，其模型 ID 为 `gpt-5.4-2026-03-05`，评估类型为 `openai_responses_api`，并将 `generation_config.reasoning_effort` 设置为 `low`。
- 若评审失败，则排除该样本。使用其他评审模型的结果可能与 OpenAI 的结果不同。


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

# HealthBench Professional


## 概述

HealthBench Professional 测试模型对临床医生请求的响应能力。

## 任务描述

- **任务类型**：医疗对话与专业任务完成
- **输入**：以临床医生请求结尾的对话
- **输出**：下一个助手回复
- **领域**：临床咨询、医学写作和研究

## 主要特点

- 评分标准由医生为每个对话编写。
- 标准可为有用的临床内容加分，或为错误扣分。

## 评估说明

- 报告展示评分细则分数和经过长度调整的主要分数。该调整对于超过 2,000 字符的部分，每 500 字符减去 0.0147；对于低于 2,000 字符的部分给予相应奖励。分数在裁剪到 [0, 1] 之前进行平均。
- 为了匹配 [OpenAI 参考配置](https://github.com/openai/simple-evals/blob/652c89d0ca9df547706735883097e9537d40dc47/simple_evals.py)，请使用一个带有 `openai_responses_api` 和 `generation_config.reasoning_effort='low'` 的 `gpt-5.4-2026-03-05` 评判器。结果可能会因评判器的不同而有所变化。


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
| 提示词长度（平均值） | 2278.55 字符 |
| 提示词长度（最小/最大） | 11 / 30248 字符 |

## 样例示例

*暂无可用样例示例。*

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

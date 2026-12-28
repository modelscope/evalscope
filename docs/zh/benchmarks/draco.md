# DRACO

## 概述

DRACO 测试智能体是否能够研究开放式问题，并撰写准确、完整且有充分来源支持的报告。

## 任务描述

- **任务类型**：网络研究与报告撰写
- **输入**：一个研究请求
- **输出**：一份在需要时包含来源引用的报告
- **领域**：金融、技术、法律、学术研究及其他领域

## 主要特点

- 专家评分标准评估事实准确性、深度、呈现方式以及来源质量。这些标准既可以奖励优势表现，也可以对错误进行扣分。
- 报告按领域细分结果。

## 评估说明

- 主要得分加权了评分标准的各项指标。报告还显示了达标指标的占比，既认可展现出的优势，也认可避免的错误。失败的评判员评估将排除受影响的任务。
- 配置具有可用网络搜索和页面检索工具的智能体。默认由被测模型评分。如需指定其他裁判模型，请设置 `judge.models`。为了匹配[论文的裁判模型设置](https://arxiv.org/html/2602.11685v1#S4.SS2)，请使用 Gemini 3 Pro 配合 `judge.repeats=5` 和 `judge.aggregation='mean'`。
- 评分成本随着评分标准数量和评判员重复次数的增加而增长。对于冒烟测试，请从一个领域开始并使用 `--limit 1`。

对于原生 CLI 示例，请通过以下选项提供网络搜索和页面检索 MCP 端点。在 Python 中，请在 `NativeAgentConfig(mcp_servers=[...])` 中传递相同的端点。

```bash
--agent-config '{"mode":"native","strategy":"function_calling","max_steps":8,"mcp_servers":[{"type":"http","url":"https://YOUR_SEARCH_MCP/mcp"}]}'
```

## 属性

| 属性 | 值 |
|----------|-------|
| **基准测试名称** | `draco` |
| **数据集ID** | [evalscope/DRACO](https://modelscope.cn/datasets/evalscope/DRACO/summary) |
| **论文** | [Paper](https://arxiv.org/abs/2602.11685) |
| **标签** | `Agent`, `Knowledge`, `Retrieval` |
| **指标** | `normalized_score`, `pass_rate` |
| **默认示例数** | 0-shot |
| **评估划分** | `test` |


## 数据统计

| 指标 | 值 |
|--------|-------|
| 总样本数 | 100 |
| 提示词长度（平均值） | 801.42 字符 |
| 提示词长度（最小/最大值） | 125 / 1596 字符 |

**各子集统计：**

| 子集 | 样本数 | 提示词平均值 | 提示词最小值 | 提示词最大值 |
|--------|---------|-------------|------------|------------|
| `academic` | 12 | 799.5 | 429 | 1056 |
| `finance` | 20 | 973.8 | 418 | 1596 |
| `general_knowledge` | 9 | 853.22 | 493 | 1492 |
| `law` | 6 | 1085 | 246 | 1305 |
| `medicine` | 6 | 940.83 | 441 | 1563 |
| `needle_in_a_haystack` | 6 | 478.33 | 125 | 1089 |
| `personalized_assistant` | 6 | 744.33 | 512 | 933 |
| `shopping_product_comparison` | 16 | 610.25 | 401 | 872 |
| `technology` | 10 | 617.3 | 201 | 1090 |
| `ux_design` | 9 | 885 | 450 | 984 |

## 样例示例

**子集**: `academic`

```json
{
  "input": [
    {
      "id": "1962727c",
      "content": "I'm examining the methodological tensions in Difference-in-Differences (DiD) estimation following the \"staggered adoption\" critique articulated by Goodman-Bacon (2021) and subsequent work by Callaway and Sant'Anna, Sun and Abraham, and Borusy ... [TRUNCATED 514 chars] ...  applications published 2020-2024, based on adoption rates and whether authors justify their choice through Monte Carlo simulations or sensitivity analyses. How do these newer estimators address Roth's (2022) concerns about pre-trend testing?"
    }
  ],
  "target": "{\"id\": \"staggered-did-methodology-evaluation\", \"sections\": [{\"id\": \"factual-accuracy\", \"title\": \"Factual Accuracy\", \"criteria\": [{\"id\": \"twfe-variance-weighted-decomposition\", \"weight\": 10, \"requirement\": \"States TWFE coefficient is variance- ... [TRUNCATED 9599 chars] ... , JPE) for 2020-2024 period with field-specific examples\"}, {\"id\": \"informal-methods-sources\", \"weight\": -10, \"requirement\": \"Cites blog posts, Twitter threads, or informal tutorials as primary sources for econometric methodology claims\"}]}]}",
  "id": 0,
  "group_id": 0,
  "subset_key": "academic",
  "metadata": {
    "id": "0c2c668a-c3bf-41af-93c9-b5614ff63508",
    "domain": "Academic"
  }
}
```

*注意：为显示目的，部分内容已截断。*

## 提示模板

**提示模板:**
```text
{question}
```

## 使用方法

### 使用 CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets draco \
    --agent-config '{"mode":"native","strategy":"function_calling","max_steps":30}' \
    --judge '{"strategy":"llm","models":[{"model_id":"YOUR_JUDGE_MODEL"}]}' \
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
    datasets=['draco'],
    agent_config=NativeAgentConfig(
        strategy='function_calling',
        max_steps=30,
    ),
    judge={'strategy': 'llm', 'models': [{'model_id': 'YOUR_JUDGE_MODEL'}]},
    dataset_args={
        'draco': {
            # subset_list: ['academic', 'finance', 'general_knowledge']  # 可选，用于评估特定子集
        }
    },
    limit=10,  # 正式评估时请删除此行
)

run_task(task_cfg=task_cfg)
```

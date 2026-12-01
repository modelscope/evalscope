# DRACO

## 概述

DRACO（Deep Research Accuracy, Completeness, and Objectivity）用于评估那些针对开放式问题进行研究并撰写有来源支持的报告的系统。

## 任务描述

- **任务类型**：单轮深度研究，采用专家评分标准进行评级
- **输入**：自然语言形式的研究请求
- **输出**：包含来源引用的研究报告（在需要时）
- **领域**：涵盖金融、技术、法律和学术研究等十个领域

## 主要特点

- 公开的英文测试集包含 100 个任务和 3,934 项独立评分标准。EvalScope 为每个领域报告一个子集。
- 评分标准涵盖事实准确性、分析的广度与深度、呈现质量以及引用质量。某项标准既可以奖励期望的特性，也可以对错误进行扣分。
- EvalScope 默认加载 [ModelScope 镜像](https://modelscope.cn/datasets/evalscope/DRACO/summary)。[官方数据集](https://huggingface.co/datasets/perplexity-ai/draco)也可通过 `--dataset-hub huggingface` 获取。

## 评估说明

- 被测系统接收已发布的查询。完整运行需要一个具备网络搜索和抓取工具的代理。
  如果原生代理在仍在搜索时耗尽了其步骤预算，它将获得最后一次机会来撰写报告。
- [论文](https://arxiv.org/html/2602.11685v1#S4.SS2)使用 `MET` 或 `UNMET` 独立对每个标准进行评分。
  `normalized_score`（主要指标）将 MET 标准的带符号权重之和除以总正权重，并将每个任务的分数裁剪到 [0, 1] 范围内。`pass_rate` 是标记为 MET 的正向标准或标记为 UNMET 的负向标准的比例。这两个指标均在任务上取平均值并以比率形式报告。
- 配置 `judge.models` 以指定评判端点和模型 ID。论文使用 Gemini 3 Pro 作为其主要评判模型，并对每个响应平均五次独立的评分运行。设置 `judge.repeats=5` 和 `judge.aggregation='mean'` 以采用相同的重复协议。分数取决于评判模型和被测代理的网络配置。
- 完整拆分每次评判和重复需要 3,934 次 LLM 评判请求。包含无效或失败的标准判定的运行将被排除在评分之外。建议从一个子集和较小的样本限制开始进行冒烟测试。

对于原生冒烟测试，请将 CLI 示例中的代理配置替换为以下选项。
使用提供网络搜索和抓取功能的 Streamable HTTP MCP 服务器的 URL。在 Python 中，通过 `NativeAgentConfig(mcp_servers=[...])` 传递相同的服务器。下面的通用示例使用了一个没有网络工具的代理。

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

| 指标 | 数值 |
|--------|-------|
| 总样本数 | 100 |
| 提示词长度（平均值） | 801.42 字符 |
| 提示词长度（最小/最大） | 125 / 1596 字符 |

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
      "id": "b5da9236",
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

*注：部分内容为显示目的已截断。*

## 提示模板

**提示模板：**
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

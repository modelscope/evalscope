# DRACO

## Overview

DRACO tests whether an agent can research open-ended questions and write accurate, complete, well-sourced reports.

## Task Description

- **Task Type**: Web research and report writing
- **Input**: A research request
- **Output**: A report with source citations where required
- **Domain**: Finance, technology, law, academic research, and other fields

## Key Features

- Expert rubrics assess factual accuracy, depth, presentation, and source quality. Criteria can reward strengths or penalize errors.
- The report breaks down results by domain.

## Evaluation Notes

- The primary score weights rubric criteria. The report also shows the share of criteria met, giving credit for both strengths demonstrated and errors avoided. Failed judge evaluations exclude the affected task.
- Configure an agent with working web search and page retrieval tools. The evaluated model grades responses by default. Set `judge.models` to use a separate judge. To match the [paper's judge setup](https://arxiv.org/html/2602.11685v1#S4.SS2), use Gemini 3 Pro with `judge.repeats=5` and `judge.aggregation='mean'`.
- Grading cost grows with the number of rubric criteria and judge repeats. For a smoke test, start with one domain and `--limit 1`.

For the native CLI example, supply a web search and page retrieval MCP endpoint with the following option. In Python, pass the same endpoint in `NativeAgentConfig(mcp_servers=[...])`.

```bash
--agent-config '{"mode":"native","strategy":"function_calling","max_steps":8,"mcp_servers":[{"type":"http","url":"https://YOUR_SEARCH_MCP/mcp"}]}'
```

## Properties

| Property | Value |
|----------|-------|
| **Benchmark Name** | `draco` |
| **Dataset ID** | [evalscope/DRACO](https://modelscope.cn/datasets/evalscope/DRACO/summary) |
| **Paper** | [Paper](https://arxiv.org/abs/2602.11685) |
| **Tags** | `Agent`, `Knowledge`, `Retrieval` |
| **Metrics** | `normalized_score`, `pass_rate` |
| **Default Shots** | 0-shot |
| **Evaluation Split** | `test` |


## Data Statistics

| Metric | Value |
|--------|-------|
| Total Samples | 100 |
| Prompt Length (Mean) | 801.42 chars |
| Prompt Length (Min/Max) | 125 / 1596 chars |

**Per-Subset Statistics:**

| Subset | Samples | Prompt Mean | Prompt Min | Prompt Max |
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

## Sample Example

**Subset**: `academic`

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

*Note: Some content was truncated for display.*

## Prompt Template

**Prompt Template:**
```text
{question}
```

## Usage

### Using CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets draco \
    --agent-config '{"mode":"native","strategy":"function_calling","max_steps":30}' \
    --judge '{"strategy":"llm","models":[{"model_id":"YOUR_JUDGE_MODEL"}]}' \
    --limit 10  # Remove this line for formal evaluation
```

### Using Python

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
            # subset_list: ['academic', 'finance', 'general_knowledge']  # optional, evaluate specific subsets
        }
    },
    limit=10,  # Remove this line for formal evaluation
)

run_task(task_cfg=task_cfg)
```

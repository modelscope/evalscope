# GraphWalks


## Overview

GraphWalks asks a model to read a large graph described in text and find the requested nodes.

## Task Description

- **Task Type**: Breadth-first search (BFS) and finding parent nodes
- **Input**: A directed graph and an operation to perform
- **Output**: Node IDs on the final line, such as `Final Answer: [node1, node2]`
- **Domain**: Long-context reasoning over graphs

## Key Features

- 1,150 questions across the `bfs` and `parents` subsets.
- Each official prompt includes four examples with answers.

## Evaluation Notes

- [OpenAI's grader](https://huggingface.co/datasets/openai/graphwalks/blob/be6cc6ecf9b4d495b07d1ff53d2a16598e90fed7/README.md) compares node sets using **F1** (primary), precision, and recall. An invalid final answer scores zero.
- EvalScope reports scores by task. [OpenAI's results](https://openai.com/index/gpt-4-1/) also group questions by context length.
- EvalScope loads the [ModelScope mirror](https://modelscope.cn/datasets/evalscope/GraphWalks/summary) by default. Use `--dataset-hub huggingface` for the OpenAI dataset directly.
- Prompts reach 1.75 million characters. Allow room for the full input and answer in the model's context window. Use `--limit 1` to try one question per subset.


## Properties

| Property | Value |
|----------|-------|
| **Benchmark Name** | `graphwalks` |
| **Dataset ID** | [evalscope/GraphWalks](https://modelscope.cn/datasets/evalscope/GraphWalks/summary) |
| **Paper** | N/A |
| **Tags** | `LongContext`, `Reasoning` |
| **Metrics** | `f1`, `precision`, `recall` |
| **Default Shots** | 0-shot |
| **Evaluation Split** | `train` |


## Data Statistics

| Metric | Value |
|--------|-------|
| Total Samples | 1,150 |
| Prompt Length (Mean) | 418581.74 chars |
| Prompt Length (Min/Max) | 2709 / 1748364 chars |

**Per-Subset Statistics:**

| Subset | Samples | Prompt Mean | Prompt Min | Prompt Max |
|--------|---------|-------------|------------|------------|
| `bfs` | 550 | 437486.04 | 2788 | 1748364 |
| `parents` | 600 | 401252.79 | 2709 | 1748284 |

## Sample Example

**Subset**: `bfs`

```json
{
  "input": [
    {
      "id": "04763998",
      "content": "\nYou will be given a graph as a list of directed edges. All nodes are at least degree 1. You will also get a description of an operation to perform on the graph.\nYour job is to execute the operation on the graph and return the set of nodes th ... [TRUNCATED 2304 chars] ... ne of your response. For example, if the operation returns the set of nodes [node1, node2, node3], your response should be:\nFinal Answer: [node1, node2, node3]\nIf the operation returns the empty set, your response should be:\nFinal Answer: []\n"
    }
  ],
  "target": "[]",
  "id": 0,
  "group_id": 0,
  "subset_key": "bfs",
  "metadata": {
    "problem_type": "bfs",
    "prompt_chars": 2650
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
    --datasets graphwalks \
    --limit 10  # Remove this line for formal evaluation
```

### Using Python

```python
from evalscope import run_task
from evalscope.config import TaskConfig

task_cfg = TaskConfig(
    model='YOUR_MODEL',
    api_url='OPENAI_API_COMPAT_URL',
    api_key='EMPTY_TOKEN',
    datasets=['graphwalks'],
    dataset_args={
        'graphwalks': {
            # subset_list: ['bfs', 'parents']  # optional, evaluate specific subsets
        }
    },
    limit=10,  # Remove this line for formal evaluation
)

run_task(task_cfg=task_cfg)
```

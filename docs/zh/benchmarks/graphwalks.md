# GraphWalks


## 概述

GraphWalks 要求模型阅读文本中描述的大型图，并找到请求的节点。

## 任务描述

- **任务类型**：广度优先搜索（BFS）和查找父节点
- **输入**：一个有向图以及要执行的操作
- **输出**：最后一行中的节点 ID，例如 `Final Answer: [node1, node2]`
- **领域**：基于图的长上下文推理

## 主要特点

- 在 `bfs` 和 `parents` 子集中共有 1,150 个问题。
- 每个官方提示包含四个带答案的示例。

## 评估说明

- [OpenAI 的评分器](https://huggingface.co/datasets/openai/graphwalks/blob/be6cc6ecf9b4d495b07d1ff53d2a16598e90fed7/README.md)使用 **F1**（主要指标）、精确率和召回率来比较节点集。无效的最终答案得分为零。
- EvalScope 按任务报告分数。[OpenAI 的结果](https://openai.com/index/gpt-4-1/)也按上下文长度对问题进行分组。
- EvalScope 默认加载 [ModelScope 镜像](https://modelscope.cn/datasets/evalscope/GraphWalks/summary)。若要直接使用 OpenAI 数据集，请使用 `--dataset-hub huggingface`。
- 提示词长度可达 175 万字符。请确保模型的上下文窗口有足够的空间容纳完整的输入和答案。使用 `--limit 1` 可以尝试每个子集中的一个问题。


## 属性

| 属性 | 值 |
|----------|-------|
| **基准测试名称** | `graphwalks` |
| **数据集ID** | [evalscope/GraphWalks](https://modelscope.cn/datasets/evalscope/GraphWalks/summary) |
| **论文** | N/A |
| **标签** | `LongContext`, `Reasoning` |
| **指标** | `f1`, `precision`, `recall` |
| **默认样本数** | 0-shot |
| **评估划分** | `train` |


## 数据统计

| 指标 | 值 |
|--------|-------|
| 总样本数 | 1,150 |
| 提示词长度（平均值） | 418581.74 字符 |
| 提示词长度（最小/最大） | 2709 / 1748364 字符 |

**各子集统计：**

| 子集 | 样本数 | 提示词平均值 | 提示词最小值 | 提示词最大值 |
|--------|---------|-------------|------------|------------|
| `bfs` | 550 | 437486.04 | 2788 | 1748364 |
| `parents` | 600 | 401252.79 | 2709 | 1748284 |

## 样例示例

**子集**: `bfs`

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

*注意：为显示目的，部分内容已截断。*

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
    --datasets graphwalks \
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
    datasets=['graphwalks'],
    dataset_args={
        'graphwalks': {
            # subset_list: ['bfs', 'parents']  # 可选，用于评估特定子集
        }
    },
    limit=10,  # 正式评估时请删除此行
)

run_task(task_cfg=task_cfg)
```

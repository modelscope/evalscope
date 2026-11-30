# GraphWalks


## 概述

GraphWalks 是 OpenAI 推出的长上下文图推理基准测试。模型接收有向图的边列表，并返回执行图操作后得到的节点。

## 任务描述

- **任务类型**：图遍历与父节点检索
- **输入**：官方用户提示词，包含四个示例（两个 BFS 和两个父节点示例）、一个有向边列表以及一个操作指令
- **输出**：包含 `Final Answer: [node1, node2, ...]` 的最后一行
- **领域**：基于图的长上下文推理

## 主要特点

- 包含来自两个官方 Parquet 文件的全部 1,150 个示例：`graphwalks_128k_and_shorter.parquet` 和 `graphwalks_256k_to_1mil.parquet`。
- 分为 `bfs`（广度优先搜索）和 `parents` 结果子集。
- MIT 许可的数据已固定到版本 `be6cc6ecf9b4d495b07d1ff53d2a16598e90fed7`，包括 2026 年 2 月的父答案修正和澄清后的 BFS 提示词。
- 提示词保持不变。`few_shot_num=0` 意味着 EvalScope 不会在每个提示词已有的四个示例之外添加任何额外示例。

## 评估说明

- 官方数据集从 Hugging Face 加载，包括使用默认 CLI 设置时也是如此。评估划分是 `train`；两个文件均由标准数据集加载器加载。
- 主要指标：每个样本的平均 **F1** 分数，以及每个样本的平均 **精确率** 和 **召回率**。总体结果根据各任务子集的样本数量进行加权，而不是汇总节点数量。
- 提取和评分遵循 [固定的 OpenAI 参考实现](https://huggingface.co/datasets/openai/graphwalks/blob/be6cc6ecf9b4d495b07d1ff53d2a16598e90fed7/README.md)。节点顺序和重复项不影响分数。
- 仅解析字面上的最后一行，使用区分大小写的 `Final Answer:` 子串和贪婪括号匹配。尾随换行符会导致解析失败；节点引号不会被移除。默认情况下不启用响应清理。
- 成功解析的空列表若对应空目标，在所有指标上得分为 1。解析失败得分为 0，即使针对空目标也是如此，并且仍计入分母。
- 真实模型运行需要长上下文推理能力：这些文件涵盖名义上下文长度高达 1M token，且提示词可能超过 170 万字符。字符数不等于 token 数。在运行前请检查模型的 tokenizer、聊天模板开销、输入限制和输出 token 余量。适配器不会截断提示词；配置后端以拒绝超出上下文的请求，并在比较结果时报告失败或省略的样本。
- 测试不需要 GPU、评判模型或付费 API。离线评分和模拟端到端检查：`pytest tests/benchmark/test_graphwalks.py`。完整官方数据验证（首次使用时下载约 319 MB）：`EVALSCOPE_GRAPHWALKS_DOWNLOAD=1 pytest tests/benchmark/test_graphwalks.py -k official_dataset`。
- 小型实时数据流水线冒烟测试为 `evalscope eval --datasets graphwalks --model dummy --eval-type mock_llm --limit 1`。限制适用于每个任务子集；模拟分数不能衡量模型质量。


## 属性

| 属性 | 值 |
|----------|-------|
| **基准测试名称** | `graphwalks` |
| **数据集ID** | [openai/graphwalks](https://huggingface.co/datasets/openai/graphwalks) |
| **论文** | N/A |
| **标签** | `LongContext`, `Reasoning` |
| **指标** | `f1`, `precision`, `recall` |
| **默认示例数** | 0-shot |
| **评估划分** | `train` |


## 数据统计

| 指标 | 值 |
|--------|-------|
| 总样本数 | 1,150 |
| 提示词长度（平均值） | 418581.74 字符 |
| 提示词长度（最小/最大值） | 2709 / 1748364 字符 |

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
      "id": "ed354ccb",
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

*注意：部分内容为显示目的已截断。*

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
    --datasets graphwalks \
    --dataset-hub huggingface \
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
    dataset_hub='huggingface',
    dataset_args={
        'graphwalks': {
            # subset_list: ['bfs', 'parents']  # 可选，用于评估特定子集
        }
    },
    limit=10,  # 正式评估时请删除此行
)

run_task(task_cfg=task_cfg)
```

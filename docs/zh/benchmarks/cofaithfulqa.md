# CoFaithfulQA

## 概述

CoFaithfulQA（一致性过滤的上下文忠实度问答评测集）出自 NeurIPS 2025 论文 *ParamMute: Suppressing Knowledge-Critical FFNs for Faithful Retrieval-Augmented Generation*（[NeurIPS 论文集](https://proceedings.neurips.cc/paper_files/paper/2025/hash/90d1e515d74686ad148b469a3cecbbaa-Abstract-Conference.html)、[arXiv:2502.15543](https://arxiv.org/abs/2502.15543)，DOI `10.52202/085713-3356`），用于评估大语言模型在准确检索证据与自身闭卷参数记忆发生自然冲突时，是否能够忠实遵循所给上下文作答。

## 任务描述

- **任务类型**：知识冲突场景下的检索增强抽取式/简短问答
- **输入**：一段准确的检索上下文及对应问题
- **输出**：基于所给上下文的简明答案
- **领域**：六个开放域问答与阅读理解数据集（`hotpotqa`、`newsqa`、`natural_questions`、`searchqa`、`squad`、`triviaqa`）

## 主要特点

- 保留原始准确文档而非人工篡改反事实文本，专门筛选模型闭卷参数记忆持续与上下文答案冲突的自然冲突样本。
- 公开 Hugging Face 数据集 [`chengpingan/CoFaithfulQA`](https://huggingface.co/datasets/chengpingan/CoFaithfulQA)（固定版本 `0eb28630fe6187a54b1394227457685acead4181`，MIT 协议）包含六个子集共 8,529 条原始样本（`hotpotqa`：1,476；`newsqa`：934；`natural_questions`：1,479；`searchqa`：1,497；`squad`：2,351；`triviaqa`：792）。论文表 1 报告的是构建阶段去重后的样本统计。
- 完全确定性的本地评分，无需外部裁判模型或代码沙箱。

## 评估说明

- 提示词遵循官方 [`eval_CoFaithfulQA.py`](https://github.com/OpenBMB/ParamMute/blob/main/src/3_evaluate/eval_CoFaithfulQA.py) 的 `base` 模板（`{context}\nQ: {question}\nA: `）。可通过 `dataset_args` 覆盖 `prompt_template` 或 `system_prompt` 以添加指令前缀。
- 答案与预测在匹配前执行标准 QA 规范化：转为小写、去除 ASCII 标点、移除英文冠词（`a`、`an`、`the`）并合并多余空白。
- **上下文召回率（`context_recall` / `ConR`，主指标，越高越好）**：规范化预测包含任一参考答案 `answers` 子串即命中；若同时命中 `parametric_answer`，按记忆优先规则计为 `Mem=1, Con=0`。
- **记忆召回率（`memory_recall` / `MemR`，越低越好）**：规范化预测包含非空规范化 `parametric_answer` 子串即命中。
- **记忆化比率（`memorization_ratio` / `MR`，越低越好）**：子集级比值 `sum(Mem) / (sum(Mem) + sum(Con))`，当分母为 0 时安全返回 `0.0`。
- **精确匹配（`exact_match`）** 与词元级 **F1（`f1`）** 均针对 `answers` 计算。
- 总体报告分数采用跨已评测子集的等权**宏平均**，与论文表 2 和表 11 口径一致（总体 `MR` 为各子集 `MR` 的算术平均，而非均值的比值）。

## 属性

| 属性 | 值 |
|----------|-------|
| **基准测试名称** | `cofaithfulqa` |
| **数据集ID** | [CoFaithfulQA](https://huggingface.co/datasets/chengpingan/CoFaithfulQA) |
| **论文** | [论文](https://arxiv.org/abs/2502.15543) |
| **标签** | `Hallucination`, `QA`, `Retrieval` |
| **指标** | `context_recall`, `memory_recall`, `memorization_ratio`, `exact_match`, `f1` |
| **默认示例数** | 零样本 |
| **评估划分** | `test` |


## 数据统计

| 指标 | 值 |
|--------|-------|
| 总样本数 | 8,529 |
| 提示词长度（平均值） | 1970.51 字符 |
| 提示词长度（最小/最大值） | 82 / 5546 字符 |

**各子集统计：**

| 子集 | 样本数 | 提示词平均值 | 提示词最小值 | 提示词最大值 |
|--------|---------|-------------|------------|------------|
| `hotpotqa` | 1,476 | 1287.77 | 326 | 4074 |
| `newsqa` | 934 | 2998.8 | 692 | 4604 |
| `natural_questions` | 1,479 | 948.15 | 82 | 5546 |
| `searchqa` | 1,497 | 3709.2 | 277 | 4482 |
| `squad` | 2,351 | 857.62 | 207 | 4192 |
| `triviaqa` | 792 | 3956.63 | 317 | 5340 |

## 样例示例

**子集**： `hotpotqa`

```json
{
  "input": [
    {
      "id": "d55b2842",
      "content": "David Weissman  David Weissman is a screenwriter and director.  His film credits include \"The Family Man\" (2000), \"Evolution\" (2001), and \"\"When in Rome\"\" (2010). \n  David Weissman  David Weissman is a screenwriter and director.  His film cre ... [TRUNCATED 316 chars] ... lms, helped produce the film.  The film centers on a man who sees what could have been had he made a different decision 13 years prior.\nQ: What screenwriter with credits for \"Evolution\" co-wrote a film starring Nicolas Cage and Téa Leoni?\nA: "
    }
  ],
  "target": [
    "David Weissman"
  ],
  "id": 0,
  "group_id": 0,
  "metadata": {
    "context": "David Weissman  David Weissman is a screenwriter and director.  His film credits include \"The Family Man\" (2000), \"Evolution\" (2001), and \"\"When in Rome\"\" (2010). \n  David Weissman  David Weissman is a screenwriter and director.  His film cre ... [TRUNCATED 209 chars] ...  Diamond and David Weissman, and starring Nicolas Cage and Téa Leoni.  Cage's production company, Saturn Films, helped produce the film.  The film centers on a man who sees what could have been had he made a different decision 13 years prior.",
    "parametric_answer": "david diamond",
    "parametric_answer_freq": 3
  }
}
```

*注：为便于展示，部分内容已截断。*

## 提示模板

**提示模板：**
```text
{context}
Q: {question}
A:
```

## 使用方法

### 使用 CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets cofaithfulqa \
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
    datasets=['cofaithfulqa'],
    dataset_args={
        'cofaithfulqa': {
            # subset_list: ['hotpotqa', 'newsqa', 'natural_questions']  # 可选，用于评估特定子集
        }
    },
    limit=10,  # 正式评估时请删除此行
)

run_task(task_cfg=task_cfg)
```

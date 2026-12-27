# CoFaithfulQA

## 概述

CoFaithfulQA（Consistency-filtered Contextual Faithfulness QA，一致性过滤的上下文忠实性问答）在 NeurIPS 2025 论文 *ParamMute: Suppressing Knowledge-Critical FFNs for Faithful Retrieval-Augmented Generation* ([NeurIPS Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/90d1e515d74686ad148b469a3cecbbaa-Abstract-Conference.html), [arXiv:2502.15543](https://arxiv.org/abs/2502.15543), DOI `10.52202/085713-3356`) 中提出，用于评估当检索到的证据与模型的闭卷参数化记忆冲突时，LLMs 是否遵循准确的检索段落。

## 任务描述

- **任务类型**：知识冲突下的检索增强抽取式/短答案问答
- **输入**：准确的检索上下文段落与问题配对
- **输出**：基于所提供上下文的简洁答案
- **领域**：六个开放域和阅读理解问答数据集（`hotpotqa`、`newsqa`、`natural_questions`、`searchqa`、`squad`、`triviaqa`）

## 主要特点

- 保留原始准确段落，而非注入合成的反事实编辑，选择闭卷参数化答案与上下文支持答案持续不一致的实例。
- 包含分布在六个子集中的 8,529 条原始数据行（`hotpotqa`: 1,476；`newsqa`: 934；`natural_questions`: 1,479；`searchqa`: 1,497；`squad`: 2,351；`triviaqa`: 792；MIT 许可证）。论文中的表 1 报告了去重后的构建数量。
- 默认加载已验证的 ModelScope 版本 [`pingan1112321/CoFaithfulQA`](https://modelscope.cn/datasets/pingan1112321/CoFaithfulQA)（固定修订版 `2d1eb36dfaf5790b9e2809fc16cc79735ef6ba57`），并支持通过 `dataset_hub='huggingface'` 加载字节级一致的 Hugging Face 版本 [`chengpingan/CoFaithfulQA`](https://huggingface.co/datasets/chengpingan/CoFaithfulQA)（固定修订版 `0eb28630fe6187a54b1394227457685acead4181`）。
- 完全确定性的本地评分，无需外部 LLM 评判器或沙箱环境。

## 评估说明

- 默认使用 ModelScope（`pingan1112321/CoFaithfulQA`）。设置 `dataset_hub='huggingface'` 可从 Hugging Face（`chengpingan/CoFaithfulQA`）加载，或通过 `local_path` / `dataset_hub='local'` 指定本地目录（或与单子集 `subset_list` 匹配的单个子集 JSONL 文件）。
- 提示词遵循来自 [`eval_CoFaithfulQA.py`](https://github.com/OpenBMB/ParamMute/blob/main/src/3_evaluate/eval_CoFaithfulQA.py) (`{context}\nQ: {question}\nA: `) 的官方 `base` 模板。
  通过 `dataset_args` 覆盖 `prompt_template` 或 `system_prompt` 以添加指令前缀。
- 答案和预测经过归一化处理：转换为小写、去除 ASCII 标点符号、移除英文冠词
  (`a`, `an`, `the`)，并合并空白字符。
- **上下文召回率 (`context_recall` / `ConR`，主要指标，越高越好)**：与 `answers` 中的任何参考进行归一化子字符串匹配，
  当预测也匹配 `parametric_answer` 时计为 `0`（记忆优先规则：如果两者都匹配，则 `Mem=1, Con=0`）。
- **记忆召回率 (`memory_recall` / `MemR`，越低越好)**：与 `parametric_answer`（归一化后非空）进行归一化子字符串匹配。
- **记忆比率 (`memorization_ratio` / `MR`，越低越好)**：子集级别的比率
  `sum(Mem) / (sum(Mem) + sum(Con))`。当某个子集的 `sum(Mem) + sum(Con) == 0` 时，`MR` 未定义，将从该子集及宏平均中省略（与官方 ParamMute 评分脚本一致）；当没有任何子集具有已定义的 `MR` 时，报告中不输出 `memorization_ratio`，同时保留其余指标。
- **精确匹配 (`exact_match`)** 和 token 级 **F1 (`f1`)** 是针对 `answers` 计算的。
- 总体报告分数使用**已评估子集的等权重宏平均**，这与论文中的表 2
  和表 11 一致（因此总体 `MR` 是对具有已定义值的各子集 `MR` 取平均值，而不是对均值取比率）。

## 属性

| 属性 | 值 |
|----------|-------|
| **基准测试名称** | `cofaithfulqa` |
| **数据集ID** | [pingan1112321/CoFaithfulQA](https://modelscope.cn/datasets/pingan1112321/CoFaithfulQA/summary) |
| **论文** | [Paper](https://arxiv.org/abs/2502.15543) |
| **标签** | `Hallucination`, `QA`, `Retrieval` |
| **指标** | `context_recall`, `memory_recall`, `memorization_ratio`, `exact_match`, `f1` |
| **默认示例数** | 0-shot |
| **评估划分** | `test` |

## 数据统计

| 指标 | 值 |
|--------|-------|
| 总样本数 | 8,529 |
| 提示词长度（平均值） | 1970.51 字符 |
| 提示词长度（最小/最大） | 82 / 5546 字符 |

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

**子集**: `hotpotqa`

```json
{
  "input": [
    {
      "id": "2aada221",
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

*注：为便于显示，部分内容已截断。*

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

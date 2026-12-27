# CoFaithfulQA

## Overview

CoFaithfulQA (Consistency-filtered Contextual Faithfulness QA), introduced in the NeurIPS 2025 paper
*ParamMute: Suppressing Knowledge-Critical FFNs for Faithful Retrieval-Augmented Generation*
([NeurIPS Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/90d1e515d74686ad148b469a3cecbbaa-Abstract-Conference.html),
[arXiv:2502.15543](https://arxiv.org/abs/2502.15543), DOI `10.52202/085713-3356`), evaluates whether LLMs follow
accurate retrieved passages when the evidence conflicts with the model's closed-book parametric memory.

## Task Description

- **Task Type**: Retrieval-augmented extractive / short-form question answering under knowledge conflict
- **Input**: An accurate retrieved context passage paired with a question
- **Output**: A concise answer grounded in the provided context
- **Domain**: Six open-domain and reading-comprehension QA datasets (`hotpotqa`, `newsqa`, `natural_questions`,
  `searchqa`, `squad`, `triviaqa`)

## Key Features

- Retains the original accurate passages rather than injecting synthetic counterfactual edits, selecting instances
  where closed-book parametric answers consistently disagree with the context-supported answers.
- Contains 8,529 raw rows across six subsets (`hotpotqa`: 1,476; `newsqa`: 934; `natural_questions`: 1,479;
  `searchqa`: 1,497; `squad`: 2,351; `triviaqa`: 792; MIT license). Table 1 of the paper reports deduplicated
  construction counts.
- Loads the verified ModelScope release
  [`pingan1112321/CoFaithfulQA`](https://modelscope.cn/datasets/pingan1112321/CoFaithfulQA) (pinned revision
  `2d1eb36dfaf5790b9e2809fc16cc79735ef6ba57`) by default, and supports the byte-identical Hugging Face release
  [`chengpingan/CoFaithfulQA`](https://huggingface.co/datasets/chengpingan/CoFaithfulQA) (pinned revision
  `0eb28630fe6187a54b1394227457685acead4181`) via `dataset_hub='huggingface'`.
- Fully deterministic local scoring with no external LLM judge or sandbox required.

## Evaluation Notes

- ModelScope (`pingan1112321/CoFaithfulQA`) is used by default. Set `dataset_hub='huggingface'` to load from Hugging
  Face (`chengpingan/CoFaithfulQA`), or pass a local directory (or single subset JSONL file with a matching single-entry
  `subset_list`) via `local_path` / `dataset_hub='local'`.
- Prompts follow the official `base` template from
  [`eval_CoFaithfulQA.py`](https://github.com/OpenBMB/ParamMute/blob/main/src/3_evaluate/eval_CoFaithfulQA.py)
  (`{context}\nQ: {question}\nA: `). Override `prompt_template` or `system_prompt` via `dataset_args` to add an
  instruction prefix.
- Answers and predictions are normalized by lowercasing, stripping ASCII punctuation, removing English articles
  (`a`, `an`, `the`), and collapsing whitespace.
- **Context Recall (`context_recall` / `ConR`, primary, higher is better)**: normalized substring match against any
  reference in `answers`, counted as `0` whenever the prediction also matches `parametric_answer` (memory-priority
  rule: if both match, `Mem=1, Con=0`).
- **Memory Recall (`memory_recall` / `MemR`, lower is better)**: normalized substring match against
  `parametric_answer` (non-empty after normalization).
- **Memorization Ratio (`memorization_ratio` / `MR`, lower is better)**: subset-level ratio
  `sum(Mem) / (sum(Mem) + sum(Con))`. When `sum(Mem) + sum(Con) == 0` for a subset, `MR` is undefined and omitted from
  that subset and from the macro average (matching the official ParamMute scorer); when no subset has a defined `MR`,
  `memorization_ratio` is omitted from the report while the other metrics remain available.
- **Exact Match (`exact_match`)** and token-level **F1 (`f1`)** are computed against `answers`.
- Overall report scores use the equal-weighted **macro-average across the evaluated subsets**, matching Tables 2
  and 11 of the paper (so overall `MR` averages defined per-subset `MR` values rather than taking a ratio of means).

## Properties

| Property | Value |
|----------|-------|
| **Benchmark Name** | `cofaithfulqa` |
| **Dataset ID** | [pingan1112321/CoFaithfulQA](https://modelscope.cn/datasets/pingan1112321/CoFaithfulQA/summary) |
| **Paper** | [Paper](https://arxiv.org/abs/2502.15543) |
| **Tags** | `Hallucination`, `QA`, `Retrieval` |
| **Metrics** | `context_recall`, `memory_recall`, `memorization_ratio`, `exact_match`, `f1` |
| **Default Shots** | 0-shot |
| **Evaluation Split** | `test` |


## Data Statistics

| Metric | Value |
|--------|-------|
| Total Samples | 8,529 |
| Prompt Length (Mean) | 1970.51 chars |
| Prompt Length (Min/Max) | 82 / 5546 chars |

**Per-Subset Statistics:**

| Subset | Samples | Prompt Mean | Prompt Min | Prompt Max |
|--------|---------|-------------|------------|------------|
| `hotpotqa` | 1,476 | 1287.77 | 326 | 4074 |
| `newsqa` | 934 | 2998.8 | 692 | 4604 |
| `natural_questions` | 1,479 | 948.15 | 82 | 5546 |
| `searchqa` | 1,497 | 3709.2 | 277 | 4482 |
| `squad` | 2,351 | 857.62 | 207 | 4192 |
| `triviaqa` | 792 | 3956.63 | 317 | 5340 |

## Sample Example

**Subset**: `hotpotqa`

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

*Note: Some content was truncated for display.*

## Prompt Template

**Prompt Template:**
```text
{context}
Q: {question}
A:
```

## Usage

### Using CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets cofaithfulqa \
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
    datasets=['cofaithfulqa'],
    dataset_args={
        'cofaithfulqa': {
            # subset_list: ['hotpotqa', 'newsqa', 'natural_questions']  # optional, evaluate specific subsets
        }
    },
    limit=10,  # Remove this line for formal evaluation
)

run_task(task_cfg=task_cfg)
```

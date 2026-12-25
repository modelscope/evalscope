# XQuAD-IN


## Overview

XQuAD-IN evaluates reading comprehension in English and 12 Indic languages, on professional translations of XQuAD.

## Task Description

- **Task Type**: Multilingual Question Answering
- **Input**: A passage and a question in the subset's language
- **Output**: A short answer in the same language
- **Domain**: Wikipedia passages

## Key Features

- 15,470 test questions across 13 language subsets, 1,190 for each language.
- Uses the paper's prompt and one example from the same language's `train` split by default.

## Evaluation Notes

- Scores the first non-empty line using SQuAD-style Token-F1, taking the best match over the reference answers.
- Answers are normalized as in SQuAD v1.1: lowercase, no ASCII punctuation, no English articles. The paper leaves the
  normalization open, so this is EvalScope's reproducible default.
- SQuAD v1.1 keeps script-specific marks, so `दिल्ली` does not match a reference `दिल्ली।` that ends in a danda. Set
  `normalization` to `mlqa` in `extra_params` to remove all Unicode punctuation instead. Those scores are not
  comparable with the paper.
- The `indic` category's `macro_score` gives equal weight to its 12 languages. English is reported separately.
- Licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).


## Properties

| Property | Value |
|----------|-------|
| **Benchmark Name** | `xquad_in` |
| **Dataset ID** | [google/IndicGenBench_xquad_in](https://modelscope.cn/datasets/google/IndicGenBench_xquad_in/summary) |
| **Paper** | [Paper](https://aclanthology.org/2024.acl-long.595/) |
| **Tags** | `MultiLingual`, `ReadingComprehension` |
| **Metrics** | `f1` |
| **Default Shots** | 1-shot |
| **Evaluation Split** | `test` |
| **Train Split** | `train` |


## Data Statistics

| Metric | Value |
|--------|-------|
| Total Samples | 15,470 |
| Prompt Length (Mean) | 1841.04 chars |
| Prompt Length (Min/Max) | 1015 / 5323 chars |

**Per-Subset Statistics:**

| Subset | Samples | Prompt Mean | Prompt Min | Prompt Max |
|--------|---------|-------------|------------|------------|
| `en` | 1,190 | 1725.39 | 1062 | 4268 |
| `as` | 1,190 | 1708.43 | 1051 | 3893 |
| `bn` | 1,190 | 1827.56 | 1129 | 4241 |
| `gu` | 1,190 | 1833.73 | 1152 | 4539 |
| `hi` | 1,190 | 1889.13 | 1140 | 4496 |
| `kn` | 1,190 | 1956.62 | 1235 | 4501 |
| `ml` | 1,190 | 2030.34 | 1232 | 4781 |
| `mr` | 1,190 | 1776.19 | 1088 | 4044 |
| `or` | 1,190 | 1719.94 | 1044 | 4258 |
| `pa` | 1,190 | 1758.09 | 1058 | 4080 |
| `ta` | 1,190 | 2264.05 | 1438 | 5323 |
| `te` | 1,190 | 1778.89 | 1083 | 4077 |
| `ur` | 1,190 | 1665.12 | 1015 | 3920 |

## Sample Example

**Subset**: `en`

```json
{
  "input": [
    {
      "id": "de902e78",
      "content": "On 20 May 2009, May and Taylor performed \"We Are the Champions\" live on the season finale of American Idol with winner Kris Allen and runner-up Adam Lambert providing a vocal duet. In mid-2009, after the split of Queen + Paul Rodgers, the Que ... [TRUNCATED 1593 chars] ... acking up 88 tackles and Pro Bowl cornerback Josh Norman, who developed into a shutdown corner during the season and had four interceptions, two of which were returned for touchdowns.\n\nQ: How many points did the Panthers defense surrender?\nA:"
    }
  ],
  "target": [
    "308"
  ],
  "id": 0,
  "group_id": 0,
  "metadata": {
    "context": "The Panthers defense gave up just 308 points, ranking sixth in the league, while also leading the NFL in interceptions with 24 and boasting four Pro Bowl selections. Pro Bowl defensive tackle Kawann Short led the team in sacks with 11, while  ... [TRUNCATED 682 chars] ... e team with a career high seven interceptions, while also racking up 88 tackles and Pro Bowl cornerback Josh Norman, who developed into a shutdown corner during the season and had four interceptions, two of which were returned for touchdowns.",
    "question": "How many points did the Panthers defense surrender?",
    "answer_language": "en",
    "id": "56beb4343aeaaa14008c925b"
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

## Extra Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `normalization` | `str` | `squad` | Answer normalization of Token-F1. `squad` removes ASCII punctuation (SQuAD v1.1). `mlqa` removes all Unicode punctuation, such as a trailing danda; its scores are not comparable with the paper. Choices: ['squad', 'mlqa'] |

## Usage

### Using CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets xquad_in \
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
    datasets=['xquad_in'],
    dataset_args={
        'xquad_in': {
            # subset_list: ['en', 'as', 'bn']  # optional, evaluate specific subsets
            # extra_params: {}  # uses default extra parameters
        }
    },
    limit=10,  # Remove this line for formal evaluation
)

run_task(task_cfg=task_cfg)
```

# XorQA-IN


## Overview

XorQA-IN evaluates question answering over English passages, with questions in 28 languages from India and nearby
regions.

## Task Description

- **Task Type**: Cross-lingual Question Answering
- **Input**: A passage in English and a question in the subset's language
- **Output**: A short answer in the question's language (`hi`) or in English (`hi-en`)
- **Domain**: Wikipedia passages

## Key Features

- 57 subsets: 28 with answers in the question's language, 28 with English answers to the same questions, and `en` with
  English questions. Each has 520 to 539 test questions.
- Uses the paper's prompt and one example from the same language's `train` split by default.

## Evaluation Notes

- Scores the first non-empty line using SQuAD-style Token-F1, taking the best match over the reference answers.
- Answers are normalized as in SQuAD v1.1: lowercase, no ASCII punctuation, no English articles. The paper leaves the
  normalization open, so this is EvalScope's reproducible default.
- SQuAD v1.1 keeps script-specific marks, so `दिल्ली` does not match a reference `दिल्ली।` that ends in a danda. Over
  half of the Haryanvi, Garhwali and Malvi references do. Set `normalization` to `mlqa` in `extra_params` to remove all
  Unicode punctuation instead. Those scores are not comparable with the paper.
- `xorqa_in_xx` (answers in the question's language), `xorqa_in_en` (English answers) and `english` are separate
  categories, each scored against its own references. `macro_score` gives equal weight to each language.
- The released Malvi `test` file has one empty question, which is skipped.
- Licensed under [MIT](https://opensource.org/license/mit/).


## Properties

| Property | Value |
|----------|-------|
| **Benchmark Name** | `xorqa_in` |
| **Dataset ID** | [google/IndicGenBench_xorqa_in](https://modelscope.cn/datasets/google/IndicGenBench_xorqa_in/summary) |
| **Paper** | [Paper](https://aclanthology.org/2024.acl-long.595/) |
| **Tags** | `MultiLingual`, `ReadingComprehension` |
| **Metrics** | `f1` |
| **Default Shots** | 1-shot |
| **Evaluation Split** | `test` |
| **Train Split** | `train` |


## Data Statistics

| Metric | Value |
|--------|-------|
| Total Samples | 30,535 |
| Prompt Length (Mean) | 1447.96 chars |
| Prompt Length (Min/Max) | 816 / 4326 chars |

**Per-Subset Statistics:**

| Subset | Samples | Prompt Mean | Prompt Min | Prompt Max |
|--------|---------|-------------|------------|------------|
| `as` | 539 | 1448.75 | 877 | 4228 |
| `awa` | 533 | 1450.53 | 887 | 4232 |
| `bgc` | 520 | 1434.97 | 874 | 4227 |
| `bho` | 536 | 1444.82 | 881 | 4225 |
| `bn` | 539 | 1447.77 | 879 | 4235 |
| `bo` | 530 | 1526.18 | 951 | 4326 |
| `brx` | 539 | 1437.95 | 868 | 4223 |
| `gbm` | 539 | 1444.69 | 881 | 4241 |
| `gom` | 538 | 1449.53 | 887 | 4237 |
| `gu` | 535 | 1448.16 | 885 | 4252 |
| `hi` | 539 | 1446.81 | 882 | 4237 |
| `hne` | 536 | 1456.88 | 892 | 4246 |
| `hoj` | 523 | 1439.67 | 874 | 4232 |
| `kn` | 536 | 1446.89 | 880 | 4247 |
| `mai` | 539 | 1446.56 | 884 | 4234 |
| `ml` | 537 | 1461.33 | 890 | 4246 |
| `mni` | 532 | 1472.38 | 907 | 4258 |
| `mr` | 538 | 1454.0 | 892 | 4244 |
| `mup` | 537 | 1440.92 | 874 | 4224 |
| `mwr` | 536 | 1444.73 | 882 | 4235 |
| `or` | 537 | 1433.53 | 862 | 4235 |
| `pa` | 532 | 1435.19 | 874 | 4218 |
| `ps` | 537 | 1378.85 | 816 | 4168 |
| `sa` | 537 | 1451.12 | 879 | 4235 |
| `sat` | 538 | 1454.14 | 892 | 4224 |
| `ta` | 538 | 1452.44 | 882 | 4239 |
| `te` | 539 | 1445.32 | 878 | 4232 |
| `ur` | 539 | 1434.79 | 877 | 4215 |
| `as-en` | 539 | 1445.75 | 874 | 4225 |
| `awa-en` | 533 | 1453.53 | 890 | 4235 |
| `bgc-en` | 520 | 1434.97 | 874 | 4227 |
| `bho-en` | 536 | 1445.82 | 882 | 4226 |
| `bn-en` | 539 | 1446.77 | 878 | 4234 |
| `bo-en` | 530 | 1503.18 | 928 | 4303 |
| `brx-en` | 539 | 1442.95 | 873 | 4228 |
| `gbm-en` | 539 | 1445.69 | 882 | 4242 |
| `gom-en` | 538 | 1449.53 | 887 | 4237 |
| `gu-en` | 535 | 1446.16 | 883 | 4250 |
| `hi-en` | 539 | 1450.81 | 886 | 4241 |
| `hne-en` | 536 | 1445.88 | 881 | 4235 |
| `hoj-en` | 523 | 1433.67 | 868 | 4226 |
| `kn-en` | 536 | 1448.89 | 882 | 4249 |
| `mai-en` | 539 | 1444.56 | 882 | 4232 |
| `ml-en` | 537 | 1458.33 | 887 | 4243 |
| `mni-en` | 532 | 1469.38 | 904 | 4255 |
| `mr-en` | 538 | 1454.0 | 892 | 4244 |
| `mup-en` | 537 | 1446.92 | 880 | 4230 |
| `mwr-en` | 536 | 1447.73 | 885 | 4238 |
| `or-en` | 537 | 1441.53 | 870 | 4243 |
| `pa-en` | 532 | 1437.19 | 876 | 4220 |
| `ps-en` | 537 | 1382.85 | 820 | 4172 |
| `sa-en` | 537 | 1450.12 | 878 | 4234 |
| `sat-en` | 538 | 1456.14 | 894 | 4226 |
| `ta-en` | 538 | 1459.44 | 889 | 4246 |
| `te-en` | 539 | 1449.32 | 882 | 4236 |
| `ur-en` | 539 | 1441.79 | 884 | 4222 |
| `en` | 539 | 1472.62 | 915 | 4260 |

## Sample Example

**Subset**: `as`

```json
{
  "input": [
    {
      "id": "861b5224",
      "content": "Generate an answer in Assamese for the question based on the given passage:\n\nAl-Mansur was born at the home of the Abbasid family in Humeima (modern-day Jordan) after their emigration from the Hejaz in 95 AH (714 CE). His father, Muhammad, wa ... [TRUNCATED 1095 chars] ... United States. Its Combined Statistical Area (CSA) ranks 18th-largest with a population of around 3.2 million. Approximately 60% of Oregon's population resides within the Portland metropolitan area.\n\nQ: অৰেগন ৰাজ্যৰ আটাইতকৈ ডাঙৰ চহৰ কোনখন?\nA:"
    }
  ],
  "target": [
    "পৰ্টলেণ্ড"
  ],
  "id": 0,
  "group_id": 0,
  "metadata": {
    "context": "Portland is the largest city in the U.S. state of Oregon and the seat of Multnomah County. It is a major port in the Willamette Valley region of the Pacific Northwest, at the confluence of the Willamette and Columbia rivers. As of 2017, Portl ... [TRUNCATED 260 chars] ... making it the 25th most populous MSA in the United States. Its Combined Statistical Area (CSA) ranks 18th-largest with a population of around 3.2 million. Approximately 60% of Oregon's population resides within the Portland metropolitan area.",
    "question": "অৰেগন ৰাজ্যৰ আটাইতকৈ ডাঙৰ চহৰ কোনখন?",
    "question_language": "as",
    "answer_language": "as",
    "title": "title:Portland, Oregon_parentSection:Introduction_sectionName:Introduction_sectionIndex:0"
  }
}
```

*Note: Some content was truncated for display.*

## Prompt Template

**Prompt Template:**
```text
Generate an answer in {language} for the question based on the given passage:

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
    --datasets xorqa_in \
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
    datasets=['xorqa_in'],
    dataset_args={
        'xorqa_in': {
            # subset_list: ['as', 'awa', 'bgc']  # optional, evaluate specific subsets
            # extra_params: {}  # uses default extra parameters
        }
    },
    limit=10,  # Remove this line for formal evaluation
)

run_task(task_cfg=task_cfg)
```

# XQuAD-IN


## 概述

XQuAD-IN 基于 XQuAD 的专业翻译，评估英语和 12 种印度语言的阅读理解能力。

## 任务描述

- **任务类型**: 多语言问答
- **输入**: 使用子集对应语言的一段文章和一个问题
- **输出**: 使用同一语言的简短答案
- **领域**: 维基百科文章段落

## 主要特点

- 包含 15,470 道测试题，分布在 13 个语言子集中，每种语言 1,190 道。
- 默认使用论文中的提示词以及同一语言 `train` 划分中的一个示例。

## 评估说明

- 使用 SQuAD 风格的 Token-F1 对第一个非空行进行评分，取与各参考答案匹配的最高分。
- 答案按 SQuAD v1.1 的方式归一化：转为小写，去除 ASCII 标点和英语冠词。论文未明确说明归一化方式，因此这是 EvalScope 采用的可复现默认设置。
- SQuAD v1.1 会保留各文字特有的标点，因此 `दिल्ली` 与以 danda 结尾的参考答案 `दिल्ली।` 不匹配。将 `extra_params` 中的 `normalization` 设为 `mlqa` 可改为去除所有 Unicode 标点，但所得分数与论文不可比。
- `indic` 类别的 `macro_score` 对其 12 种语言赋予相等的权重。英语单独报告。
- 采用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 许可。


## 属性

| 属性 | 值 |
|----------|-------|
| **基准测试名称** | `xquad_in` |
| **数据集ID** | [google/IndicGenBench_xquad_in](https://modelscope.cn/datasets/google/IndicGenBench_xquad_in/summary) |
| **论文** | [Paper](https://aclanthology.org/2024.acl-long.595/) |
| **标签** | `MultiLingual`, `ReadingComprehension` |
| **指标** | `f1` |
| **默认示例数** | 1-shot |
| **评估划分** | `test` |
| **训练划分** | `train` |


## 数据统计

| 指标 | 值 |
|--------|-------|
| 总样本数 | 15,470 |
| 提示词长度 (平均值) | 1841.04 字符 |
| 提示词长度 (最小/最大值) | 1015 / 5323 字符 |

**各子集统计信息：**

| 子集 | 样本数 | 提示词平均值 | 提示词最小值 | 提示词最大值 |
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

## 样例示例

**子集**: `en`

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

*注：部分内容为显示目的已被截断。*

## 提示模板

**提示模板：**
```text
{context}

Q: {question}
A:
```

## 额外参数

| 参数 | 类型 | 默认值 | 描述 |
|-----------|------|---------|-------------|
| `normalization` | `str` | `squad` | Token-F1 的答案归一化方式。`squad` 去除 ASCII 标点（SQuAD v1.1）。`mlqa` 去除所有 Unicode 标点，例如末尾的 danda；其分数与论文不可比。可选值：['squad', 'mlqa'] |

## 使用方法

### 使用 CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets xquad_in \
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
    datasets=['xquad_in'],
    dataset_args={
        'xquad_in': {
            # subset_list: ['en', 'as', 'bn']  # 可选，用于评估特定子集
            # extra_params: {}  # 使用默认额外参数
        }
    },
    limit=10,  # 正式评估时请删除此行
)

run_task(task_cfg=task_cfg)
```

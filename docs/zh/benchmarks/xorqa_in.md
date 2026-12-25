# XorQA-IN

## 概述

XorQA-IN 评估基于英语文章段落的问答能力，问题使用来自印度及周边地区的 28 种语言。

## 任务描述

- **任务类型**: 跨语言问答
- **输入**: 一段英语文章和一个使用子集对应语言的问题
- **输出**: 使用问题语言（`hi`）或英语（`hi-en`）的简短答案
- **领域**: 维基百科文章段落

## 主要特点

- 包含 57 个子集：28 个使用问题语言作答，28 个使用英语回答相同的问题，另有使用英语问题的 `en`。每个子集包含 520 至 539 道测试题。
- 默认使用论文中的提示词以及同一语言 `train` 划分中的一个示例。

## 评估说明

- 使用 SQuAD 风格的 Token-F1 对第一个非空行进行评分，取与各参考答案匹配的最高分。
- 答案按 SQuAD v1.1 的方式归一化：转为小写，去除 ASCII 标点和英语冠词。论文未明确说明归一化方式，因此这是 EvalScope 采用的可复现默认设置。
- SQuAD v1.1 会保留各文字特有的标点，因此 `दिल्ली` 与以 danda 结尾的参考答案 `दिल्ली।` 不匹配。哈里亚纳语、加尔瓦尔语和马尔维语中超过一半的参考答案以 danda 结尾。将 `extra_params` 中的 `normalization` 设为 `mlqa` 可改为去除所有 Unicode 标点，但所得分数与论文不可比。
- `xorqa_in_xx`（使用问题语言作答）、`xorqa_in_en`（英语答案）和 `english` 是相互独立的类别，各自使用对应的参考答案评分。`macro_score` 对每种语言赋予相等的权重。
- 已发布的马尔维语 `test` 文件中有一道空白问题，评估时会跳过。
- 采用 [MIT](https://opensource.org/license/mit/) 许可。

## 属性

| 属性 | 值 |
|----------|-------|
| **基准测试名称** | `xorqa_in` |
| **数据集ID** | [google/IndicGenBench_xorqa_in](https://modelscope.cn/datasets/google/IndicGenBench_xorqa_in/summary) |
| **论文** | [Paper](https://aclanthology.org/2024.acl-long.595/) |
| **标签** | `MultiLingual`, `ReadingComprehension` |
| **指标** | `f1` |
| **默认示例数** | 1-shot |
| **评估划分** | `test` |
| **训练划分** | `train` |

## 数据统计

| 指标 | 值 |
|--------|-------|
| 总样本数 | 30,535 |
| 提示词长度 (平均值) | 1447.96 字符 |
| 提示词长度 (最小/最大值) | 816 / 4326 字符 |

**各子集统计信息：**

| 子集 | 样本数 | 提示词平均值 | 提示词最小值 | 提示词最大值 |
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

## 样例示例

**子集**: `as`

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

*注：部分内容为显示目的已被截断。*

## 提示模板

**提示模板：**
```text
Generate an answer in {language} for the question based on the given passage:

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
    --datasets xorqa_in \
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
    datasets=['xorqa_in'],
    dataset_args={
        'xorqa_in': {
            # subset_list: ['as', 'awa', 'bgc']  # 可选，用于评估特定子集
            # extra_params: {}  # 使用默认额外参数
        }
    },
    limit=10,  # 正式评估时请删除此行
)

run_task(task_cfg=task_cfg)
```

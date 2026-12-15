# CountQA


## 概述

CountQA 旨在探测物体计数能力，这是多模态模型在很大程度上尚未被充分评估的一项基本感知技能。其图像是在日常环境中手工拍摄的，并特意包含了高物体密度、杂乱和遮挡情况，因此无法通过仅检测少数几个分离良好的物体来解决计数问题。

## 任务描述

- **任务类型**：自由形式视觉问答（物体计数）
- **输入**：一张真实世界照片 + 一个计数问题（例如 "How many jackets are there?"）
- **输出**：单个整数
- **领域**：日常场景 — 食品杂货、厨房用具、工具、衣物、办公及户外物品

## 主要特点

- 在 1,001 张图像上共有 1,528 个问答对；单张图像可能包含多个问题
- 基准真值计数是在拍摄过程中*现场*标注的，而非事后标注，数值范围从 0 到 400
- 问题包括需要汇总多种物体类型的组合性问题
- 大约一半的图像是杂乱的，而非聚焦于单一主体（在每个样本的元数据中记录为 ``is_focused``），场景类别记录为 ``categories``

## 评估说明

- 默认评估使用 **test** 分割作为单一子集
- 主要指标：**Accuracy** (`accuracy`) — 与基准真值整数的精确匹配
- 次要指标：**relaxed_acc** — 论文中的宽松准确率，当预测值在基准真值的 5% 范围内时视为正确
- 直接使用论文中的系统提示词；它将回复限制为纯整数
- EvalScope 确定性地检查回复中的第一个数值。它接受非负整数计数，包括 `7.00` 和 `1,234` 等形式。缺失值、负值、非整数小数、分数、指数表示法以及格式错误的逗号分组在两个指标上均得分为 0。后续数字将被忽略。论文使用重写 LLM 从冗长回复中提取第一个数值。
- 评分是确定性算术运算，不需要 LLM 评判：保持 `judge.strategy` 为 `rule` 或 `auto`，因为 `llm` 会将两个指标替换为通用评判分数。若要从忽略输出格式的模型中读取不同的数字，请通过 `dataset_args` 添加每次运行的过滤器，如 `filters={'regex': {'regex_pattern': '(\d+)', 'group_select': -1}}`（最后一个数字），而不是编辑适配器
- [Paper](https://arxiv.org/abs/2508.06585)


## 属性

| 属性 | 值 |
|----------|-------|
| **基准测试名称** | `count_qa` |
| **数据集ID** | [evalscope/CountQA](https://modelscope.cn/datasets/evalscope/CountQA/summary) |
| **论文** | [Paper](https://arxiv.org/abs/2508.06585) |
| **标签** | `MultiModal`, `QA`, `Reasoning` |
| **指标** | `accuracy`, `relaxed_acc` |
| **默认示例数** | 0-shot |
| **评估分割** | `test` |


## 数据统计

| 指标 | 值 |
|--------|-------|
| 总样本数 | 1,528 |
| 提示词长度 (平均) | 467.52 字符 |
| 提示词长度 (最小/最大) | 459 / 508 字符 |

**图像统计：**

| 指标 | 值 |
|--------|-------|
| 总图像数 | 1,528 |
| 每个样本的图像数 | 最小: 1, 最大: 1, 平均: 1 |
| 分辨率范围 | 1714x178 - 2482x2500 |
| 格式 | jpeg, png |


## 样例示例

**子集**: `default`

```json
{
  "input": [
    {
      "id": "b2633096",
      "content": "You are a helpful assistant that counts the number of items in an image. The user will provide an image and ask a question about the number of a certain type of item in the image. If the user question is referring to multiple objects, it means that you need to provide a sum of the number of items. You will count the number of items and return the number as an integer. Your output should STRICTLY be a single integer and nothing else."
    },
    {
      "id": "aed0b9ab",
      "content": [
        {
          "image": "[BASE64_IMAGE: jpeg, ~202.2KB]"
        },
        {
          "text": "How many tiles are on the wall with the shower?"
        }
      ]
    }
  ],
  "target": "18",
  "id": 0,
  "group_id": 0,
  "metadata": {
    "is_focused": false,
    "categories": [
      "Outdoor, Vehicles & Structural"
    ]
  }
}
```

## 提示模板

**系统提示:**
```text
You are a helpful assistant that counts the number of items in an image. The user will provide an image and ask a question about the number of a certain type of item in the image. If the user question is referring to multiple objects, it means that you need to provide a sum of the number of items. You will count the number of items and return the number as an integer. Your output should STRICTLY be a single integer and nothing else.
```

*未定义提示模板。*

## 使用方法

### 使用 CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets count_qa \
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
    datasets=['count_qa'],
    limit=10,  # 正式评估时请删除此行
)

run_task(task_cfg=task_cfg)
```

# OneIG-Bench


## 概述

OneIG-Bench 用于衡量生成图像中的提示词对齐度和文本渲染效果。

## 任务描述

- **任务类型**：文本到图像生成
- **输入**：英文或中文提示词
- **输出**：生成的图像
- **领域**：动漫、肖像、物体和渲染文本

## 主要特点

- 每种语言包含 695 个对齐度提示词和 200 个文本提示词。其他 OneIG 维度及多语言文化提示词不在本次集成范围内。

## 评估说明

- 使用 `--judge` 配置视觉评判模型。官方评判模型为 Qwen2.5-VL-7B；结果依赖于所选的评判模型。
- 在计算依赖问题的得分前，先检查父问题的答案，然后对图像得分取平均值。
- 文本评估分别针对英文和中文结合编辑距离、精确匹配以及单词或字符准确率进行计算。


## 属性

| 属性 | 值 |
|----------|-------|
| **基准测试名称** | `oneig_bench` |
| **数据集ID** | [evalscope/OneIG-Bench](https://modelscope.cn/datasets/evalscope/OneIG-Bench/summary) |
| **论文** | [Paper](https://arxiv.org/abs/2506.07977) |
| **标签** | `TextToImage` |
| **指标** | `oneig_alignment_score`, `oneig_text_score` |
| **默认示例数** | 0-shot |
| **评估划分** | `test` |


## 数据统计

| 指标 | 值 |
|--------|-------|
| 总样本数 | 1,790 |
| 提示词长度（平均） | 220.51 字符 |
| 提示词长度（最小/最大） | 11 / 1475 字符 |

**各子集统计：**

| 子集 | 样本数 | 提示词平均长度 | 提示词最小长度 | 提示词最大长度 |
|--------|---------|-------------|------------|------------|
| `en_alignment` | 695 | 334.86 | 33 | 1221 |
| `en_text` | 200 | 336.18 | 69 | 1475 |
| `zh_alignment` | 695 | 103.73 | 11 | 427 |
| `zh_text` | 200 | 113.31 | 25 | 560 |

## 样例示例

*无可用样例示例。*

## 提示模板

*未定义提示模板。*

## 使用方法

### 使用 CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --model-task image_generation \
    --eval-type text2image \
    --api-url http://127.0.0.1:18131/v1 \
    --api-key EMPTY_TOKEN \
    --datasets oneig_bench \
    --judge '{"strategy":"llm","models":[{"model_id":"YOUR_JUDGE_MODEL"}]}' \
    --limit 10  # 正式评估时请删除此行
```

### 使用 Python

```python
from evalscope import run_task
from evalscope.config import TaskConfig

task_cfg = TaskConfig(
    model='YOUR_MODEL',
    eval_type='text2image',
    model_task='image_generation',
    api_url='http://127.0.0.1:18131/v1',
    api_key='EMPTY_TOKEN',
    datasets=['oneig_bench'],
    judge={'strategy': 'llm', 'models': [{'model_id': 'YOUR_JUDGE_MODEL'}]},
    dataset_args={
        'oneig_bench': {
            # subset_list: ['en_alignment', 'en_text', 'zh_alignment']  # 可选，用于评估特定子集
        }
    },
    limit=10,  # 正式评估时请删除此行
)

run_task(task_cfg=task_cfg)
```

# GenEval 2


## 概述

GenEval 2 通过原子化 VQA 问题和软概率评分来衡量文本到图像的提示词对齐程度，解决了原始 GenEval 基准测试的漂移问题。

## 任务描述

- **任务类型**：文本到图像生成
- **输入**：分解为原子视觉问题的提示词
- **输出**：通过 Soft-TIFA 对原子问题进行评分的图像
- **领域**：对象、属性、计数、位置和动词对齐技能

## 主要特点

- 包含 800 个官方提示词，每个提示词有 3-10 个原子问题，并带有逐题技能标签。
- Soft-TIFA GM：聚合每个提示词的几何平均值得到的接受答案的判定器概率质量；按技能划分的原子分数在语料库级别使用平均值进行汇总。
- 默认情况下，适配器从 [shi-labs/GenEval2](https://huggingface.co/datasets/shi-labs/GenEval2) 加载 `test` 分割，版本为 `f54cd910012a5476120ed82706fac964689eda9f`。[ModelScope 镜像](https://modelscope.cn/datasets/evalscope/GenEval2) 包含相同的 Parquet 文件。两份副本均保留了 [原始 JSONL](https://github.com/facebookresearch/GenEval2/blob/a6e82d2289e8d418f27f0adee77908b07060eea3/geneval2_data.jsonl) 中的所有 800 条记录。
- GenEval 2 根据 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 许可证可用于非商业用途。

## 评估说明

要从 ModelScope 加载数据集，请设置 `dataset_hub='modelscope'` 并将这些 `dataset_args` 传递给 `TaskConfig`。

```python
dataset_args = {
    'geneval2': {
        'dataset_id': 'evalscope/GenEval2',
        'dataset_revision': '0cda187f896b93abc0bee7fb5472fab54751c71e',
    }
}
```

- 评分运行 ``SoftTIFAScore`` 指标，使用本地 transformers 判定器；官方判定器是 Qwen/Qwen3-VL-8B-Instruct，需要 transformers >= 4.57 和 GPU 运行时。
- 对于论文中的算术平均值变体，请将 `metric_list` 设置为 ``[{'SoftTIFAScore': {'aggregation': 'am'}}]``。
- 对于离线运行或获取确切的官方副本，请将 `dataset_args.dataset_id` 指向官方 ``geneval2_data.jsonl`` (github.com/facebookresearch/GenEval2)，它将在内存中加载而无需任何 hub 下载。


## 属性

| 属性 | 值 |
|----------|-------|
| **基准测试名称** | `geneval2` |
| **数据集ID** | [shi-labs/GenEval2](https://huggingface.co/datasets/shi-labs/GenEval2) |
| **论文** | [Paper](https://arxiv.org/abs/2512.16853) |
| **标签** | `TextToImage` |
| **指标** | `SoftTIFAScore` |
| **默认示例数** | 0-shot |
| **评估分割** | `test` |


## 数据统计

| 指标 | 值 |
|--------|-------|
| 总样本数 | 800 |
| 提示词长度（平均值） | 50.82 字符 |
| 提示词长度（最小/最大） | 13 / 93 字符 |

## 样例示例

**子集**: `default`

```json
{
  "input": [
    {
      "id": "1f278e60",
      "content": "a green backpack and a pig"
    }
  ],
  "target": "",
  "id": 0,
  "group_id": 0,
  "metadata": {
    "prompt": "a green backpack and a pig",
    "atom_count": 3,
    "vqa_list": [
      [
        "How many backpacks are in the image?",
        "one"
      ],
      [
        "Is the backpack green?",
        "Yes"
      ],
      [
        "Are there any backpacks in the image?",
        "Yes"
      ],
      [
        "How many pigs are in the image?",
        "one"
      ],
      [
        "Are there any pigs in the image?",
        "Yes"
      ]
    ],
    "skills": [
      "count",
      "attribute",
      "object",
      "count",
      "object"
    ],
    "category": "",
    "tags": [],
    "id": "",
    "image_path": ""
  }
}
```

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
    --datasets geneval2 \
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
    datasets=['geneval2'],
    limit=10,  # 正式评估时请删除此行
)

run_task(task_cfg=task_cfg)
```

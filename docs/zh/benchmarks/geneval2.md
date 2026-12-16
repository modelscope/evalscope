# GenEval 2


## 概述

GenEval 2 通过原子级 VQA 问题与软概率评分衡量文生图 prompt 对齐度，解决原始 GenEval 的基准漂移问题。

## 任务描述

- **任务类型**：文生图生成
- **输入**：被分解为原子视觉问题的 prompt
- **输出**：通过 Soft-TIFA 对原子问题打分的图像
- **领域**：对象、属性、计数、位置与动词对齐技能

## 核心特性

- 800 条官方 prompt，每条含 3-10 个原子问题并带技能标签。
- Soft-TIFA GM：judge 对接受答案的概率质量，按 prompt 以几何平均聚合；各技能的原子分数在语料层取平均。
- 默认数据源：Hugging Face 数据集 `shi-labs/GenEval2`，固定 revision
  `f54cd910012a5476120ed82706fac964689eda9f`（官方 v1.0 数据的 parquet 镜像），
  经共享数据集加载器加载。官方数据没有 ModelScope 镜像。

## 评估说明

- 评分使用 ``SoftTIFAScore`` 指标与本地 transformers judge；官方 judge 为
  Qwen/Qwen3-VL-8B-Instruct，需要 transformers >= 4.57 与 GPU 运行环境。
- 若要使用论文中的算术平均（AM）变体，请将 `metric_list` 设置为
  ``[{'SoftTIFAScore': {'aggregation': 'am'}}]``。
- 离线运行或需要精确的官方副本时，可将 `dataset_args.dataset_id` 指向官方
  ``geneval2_data.jsonl``（github.com/facebookresearch/GenEval2），将以内存方式
  加载、不经任何 hub 下载。


## Properties

| Property | Value |
|----------|-------|
| **基准测试名称** | `geneval2` |
| **数据集ID** | [shi-labs/GenEval2](https://huggingface.co/datasets/shi-labs/GenEval2) |
| **论文** | [Paper](https://arxiv.org/abs/2512.16853) |
| **标签** | `TextToImage` |
| **指标** | `SoftTIFAScore` |
| **默认示例数** | 0-shot |
| **评估划分** | `test` |


## 数据统计

| 指标 | 值 |
|--------|-------|
| 总样本数 | 800 |
| 提示词长度（平均值） | 50.82 字符 |
| 提示词长度（最小/最大值） | 13 / 93 字符 |

## 样例示例

**子集**: `default`

```json
{
  "input": [
    {
      "id": "8cd0c9c0",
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
    --limit 10  # 正式评测时移除本行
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
    limit=10,  # 正式评测时移除本行
)

run_task(task_cfg=task_cfg)
```

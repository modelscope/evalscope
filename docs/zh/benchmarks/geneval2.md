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

## 评估说明

- 评分使用 ``SoftTIFAScore`` 指标与本地 transformers judge；官方 judge 为 Qwen/Qwen3-VL-8B-Instruct，需要 transformers >= 4.57 与 GPU 运行环境。
- 若要使用论文中的算术平均（AM）变体，请将 `metric_list` 设置为 ``[{'SoftTIFAScore': {'aggregation': 'am'}}]``。
- ModelScope 镜像包含全部 prompt。如使用本地文件，可将 `dataset_args.dataset_id` 指向官方 ``geneval2_data.jsonl``。

## Properties

| Property | Value |
|----------|-------|
| **Benchmark Name** | `geneval2` |
| **Dataset ID** | [evalscope/GenEval2](https://modelscope.cn/datasets/evalscope/GenEval2/summary) |
| **Paper** | [Paper](https://arxiv.org/abs/2512.16853) |
| **Tags** | `TextToImage` |
| **Metrics** | `SoftTIFAScore` |
| **Default Shots** | 0-shot |
| **Evaluation Split** | `test` |


## Data Statistics

*Statistics not available.*

## Sample Example

*Sample example not available.*

## Prompt Template

*No prompt template defined.*

## Usage

### Using CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --model-task image_generation \
    --eval-type text2image \
    --api-url http://127.0.0.1:18131/v1 \
    --api-key EMPTY_TOKEN \
    --datasets geneval2 \
    --limit 10  # Remove this line for formal evaluation
```

### Using Python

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
    limit=10,  # Remove this line for formal evaluation
)

run_task(task_cfg=task_cfg)
```



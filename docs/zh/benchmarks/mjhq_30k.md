# MJHQ-30K


## 概述

MJHQ-30K 通过类别均衡的 Midjourney 参考图像集与语料级 Fréchet Inception Distance（FID）衡量文生图模型的美学质量。

## 任务描述

- **任务类型**：文本到图像生成
- **输入**：来自十个类别之一的 Midjourney 提示词
- **输出**：生成图像；FID 将生成图像分布与配对的参考图像分布进行比较
- **领域**：分布级美学图像质量

## 主要特点

- 30,000 张参考图像及对应提示词，每个类别 3,000 条：animals、art、fashion、food、indoor、landscape、logo、people、plants 和 vehicles。
- 固定到指定提交加载官方 Hugging Face 数据集 `playgroundai/MJHQ-30K`。内置数据集仅托管在 Hugging Face，因此即使 `dataset_hub` 默认为 ModelScope 也会从 Hugging Face 加载；可通过 `dataset_revision`（或配合 `dataset_hub='huggingface'` 使用 `hf_dataset_revision`）覆盖固定版本，或传入 `dataset_id`/`local_path` 及对应的 `dataset_hub` 使用自定义镜像。该数据集包含 `meta_data.json`、按类别组织的参考图像以及 `mjhq30k_imgs.zip` 压缩包。本地镜像可提供 `meta_data.json` 以及已解压的 `<category>/<key>.jpg` 文件，或提供压缩包。
- 报告各类别 FID，并报告所有选中类别的总体 FID。

## 评估说明

- 使用 `evalscope[mjhq_30k]` 安装 `clean-fid`。该依赖是可选的，并在推理开始时、首次生成请求之前惰性加载；当 CUDA 不可用时自动选择 CPU。
- FID 是使用 `cleanfid.fid.compute_fid(reference_dir, generated_dir)` 在官方 `clean` 模式下计算的语料级距离（越低越好）。
- 每个选中的提示词对应其参考图像；`limit` 与 `subset_list` 会同时收窄生成图像与参考图像范围。重复生成会增加生成图像数量，而每张参考图像只计一次。
- 缺失或无法读取的生成图像会从 FID 集合中排除并记为排除样本，绝不会按 0 分计。FID 至少需要两张有效的生成图像和两张参考图像；否则该子集不予评分。


## 属性

| 属性 | 值 |
|----------|-------|
| **基准测试名称** | `mjhq_30k` |
| **数据集ID** | [MJHQ-30K](https://huggingface.co/datasets/playgroundai/MJHQ-30K) |
| **论文** | [Paper](https://arxiv.org/abs/2402.17245) |
| **标签** | `TextToImage` |
| **指标** | `fid` |
| **默认示例数** | 0-shot |
| **评估划分** | `test` |


## 数据统计

| 指标 | 值 |
|--------|-------|
| 总样本数 | 30,000 |
| 提示词长度（平均值） | 185.73 字符 |
| 提示词长度（最小/最大值） | 2 / 1797 字符 |

**各子集统计：**

| 子集 | 样本数 | 提示词平均值 | 提示词最小值 | 提示词最大值 |
|--------|---------|-------------|------------|------------|
| `animals` | 3,000 | 166.09 | 4 | 1778 |
| `art` | 3,000 | 171.33 | 2 | 1774 |
| `fashion` | 3,000 | 257.74 | 2 | 1796 |
| `food` | 3,000 | 175.09 | 4 | 1796 |
| `indoor` | 3,000 | 227.89 | 8 | 1791 |
| `landscape` | 3,000 | 180.77 | 5 | 1793 |
| `logo` | 3,000 | 128.16 | 4 | 1797 |
| `people` | 3,000 | 217.87 | 5 | 1792 |
| `plants` | 3,000 | 151.68 | 6 | 1787 |
| `vehicles` | 3,000 | 180.65 | 4 | 1779 |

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
    --datasets mjhq_30k \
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
    datasets=['mjhq_30k'],
    dataset_args={
        'mjhq_30k': {
            # subset_list: ['animals', 'art', 'fashion']  # 可选，用于评估特定子集
        }
    },
    limit=10,  # 正式评估时请删除此行
)

run_task(task_cfg=task_cfg)
```

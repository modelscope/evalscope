# LVBench


## 概述

LVBench 评估多模态模型在长视频中检索信息和进行推理的能力。

## 任务描述

- **任务类型**：视频多项选择题问答
- **输入**：完整视频以及包含四个选项的问题
- **输出**：一个答案字母（A–D）
- **领域**：六种视频类型和六项长视频理解能力

## 主要特点

- 包含来自[官方发布版本](https://huggingface.co/datasets/zai-org/LVBench)的全部 1,549 个问题，涵盖时长约两小时的 103 个视频。
- 每个问题可能涉及多种能力。在计算总体准确率时，每个问题仅计数一次。
- ModelScope 仓库以 CC BY-NC-SA 4.0 许可提供注释和源视频 ID，用于非商业研究。原始视频创作者保留其媒体权利。

## 评估说明

- 使用论文中的零样本提示、确定性的答案字母提取方法，以及已发布的评分器来计算总体准确率和各能力维度的准确率。论文中描述了一种基于大语言模型的提取回退方案，但未公开实现代码。
- 请按照[官方源文件说明](https://github.com/zai-org/LVBench#download)准备完整视频，并将其保存为 `<YouTube ID>.mp4` 位于 `extra_params.video_dir` 中（默认：`<dataset_dir>/lvbench/videos`）。例如，第一个视频文件为 `Cm73ma6Ibcs.mp4`。
- 直接使用 `MsDataset.load('evalscope/LVBench', split='test')` 加载注释。
- 适配器会发送完整视频并附带 1 FPS 的提示以供支持该功能的提供商使用，并将线索时间戳作为元数据保留。如果后端因视频大小而拒绝处理，请将完整时间线重新编码为较小的纯视频 MP4 文件。


## 属性

| 属性 | 值 |
|----------|-------|
| **基准测试名称** | `lvbench` |
| **数据集ID** | [evalscope/LVBench](https://modelscope.cn/datasets/evalscope/LVBench/summary) |
| **论文** | [Paper](https://arxiv.org/abs/2406.08035) |
| **标签** | `MCQ`, `MultiModal`, `Video` |
| **指标** | `accuracy` |
| **默认示例数** | 0-shot |
| **评估划分** | `test` |


## 数据统计

| 指标 | 值 |
|--------|-------|
| 总样本数 | 1,549 |
| 提示词长度（平均值） | 311.87 字符 |
| 提示词长度（最小/最大值） | 188 / 3575 字符 |

**视频统计：**

| 指标 | 值 |
|--------|-------|
| 视频总数 | 1,549 |
| 每个样本的视频数量 | 最小值: 1, 最大值: 1, 平均值: 1 |
| 格式 | mp4 |


## 样例示例

**子集**: `default`

```json
{
  "input": [
    {
      "id": "769f4f50",
      "content": [
        {
          "video": "~/.cache/modelscope/hub/datasets/lvbench/videos/Cm73ma6Ibcs.mp4",
          "format": "mp4",
          "fps": 1.0
        },
        {
          "text": "What year appears in the opening caption of the video?\n(A) 1636\n(B) 1366\n(C) 1363\n(D) 1633\n\nPlease select the best answer from the options above and directly provide the letter representing your choice without giving any explanation."
        }
      ]
    }
  ],
  "choices": [
    "1636",
    "1366",
    "1363",
    "1633"
  ],
  "target": "D",
  "id": 0,
  "group_id": 0,
  "metadata": {
    "uid": "55",
    "video_id": "Cm73ma6Ibcs",
    "video_type": "cartoon",
    "question_type": [
      "key information retrieval"
    ],
    "time_reference": "00:15-00:19"
  }
}
```

## 提示模板

**提示模板:**
```text
{question}
{choices}

Please select the best answer from the options above and directly provide the letter representing your choice without giving any explanation.
```

## 额外参数

| 参数 | 类型 | 默认值 | 描述 |
|-----------|------|---------|-------------|
| `video_dir` | `str` | `` | 包含命名为 <YouTube ID>.mp4 的完整视频的目录。 |

## 使用方法

### 使用 CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets lvbench \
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
    datasets=['lvbench'],
    dataset_args={
        'lvbench': {
            # extra_params: {}  # 使用默认额外参数
        }
    },
    limit=10,  # 正式评估时请删除此行
)

run_task(task_cfg=task_cfg)
```

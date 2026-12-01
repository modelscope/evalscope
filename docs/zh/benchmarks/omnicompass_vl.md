# OmniCompass-VL


## 概述

[OmniCompass-VL](https://arxiv.org/abs/2610.18829) 测试模型是否能够仅通过文本描述，或结合参考图像，在视频中理解并定位同一目标。

## 任务描述

- **任务类型**：时间定位 (Temporal Grounding, TG)、空间定位 (Spatial Grounding, SG) 以及视频多项选择题问答 (Video QA)
- **输入**：带时间戳的视频帧和问题；在 Text+Image（文本+图像）设置中，还包含一张参考图像
- **输出**：一个时间区间、两个边界框，或一个选项字母
- **领域**：涵盖体育、监控、纪录片及其他领域的视频理解

## 主要特点

- 每个问题使用相同的视频帧，在两种设置下测试对同一目标的理解。
- 覆盖 [官方发布版本](https://huggingface.co/datasets/VCLab-PolyU/OmniCompass) 中的视觉-语言赛道。其注释采用 CC BY-NC-SA 4.0 许可证。原始媒体文件保留其各自的许可证。

## 评估说明

- 主分数衡量正确性以及两种设置之间的一致性。对于 QA 任务，只有当两种设置下的答案都正确时才计分。对于定位任务，比较预测的时间或边界框彼此之间以及与标注之间的差异。报告还会显示每种设置的单独得分。
- 失败或被拒绝的响应将从该设置及其配对分数中排除。另一种设置仍可提供其自身的分数。
- 使用 `pip install av` 安装 PyAV。提取官方媒体文件，并将 `extra_params.media_dir` 设置为包含 `videos/` 和 `references/` 的目录。根据模型的图像限制调整 `extra_params.nframe`，其默认值为 32。
- 若要运行完整评估，请使用 [官方帧提取器](https://github.com/PolyU-VCLab/OmniCompass/blob/d410828c8c15a4596475b1b85ef76a76ec594988/code/extract_frames.py) 处理视频 `oc_581` 和 `oc_779`。将评估脚本中的 `extra_params.nframe` 用作提取器的 `--nframe`。将 `extra_params.frame_cache` 设置为提取器的缓存目录。

进行冒烟测试时，设置 `--limit 1` 并提供媒体目录和帧数。在 Python 中，请在 `dataset_args['omnicompass_vl']['extra_params']` 中传递相同的选项。

```bash
--dataset-args '{"omnicompass_vl":{"extra_params":{"media_dir":"/path/to/media","nframe":4}}}'
```


## 属性

| 属性 | 值 |
|----------|-------|
| **基准测试名称** | `omnicompass_vl` |
| **数据集ID** | [evalscope/OmniCompass-VL](https://modelscope.cn/datasets/evalscope/OmniCompass-VL/summary) |
| **论文** | [Paper](https://arxiv.org/abs/2610.18829) |
| **标签** | `MultiModal`, `Video` |
| **指标** | `cross_specification`, `iou`, `accuracy`, `overall_score` |
| **默认示例数** | 0-shot |
| **评估划分** | `test` |


## 数据统计

| 指标 | 值 |
|--------|-------|
| 总样本数 | 2,460 |
| 提示词长度 (平均值) | 745.43 字符 |
| 提示词长度 (最小/最大) | 490 / 1729 字符 |

**各子集统计：**

| 子集 | 样本数 | 提示词平均值 | 提示词最小值 | 提示词最大值 |
|--------|---------|-------------|------------|------------|
| `TG` | 820 | 585.71 | 513 | 733 |
| `SG` | 820 | 892.52 | 794 | 1027 |
| `QA` | 820 | 758.05 | 490 | 1729 |

## 样例示例

**子集**: `TG`

```json
{
  "input": [
    {
      "id": "433cd1d1",
      "content": "Each timestamp is followed by a frame sampled uniformly across this 224.8-second video.\n\nQuestion: When in the video does the action of preparing to serve first occur?\n\nReturn only a JSON object with start_time and end_time in seconds from the start of the video."
    },
    {
      "id": "deabdea3",
      "content": "Each timestamp is followed by a frame sampled uniformly across this 224.8-second video. The final image is the reference for the target.\n\nQuestion: When in the video does the action shown in the reference image first occur?\n\nReturn only a JSON object with start_time and end_time in seconds from the start of the video."
    }
  ],
  "target": "{\"start_time\": 105.0, \"end_time\": 107.0}",
  "id": 0,
  "group_id": 0,
  "subset_key": "TG",
  "metadata": {
    "task": "TG",
    "question_id": "oc_001_vl_tg_01",
    "video_id": "oc_001",
    "video_path": "videos/oc_001.mp4",
    "reference_image_path": "references/oc_001_vl_tg_01.png"
  }
}
```

## 提示模板

*未定义提示模板。*

## 额外参数

| 参数 | 类型 | 默认值 | 描述 |
|-----------|------|---------|-------------|
| `media_dir` | `str` | `` | 包含已提取的 videos/ 和 references/ 目录的路径。 |
| `nframe` | `int` | `32` | 每次请求均匀采样的视频帧数。 |
| `frame_cache` | `str` | `` | 用于需要解码器恢复的两个视频的官方帧提取器缓存。 |

## 使用方法

### 使用 CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets omnicompass_vl \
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
    datasets=['omnicompass_vl'],
    dataset_args={
        'omnicompass_vl': {
            # subset_list: ['TG', 'SG', 'QA']  # 可选，用于评估特定子集
            # extra_params: {}  # 使用默认额外参数
        }
    },
    limit=10,  # 正式评估时请删除此行
)

run_task(task_cfg=task_cfg)
```

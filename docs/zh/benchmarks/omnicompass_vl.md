# OmniCompass-VL

## 概述

[OmniCompass-VL](https://arxiv.org/abs/2610.18829) 用于评估视频中的目标引导理解与定位能力。

## 任务描述

- **任务类型**：时间定位（TG）、空间定位（SG）以及视频多项选择问答（QA）
- **输入**：带时间戳的视觉帧和问题，在文本+图像设置中还包括一张参考图像
- **输出**：一个时间区间、两个边界框或一个多项选择题的答案字母
- **领域**：涵盖七个视频领域，包括体育、监控和纪录片

## 主要特点

- 包含 820 个视频以及 2,460 组配对的 Text 和 Text+Image 标注。两种设置使用相同的目标，并在独立的请求中使用相同的采样视频帧。
- 标注数据来自 [官方发布版本](https://huggingface.co/datasets/VCLab-PolyU/OmniCompass)，遵循 CC BY-NC-SA 4.0 协议。
- 该适配器涵盖不含音频的视觉-语言轨道。OmniCompass-AV 轨道具有不同的输入协议。

## 评估说明

- 主要指标对三个任务的跨规范一致性进行平均。问答（QA）要求两种设置均回答正确。定位（Grounding）衡量每个答案与真实值之间以及两个答案之间的最小重叠度。空间定位对其两个关键帧的最小值取平均。
- 报告还提供了定位的单设置平均 IoU、IoU 阈值为 0.3/0.5/0.7 时的准确率、QA 准确率，以及在三种任务分数均可用时每种设置的三任务平均分。成功但无法解析的回答得分为零。如果请求在传输中失败或返回策略拒绝，报告将省略该设置及其配对的一致性分数。另一种设置仍会贡献其单设置指标。传输失败会将运行标记为未完成。
- 默认采样 32 个均匀分布的解码帧，并保留原始时间戳。请根据模型的图像预算调整 `extra_params.nframe`。Text+Image 模式会为参考项额外发送一张图像。请在评估前通过 `pip install av` 安装 PyAV。
- ModelScope 数据集包含注释信息。请从官方发布版本中提取原始媒体文件，并将 `extra_params.media_dir` 设置为包含 `videos/` 和 `references/` 的目录。媒体文件保留其原始许可证。
- 这两个示例都需要 `media_dir`。对于冒烟测试运行，请添加以下 CLI 选项并设置 `--limit 1`。
  在 Python 中，请将 `dataset_args['omnicompass_vl']['extra_params']` 设置为相同的选项。
```bash
--dataset-args '{"omnicompass_vl":{"extra_params":{"media_dir":"/path/to/media","nframe":4}}}'
```
- 上游发布版本标识出两个需要其解码器恢复的视频。对于完整运行，请使用官方仓库中的 `python code/extract_frames.py --data <media_dir> --video-id oc_581 --video-id oc_779 --nframe 32 --cache-dir <frame_cache>`，并保持与评估相同的帧数，然后将 `extra_params.frame_cache` 设置为该缓存目录。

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

| 指标 | 数值 |
|--------|-------|
| 总样本数 | 2,460 |
| 提示词长度（平均值） | 745.43 字符 |
| 提示词长度（最小/最大值） | 490 / 1729 字符 |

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
      "id": "4d2494a9",
      "content": "Each timestamp is followed by a frame sampled uniformly across this 224.8-second video.\n\nQuestion: When in the video does the action of preparing to serve first occur?\n\nReturn only a JSON object with start_time and end_time in seconds from the start of the video."
    },
    {
      "id": "10b6b8c9",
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
| `media_dir` | `str` | `` | 包含提取的 videos/ 和 references/ 目录。 |
| `nframe` | `int` | `32` | 每个请求均匀采样的视频帧数。 |
| `frame_cache` | `str` | `` | 针对需要解码器恢复的两个视频的官方帧提取缓存。 |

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

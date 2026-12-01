# OmniCompass-VL


## 概述

[OmniCompass-VL](https://arxiv.org/abs/2610.18829) 用于衡量视频中的目标引导理解与定位能力。

## 任务描述

- **任务类型**：时序定位 (TG)、空间定位 (SG) 以及多项选择视频问答 (QA)
- **输入**：带时间戳的视觉帧和问题，在 Text+Image 设置中额外包含一张参考图像
- **输出**：一个时间区间、两个边界框或一个多项选择题的答案字母
- **领域**：涵盖七个视频领域，包括体育、监控和纪录片

## 主要特点

- 包含 820 个视频以及 2,460 对 Text 和 Text+Image 标注。两种设置使用相同的目标对象，并在独立的请求中使用相同的采样视频帧。
- 标注数据来自 [官方发布版本](https://huggingface.co/datasets/VCLab-PolyU/OmniCompass)，遵循 CC BY-NC-SA 4.0 协议。
- 适配器覆盖不含音频的视觉-语言轨道。OmniCompass-AV 轨道具有不同的输入协议。

## 评估说明

- 主要指标计算三个任务之间的跨规范一致性平均值。QA 要求两种设置均回答正确。定位任务衡量每个答案与真实值之间以及两个答案之间的最小重叠度。SG 对其两个关键帧的最小值取平均。
- 报告还提供定位任务的单设置平均 IoU、IoU 阈值 0.3/0.5/0.7 下的准确率、QA 准确率，以及当三种任务均可用时每种设置的三项任务得分平均值。成功返回但无法解析的回答得分为零。传输失败和内容策略拒绝会被排除在受影响的设置及其配对设置之外。
- 默认均匀采样 32 个解码帧，并保留原始时间戳。请根据模型的图像预算调整 `extra_params.nframe`。Text+Image 会额外发送一张参考图像。在评估前请使用 `pip install av` 安装 PyAV。
- ModelScope 数据集包含标注信息。请从官方发布版本中提取原始媒体文件，并将 `extra_params.media_dir` 设置为包含 `videos/` 和 `references/` 的目录。媒体文件保留其原始许可证。
- 两个示例都需要 `media_dir`。若要进行冒烟测试，请添加以下 CLI 选项并设置 `--limit 1`。
  在 Python 中，将 `dataset_args['omnicompass_vl']['extra_params']` 设置为相同的选项。
```bash
--dataset-args '{"omnicompass_vl":{"extra_params":{"media_dir":"/path/to/media","nframe":4}}}'
```
- 上游发布版本标识出两个需要其解码器恢复功能的视频。对于完整运行，请使用官方仓库的 `python code/extract_frames.py --data <media_dir> --video-id oc_581 --video-id oc_779 --nframe 32 --cache-dir <frame_cache>`，并保持与评估相同的帧数，然后将 `extra_params.frame_cache` 设置为该缓存目录。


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
| 提示词长度（均值） | 745.43 字符 |
| 提示词长度（最小/最大） | 490 / 1729 字符 |

**各子集统计：**

| 子集 | 样本数 | 提示词均值 | 提示词最小值 | 提示词最大值 |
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
      "id": "0e684d6f",
      "content": "Each timestamp is followed by a frame sampled uniformly across this 224.8-second video.\n\nQuestion: When in the video does the action of preparing to serve first occur?\n\nReturn only a JSON object with start_time and end_time in seconds from the start of the video."
    },
    {
      "id": "3d88c936",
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
| `media_dir` | `str` | `` | 包含提取后的 videos/ 和 references/ 的目录。 |
| `nframe` | `int` | `32` | 每个请求均匀采样的视频帧数。 |
| `frame_cache` | `str` | `` | 针对两个需要解码器恢复的视频的官方帧提取器缓存。 |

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

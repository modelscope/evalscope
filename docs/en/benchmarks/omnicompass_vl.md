# OmniCompass-VL


## Overview

[OmniCompass-VL](https://arxiv.org/abs/2610.18829) measures target-guided understanding and grounding in videos.

## Task Description

- **Task Type**: Temporal grounding (TG), spatial grounding (SG), and multiple-choice video question answering (QA)
- **Input**: Timestamped visual frames and a question, with an additional reference image in the Text+Image setting
- **Output**: A time interval, two bounding boxes, or a multiple-choice answer letter
- **Domain**: Seven video domains, including sports, surveillance, and documentaries

## Key Features

- 820 videos and 2,460 paired Text and Text+Image annotations. Both settings use the same target and the same sampled video frames in separate requests.
- Annotations come from the [official release](https://huggingface.co/datasets/VCLab-PolyU/OmniCompass) under CC BY-NC-SA 4.0.
- The adapter covers the visual-language track without audio. The OmniCompass-AV track has a different input protocol.

## Evaluation Notes

- The main metric averages cross-specification consistency across the three tasks. QA requires both settings to answer correctly. Grounding measures the minimum overlap among each answer and ground truth and between the two answers. Spatial grounding averages the minima across its two keyframes.
- The report also provides single-setting mean IoU for grounding, accuracy at IoU thresholds 0.3/0.5/0.7, QA accuracy, and the mean of the three task scores per setting when all three are available. Successful but unparseable responses score zero. If a request fails in transport or returns a policy refusal, the report omits that setting and the paired consistency score. The other setting still contributes its single-setting metrics. A transport failure marks the run incomplete.
- The default samples 32 evenly spaced decoded frames, with original timestamps. Adjust `extra_params.nframe` to the model's image budget. Text+Image sends one more image for the reference. Install PyAV with `pip install av` before evaluation.
- The ModelScope dataset contains annotations. Extract the original media from the official release and set `extra_params.media_dir` to the directory containing `videos/` and `references/`. The media retain their original licenses.
- Both examples require `media_dir`. For a smoke run, add the following CLI option and set `--limit 1`.
  In Python, set `dataset_args['omnicompass_vl']['extra_params']` to the same options.
```bash
--dataset-args '{"omnicompass_vl":{"extra_params":{"media_dir":"/path/to/media","nframe":4}}}'
```
- The upstream release identifies two videos that require its decoder recovery. For a full run, use the official repository's `python code/extract_frames.py --data <media_dir> --video-id oc_581 --video-id oc_779 --nframe 32 --cache-dir <frame_cache>` with the same frame count as the evaluation, then set `extra_params.frame_cache` to that cache directory.


## Properties

| Property | Value |
|----------|-------|
| **Benchmark Name** | `omnicompass_vl` |
| **Dataset ID** | [evalscope/OmniCompass-VL](https://modelscope.cn/datasets/evalscope/OmniCompass-VL/summary) |
| **Paper** | [Paper](https://arxiv.org/abs/2610.18829) |
| **Tags** | `MultiModal`, `Video` |
| **Metrics** | `cross_specification`, `iou`, `accuracy`, `overall_score` |
| **Default Shots** | 0-shot |
| **Evaluation Split** | `test` |


## Data Statistics

| Metric | Value |
|--------|-------|
| Total Samples | 2,460 |
| Prompt Length (Mean) | 745.43 chars |
| Prompt Length (Min/Max) | 490 / 1729 chars |

**Per-Subset Statistics:**

| Subset | Samples | Prompt Mean | Prompt Min | Prompt Max |
|--------|---------|-------------|------------|------------|
| `TG` | 820 | 585.71 | 513 | 733 |
| `SG` | 820 | 892.52 | 794 | 1027 |
| `QA` | 820 | 758.05 | 490 | 1729 |

## Sample Example

**Subset**: `TG`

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

## Prompt Template

*No prompt template defined.*

## Extra Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `media_dir` | `str` | `` | Directory containing extracted videos/ and references/. |
| `nframe` | `int` | `32` | Uniformly sampled video frames per request. |
| `frame_cache` | `str` | `` | Official frame extractor cache for the two videos that need decoder recovery. |

## Usage

### Using CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets omnicompass_vl \
    --limit 10  # Remove this line for formal evaluation
```

### Using Python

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
            # subset_list: ['TG', 'SG', 'QA']  # optional, evaluate specific subsets
            # extra_params: {}  # uses default extra parameters
        }
    },
    limit=10,  # Remove this line for formal evaluation
)

run_task(task_cfg=task_cfg)
```

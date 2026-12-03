# OmniCompass-VL


## Overview

[OmniCompass-VL](https://arxiv.org/abs/2610.18829) tests whether a model can understand and locate the same target in a video from a text description alone or with a reference image.

## Task Description

- **Task Type**: Temporal grounding (TG), spatial grounding (SG), and multiple-choice video question answering (QA)
- **Input**: Timestamped video frames and a question, with a reference image in the Text+Image setting
- **Output**: A time interval, two bounding boxes, or a choice letter
- **Domain**: Video understanding across sports, surveillance, documentaries, and other domains

## Key Features

- Each question tests the same target in both settings using the same video frames.
- Covers the visual-language track of the [official release](https://huggingface.co/datasets/VCLab-PolyU/OmniCompass). Its annotations use CC BY-NC-SA 4.0. The original media retain their licenses.

## Evaluation Notes

- The main score measures correctness and agreement across both settings. QA gives credit when both answers are correct. Grounding compares the predicted times or boxes with each other and with the annotations. The report also shows each setting's scores.
- A failed or refused response is excluded from its setting and the paired score. The other setting can still contribute its own score.
- Install PyAV with `pip install av`. Extract the official media and set `extra_params.media_dir` to the directory containing `videos/` and `references/`. Adjust `extra_params.nframe` from its default of 32 to suit your model's image limit.
- For a full run, use the [official frame extractor](https://github.com/PolyU-VCLab/OmniCompass/blob/d410828c8c15a4596475b1b85ef76a76ec594988/code/extract_frames.py) for videos `oc_581` and `oc_779`. Use the evaluation's `extra_params.nframe` as the extractor's `--nframe`. Set `extra_params.frame_cache` to the extractor's cache directory.

For a smoke test, set `--limit 1` and supply the media directory and frame count. In Python, pass the same options in `dataset_args['omnicompass_vl']['extra_params']`.

```bash
--dataset-args '{"omnicompass_vl":{"extra_params":{"media_dir":"/path/to/media","nframe":4}}}'
```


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

# LVBench


## Overview

LVBench evaluates whether multimodal models can retrieve information and reason over long videos.

## Task Description

- **Task Type**: Video multiple-choice question answering
- **Input**: A full video and a question with four options
- **Output**: One answer letter (A–D)
- **Domain**: Six video genres and six long-video understanding capabilities

## Key Features

- The [official release](https://huggingface.co/datasets/zai-org/LVBench) covers a range of video lengths.
  The longest videos are approximately two hours long.
- Each question may contribute to multiple capabilities. Every question is counted once in overall accuracy.
- The ModelScope repository carries the annotations and source video IDs under CC BY-NC-SA 4.0 for noncommercial
  research. The original video creators retain their media rights.

## Evaluation Notes

- Uses the paper's zero-shot prompt, deterministic answer-letter extraction, and the released scorer's overall and
  per-capability accuracy. The paper describes an LLM extraction fallback without a public implementation.
- Prepare full videos using the [official source instructions](https://github.com/zai-org/LVBench#download) and save
  them as `<YouTube ID>.mp4` in `extra_params.video_dir` (default: `<dataset_dir>/lvbench/videos`). For example, the
  first video file is `Cm73ma6Ibcs.mp4`.
- Load annotations directly with `MsDataset.load('evalscope/LVBench', split='test')`.
- The adapter sends the full video with a 1 FPS hint for supporting providers and retains clue timestamps as
  metadata. If the backend rejects a video for its size, re-encode the full timeline as a smaller, video-only MP4.


## Properties

| Property | Value |
|----------|-------|
| **Benchmark Name** | `lvbench` |
| **Dataset ID** | [evalscope/LVBench](https://modelscope.cn/datasets/evalscope/LVBench/summary) |
| **Paper** | [Paper](https://arxiv.org/abs/2406.08035) |
| **Tags** | `MCQ`, `MultiModal`, `Video` |
| **Metrics** | `accuracy` |
| **Default Shots** | 0-shot |
| **Evaluation Split** | `test` |


## Data Statistics

| Metric | Value |
|--------|-------|
| Total Samples | 1,549 |
| Prompt Length (Mean) | 311.87 chars |
| Prompt Length (Min/Max) | 188 / 3575 chars |

**Video Statistics:**

| Metric | Value |
|--------|-------|
| Total Videos | 1,549 |
| Videos per Sample | min: 1, max: 1, mean: 1 |
| Formats | mp4 |


## Sample Example

**Subset**: `default`

```json
{
  "input": [
    {
      "id": "80bd964e",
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

## Prompt Template

**Prompt Template:**
```text
{question}
{choices}

Please select the best answer from the options above and directly provide the letter representing your choice without giving any explanation.
```

## Extra Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `video_dir` | `str` | `` | Directory containing the full videos named <YouTube ID>.mp4. |

## Usage

### Using CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets lvbench \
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
    datasets=['lvbench'],
    dataset_args={
        'lvbench': {
            # extra_params: {}  # uses default extra parameters
        }
    },
    limit=10,  # Remove this line for formal evaluation
)

run_task(task_cfg=task_cfg)
```

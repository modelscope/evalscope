# MJHQ-30K


## Overview

MJHQ-30K measures the aesthetic quality of a text-to-image model with a category-balanced
set of Midjourney reference images and a corpus-level Fréchet Inception Distance (FID).

## Task Description

- **Task Type**: Text-to-image generation
- **Input**: A Midjourney prompt from one of ten categories
- **Output**: A generated image; FID compares the generated image distribution with the paired reference images
- **Domain**: Distribution-level aesthetic image quality

## Key Features

- 30,000 reference images and prompts, 3,000 per category: animals, art, fashion, food,
  indoor, landscape, logo, people, plants, and vehicles.
- Loads the official Hugging Face dataset `playgroundai/MJHQ-30K` at a pinned revision. The
  built-in dataset is hosted only on Hugging Face, so it loads from Hugging Face even though
  `dataset_hub` defaults to ModelScope; override the pinned revision through `dataset_revision`
  (or `hf_dataset_revision` together with `dataset_hub='huggingface'`), or pass
  `dataset_id`/`local_path` and the matching `dataset_hub` for a custom mirror. The dataset
  contains `meta_data.json`, per-category reference images, and the `mjhq30k_imgs.zip` archive.
  A local mirror may provide `meta_data.json` plus extracted `<category>/<key>.jpg` files or
  the zip archive.
- Reports per-category FID and an overall FID across all selected categories.

## Evaluation Notes

- Install `clean-fid` with `evalscope[mjhq_30k]`. The dependency is optional and is loaded
  lazily when inference starts, before the first generation request; CPU is selected
  automatically when CUDA is unavailable.
- FID is a corpus-level distance computed with `cleanfid.fid.compute_fid(reference_dir,
  generated_dir)` in the official `clean` mode (lower is better).
- Each selected prompt contributes its own reference image; `limit` and `subset_list` narrow
  generated images and references together. Repeated generations add generated images while
  each reference image is counted once.
- Missing or unreadable generated images are excluded from the FID set and reported as
  excluded, never scored as zero. FID requires at least two valid generated and reference
  images; otherwise the subset is not scored.


## Properties

| Property | Value |
|----------|-------|
| **Benchmark Name** | `mjhq_30k` |
| **Dataset ID** | [MJHQ-30K](https://huggingface.co/datasets/playgroundai/MJHQ-30K) |
| **Paper** | [Paper](https://arxiv.org/abs/2402.17245) |
| **Tags** | `TextToImage` |
| **Metrics** | `fid` |
| **Default Shots** | 0-shot |
| **Evaluation Split** | `test` |


## Data Statistics

| Metric | Value |
|--------|-------|
| Total Samples | 30,000 |
| Prompt Length (Mean) | 185.73 chars |
| Prompt Length (Min/Max) | 2 / 1797 chars |

**Per-Subset Statistics:**

| Subset | Samples | Prompt Mean | Prompt Min | Prompt Max |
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
    --datasets mjhq_30k \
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
    datasets=['mjhq_30k'],
    dataset_args={
        'mjhq_30k': {
            # subset_list: ['animals', 'art', 'fashion']  # optional, evaluate specific subsets
        }
    },
    limit=10,  # Remove this line for formal evaluation
)

run_task(task_cfg=task_cfg)
```

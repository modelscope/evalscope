# OneIG-Bench


## Overview

OneIG-Bench (SJTU/StepFun, arXiv:2506.07977, NeurIPS 2025 D&B) evaluates text-to-image
models on 1,120 English and Chinese prompts across anime/stylization, portrait, general
object, text rendering and knowledge/reasoning scenes.

## Task Description

- **Task Type**: Text-to-image generation
- **Input**: Prompt (English or Chinese)
- **Output**: Image scored per dimension through the official evaluator protocols
- **Domain**: Multi-dimensional text-to-image alignment, text rendering and reasoning

## Key Features

- **Alignment** (anime / portrait / object classes): atomic yes/no questions with
  dependency structure answered by a vision judge; exact 'Yes' matching, dependency
  propagation, per-prompt mean as in the official evaluator.
- **Text** (text rendering class): the transcribed text is compared with the ground-truth
  fragments; the official composite 1 - min(MAX_ED, ED) * (1 - CR) * (1 - WAC) / MAX_ED is
  computed from corpus-aggregated ED / CR / WAC (MAX_ED is 100 for English and 50 for
  Chinese).

## Evaluation Notes

- The Reasoning, Style and Diversity dimensions require dedicated encoder weights
  (LLM2CLIP, CSD, StyleEncoder, DreamSim) and are not part of this adapter.
- A vision judge defaults to qwen3.8-flash on DashScope (set DASHSCOPE_API_KEY); the
  official evaluator uses Qwen2.5-VL-7B locally, so numbers across judges are not directly
  comparable. API failures are excluded rather than scored zero.


## Properties

| Property | Value |
|----------|-------|
| **Benchmark Name** | `oneig_bench` |
| **Dataset ID** | [evalscope/OneIG-Bench](https://modelscope.cn/datasets/evalscope/OneIG-Bench/summary) |
| **Paper** | [Paper](https://arxiv.org/abs/2506.07977) |
| **Tags** | `TextToImage` |
| **Metrics** | `OneIGAlignmentScore`, `OneIGTextScore` |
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
    --datasets oneig_bench \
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
    datasets=['oneig_bench'],
    limit=10,  # Remove this line for formal evaluation
)

run_task(task_cfg=task_cfg)
```

# Image Editing Evaluation

Image editing evaluation checks whether a model followed the edit instruction and whether the result looks natural and clear. This guide uses GEdit-Bench to generate and score one image. If you already have edited images, go to [Custom Evaluation](#existing-images).

## Supported Evaluation Datasets

Please refer to the [documentation](../../get_started/supported_dataset/aigc.md#aigc-benchmarks) and search using the `ImageEditing` tag.

## Installation of Dependencies

Install the evaluation dependencies and set your DashScope key in the current terminal for the vision judge.

```bash
pip install -U 'evalscope[aigc,service]'
export DASHSCOPE_API_KEY='<your-api-key>'
```

```{warning}
Both workflows send images to the judge and may incur charges. Expect two requests per sample. The semantic consistency check sends the source image, edited image and instruction. The perceptual quality check sends the edited image with a scoring prompt. Confirm that you may share these inputs with the service.
```

## End-to-End Evaluation

Run Qwen-Image-Edit on one Chinese instruction from `color_alter`. The first run downloads the weights and dataset. Allow roughly 60 GB of GPU memory for bfloat16 and change `cuda:0` to your GPU. The `limit` applies per subset. Selecting all 11 subsets with a limit of 5 can generate up to 55 images.

```python
import os

from evalscope import TaskConfig, run_task
from evalscope.constants import EvalType, ModelTask

task_config = TaskConfig(
    model='Qwen/Qwen-Image-Edit', # Model ID or local path
    model_args={
        'pipeline_cls': 'QwenImageEditPipeline',  # Pipeline class in diffusers
        'precision': 'bfloat16',  # Model precision
        'device_map': 'cuda:0',
    },
    model_task=ModelTask.IMAGE_GENERATION,  # Model task type
    eval_type=EvalType.IMAGE_EDITING,  # Evaluation task type
    generation_config={  # Inference parameters
        'true_cfg_scale': 4.0,
        'num_inference_steps': 50,
        'negative_prompt': ' ',
    },
    datasets=['gedit'],  # Benchmark used
    dataset_args={
        'gedit': {
            'subset_list': ['color_alter'],
            'extra_params': {
                'language': 'cn', # Use Chinese instructions
            }
        }
    },
    eval_batch_size=1,
    limit=1,
    judge={
        'strategy': 'auto',
        'models': {  # Configure a VLM model for automatic scoring
            'model_id': 'qwen3.8-flash',
            'api_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
            'api_key': os.environ['DASHSCOPE_API_KEY'],
            'generation_config': {'temperature': 0.0, 'max_tokens': 4096},
        },
    },
)

run_task(task_config)
```

Check the subset and number of scored samples under `outputs/<timestamp>/reports/`. The `semantic_consistency` score measures adherence to the instruction. The `perceptual_similarity` score measures perceptual quality. Both range from 0 to 10, with higher scores indicating better results. Each image’s `normalized_score` is their geometric mean. For example, scores of 4 and 9 give a combined score of 6.

(existing-images)=
## Custom Evaluation

If you generated images with ComfyUI or another service, skip the local editing model. EvalScope still loads the source images and instructions from GEdit-Bench and calls the vision judge above.

### Data Format

Save one record per line in `outputs/example_edit.jsonl`. Replace the example ID with the `key` for your Chinese instruction in `color_alter` and supply the actual image path.

```json
{"id": "replace_with_source_key", "image_path": "images/result.png"}
```

Where:
- `id` is the unique sample ID in the evaluation benchmark
- `image_path` is the storage path of the generated image

Relative `image_path` values are resolved against the JSONL file's directory, not the working directory. For example, `outputs/example_edit.jsonl` with `"image_path": "images/result.png"` reads `outputs/images/result.png`. Absolute paths are also supported. Use `extra_params.id_key` and `extra_params.image_key` if your manifest uses different field names.

When `local_file` is set, only benchmark samples with matching manifest IDs and the configured language are evaluated. An empty manifest selects no samples. Missing image files are rejected when the manifest is loaded.

### Task Configuration

Use the following script to load local data for evaluation:

```python
import os

from evalscope import TaskConfig, run_task
from evalscope.constants import EvalType, ModelTask

task_config = TaskConfig(
    model_id='offline-model', # No need to configure a model, just provide a custom ID
    model_task=ModelTask.IMAGE_GENERATION,  # Model task type
    eval_type=EvalType.IMAGE_EDITING,  # Evaluation task type
    datasets=['gedit'],  # Benchmark used
    dataset_args={
        'gedit': {
            'subset_list': ['color_alter'], # Select evaluation subsets
            'extra_params': {
                'language': 'cn', # Use Chinese instructions
                'local_file': 'outputs/example_edit.jsonl' # Use locally generated images
            }
        }
    },
    eval_batch_size=1,
    limit=1,
    judge={
        'strategy': 'auto',
        'models': {  # Configure a VLM model for automatic scoring
            'model_id': 'qwen3.8-flash',
            'api_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
            'api_key': os.environ['DASHSCOPE_API_KEY'],
            'generation_config': {'temperature': 0.0, 'max_tokens': 4096},
        },
    },
)

run_task(task_config)
```

Check that the image path in the per-sample review under `reviews/` points to your file. If no samples are selected, check the ID, subset and language.

## Visualization

[Start the dashboard](../../get_started/visualization.md), open the report in **Evaluations**, select the dataset, and go to **Samples**. For GEdit-Bench, choose the `color_alter` subset. Read the instruction and inspect the original image in the user message. Then check the image in the assistant response. Click either image to enlarge it.

In this simulated sample, the mainsail changed from red to yellow. Check that the hull, the other sail, and the background stayed the same.

![Source and edited images showing a change in the mainsail color](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/edit-en.webp)

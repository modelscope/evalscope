# CLIP Model

To test whether text can find the right image and vice versa, run image-text retrieval first. To evaluate a pipeline that captions images before searching by text, continue to the second section. Both use the same local examples.

Install the dependencies with `pip install 'evalscope[rag]'`. Run from the repository root with the [bundled images and queries](https://github.com/modelscope/evalscope/tree/main/custom_eval/multimodal), or supply five images matching the descriptions below. Save them at the paths shown or change `image_path`. Relative paths start at the working directory where you run the script.

These examples write to `outputs/clip_demo` and overwrite files with the same name. Use a different `work_dir` to preserve previous results.

## Custom Image-Text Retrieval Dataset

### 1. Prepare the Dataset

Prepare the `image_queries.jsonl` dataset for image-text retrieval in the following format (file name must be fixed):

```{code-block} json
:caption: custom_eval/multimodal/text-image-retrieval/image_queries.jsonl

{"image_path": "custom_eval/multimodal/images/dog.jpg", "query": ["dog"]}
{"image_path": "custom_eval/multimodal/images/AMNH.jpg", "query": ["building"]}
{"image_path": "custom_eval/multimodal/images/tokyo.jpg", "query": ["city", "tokyo"]}
{"image_path": "custom_eval/multimodal/images/tesla.jpg", "query": ["car", "tesla"]}
{"image_path": "custom_eval/multimodal/images/running.jpg", "query": ["man", "running"]}
```

Where:
- `image_path`: Path to the image, supporting local paths.
- `query`: Text descriptions for image-text retrieval, supporting multiple descriptions, such as `["dog", "cat"]`.

### 2. Configure Evaluation Parameters

```python
task_cfg = {
    "work_dir": "outputs/clip_demo",
    "no_timestamp": True,
    "eval_backend": "RAGEval",
    "eval_config": {
        "tool": "clip_benchmark",
        "eval": {
            "models": [
                {
                    "model_name": "AI-ModelScope/chinese-clip-vit-large-patch14-336px",
                }
            ],
            "dataset_name": ["custom"],
            "data_dir": "custom_eval/multimodal/text-image-retrieval",
            "split": "test",
            "batch_size": 128,
            "num_workers": 0,
            "verbose": True,
            "skip_existing": False,
            "limit": 5,
        },
    },
}
```
```{seealso}
[Full Parameter Reference](../../user_guides/backend/rageval_backend/clip_benchmark.md#full-parameter-reference)
```

Where:
- `dataset_name`: Dataset name, must be specified as `custom`.
- `data_dir`: Dataset directory, containing the `image_queries.jsonl` file.

### 3. Run Evaluation Task

```python
from evalscope.run import run_task

run_task(task_cfg=task_cfg)
```

`image_retrieval_recall@5` measures how often a caption finds its image in the top five. `text_retrieval_recall@5` measures how often an image finds at least one matching caption. The following values illustrate the fields. With only five images, text-to-image search covers every candidate. Add more images and raise or remove `limit` before comparing models.
```json
{"dataset": "custom", "model": "chinese-clip-vit-large-patch14-336px", "task": "zeroshot_retrieval", "metrics": {"image_retrieval_recall@5": 1.0, "text_retrieval_recall@5": 1.0}}
```

## Convert Image-Text Retrieval Data to Text Retrieval Data

To facilitate the evaluation of different multimodal retrieval methods, this framework supports converting image-text retrieval problems into text retrieval problems using a multimodal large model, followed by text retrieval evaluation.

### 1. Prepare the Dataset

Supported input datasets include [image-text retrieval datasets](../../user_guides/backend/rageval_backend/clip_benchmark.md#supported-datasets) and the custom image-text retrieval dataset mentioned above.

### 2. Configure Evaluation Parameters

```python
import os

task_cfg = {
    "work_dir": "outputs/clip_demo",
    "no_timestamp": True,
    "eval_backend": "RAGEval",
    "eval_config": {
        "tool": "clip_benchmark",
        "eval": {
            "models": [
                {
                    "model_name": "internvl2-8b",
                    "api_base": "http://localhost:8008/v1",
                    "api_key": os.getenv("VLM_API_KEY", "EMPTY"),
                    "prompt": "用中文描述这张图片",
                }
            ],
            "dataset_name": ["custom"],
            "data_dir": "custom_eval/multimodal/text-image-retrieval",
            "split": "test",
            "task": "image_caption",
            "batch_size": 2,
            "num_workers": 0,
            "verbose": True,
            "skip_existing": False,
            "limit": 5,
        },
    },
}
```

This step sends the images to an OpenAI-compatible vision endpoint. Start your local service and set the following values to match your deployment.
- The `models` list must include a multimodal large model configuration:
  - `model_name`: Name of the multimodal large model, e.g., `internvl2-8b`.
  - `api_base`: API address of the multimodal large model, e.g., `http://localhost:8008/v1`.
  - `api_key`: Set `VLM_API_KEY` if your service requires authentication.
  - `prompt`: Prompt for the multimodal large model input, e.g., `"用中文描述这张图片"`.
- `task`: Evaluation task, must be specified as `image_caption`.

### 3. Run the Conversion Task

Run the following code to start the conversion:
```python
from evalscope.run import run_task
run_task(task_cfg=task_cfg)
```

The reported `save_path` points to a `retrieval_data` directory. `corpus.jsonl` contains one generated caption per image and `queries.jsonl` contains the original queries. `qrels/test.tsv` links each query to its caption. For example, `city` and `tokyo` both point to the same caption.

### 4. Execute Text Retrieval Task

Text retrieval requires `qrels.jsonl`. Continue with this code to convert the tab-separated labels, preserving query and document IDs. If you changed the model, set `data_dir` to the reported `save_path`.

```python
import csv
import json
from pathlib import Path

data_dir = Path('outputs/clip_demo/internvl2-8b/custom/retrieval_data')
with (data_dir / 'qrels' / 'test.tsv').open(encoding='utf-8') as src, \
        (data_dir / 'qrels.jsonl').open('w', encoding='utf-8') as dst:
    for row in csv.DictReader(src, delimiter='\t'):
        row['score'] = int(row['score'])
        dst.write(json.dumps(row) + '\n')
```

Continue with step 2 of [Custom Text Retrieval Evaluation](embedding.md). Set `data_path` in `custom_tasks` to `outputs/clip_demo/internvl2-8b/custom/retrieval_data`. The five images yield five captions, eight queries and eight labels. When inspecting top-ranked results, also check whether the captions retained the clues in each query.

# Quick Start

Run five GSM8K math problems to check that your model responds, see how EvalScope scores its answers, and find the result for each problem.

## Start Your First Evaluation

After [installing EvalScope](installation.md), you can [use an existing OpenAI-compatible API](#evaluate-online-model-apis) or load a model locally with PyTorch and Transformers. For a local run, choose either the CLI or one Python example below. The first run downloads the weights and dataset.

### Method 1: Using Command Line

Run the command in the directory where you want to save the results.

```bash
evalscope eval \
 --model Qwen/Qwen2.5-0.5B-Instruct \
 --datasets gsm8k \
 --limit 5
```

**Basic Parameter Description:**
- `--model`: Specify the model's ModelScope ID (e.g., `Qwen/Qwen2.5-0.5B-Instruct`) or local path.
- `--datasets`: Specify one or more dataset names, separated by spaces. For supported datasets, please refer to [Dataset List](./supported_dataset/index.md).
- `--limit` caps the number of examples **per subset**. GSM8K has one subset, `main`, so this run takes five problems. Omitting the limit selects all problems.

### Method 2: Using Python Code

By calling the `run_task` function with a `TaskConfig` configuration, you can run evaluation in a Python environment. The configuration can be a `TaskConfig` object, Python dictionary, or `yaml`/`json` file path.

::::{tab-set}
:::{tab-item} Using `TaskConfig` Object
```python
from evalscope.run import run_task
from evalscope.config import TaskConfig

task_cfg = TaskConfig(
    model='Qwen/Qwen2.5-0.5B-Instruct',
    datasets=['gsm8k'],
    limit=5
)

run_task(task_cfg=task_cfg)
```
:::
:::{tab-item} Using Python Dictionary
```python
from evalscope.run import run_task

task_cfg = {
    'model': 'Qwen/Qwen2.5-0.5B-Instruct',
    'datasets': ['gsm8k'],
    'limit': 5
}

run_task(task_cfg=task_cfg)
```
:::
:::{tab-item} Using YAML File
```{code-block} yaml
:caption: config.yaml

model: Qwen/Qwen2.5-0.5B-Instruct
datasets:
  - gsm8k
limit: 5
```
```python
from evalscope.run import run_task

run_task(task_cfg="config.yaml")
```
:::
:::{tab-item} Using JSON File
```{code-block} json
:caption: config.json

{
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "datasets": ["gsm8k"],
    "limit": 5
}
```
```python
from evalscope.run import run_task

run_task(task_cfg="config.json")
```
:::
::::

### View Evaluation Results

Look for the `main` row under `gsm8k`. If all five problems were scored, `Num` is 5. Two correct answers, for example, give 40% accuracy. This small run checks the workflow and cannot establish accuracy on the full dataset.

Under `outputs/<timestamp>/`, open `reports/` for summaries and `reviews/` for individual scores and reference answers. You can also [inspect samples in the dashboard](visualization.md#installation-and-startup).

**To evaluate more than one dataset**, change `--datasets gsm8k` to `--datasets gsm8k arc` and keep `--limit 5`. ARC has two subsets, so the run selects 15 problems in total. The table shows one local run. Scores may vary with the model revision and generation settings.

| Model | Dataset | Metric | Subset | Num | Correct | Score |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | ARC | Accuracy ↑ | ARC-Easy | 5 | 3 | 60% |
| Qwen2.5-0.5B-Instruct | ARC | Accuracy ↑ | ARC-Challenge | 5 | 3 | 60% |
| Qwen2.5-0.5B-Instruct | ARC | Accuracy ↑ | OVERALL | 10 | 6 | 60% |
| Qwen2.5-0.5B-Instruct | GSM8K | Accuracy ↑ | main | 5 | 2 | 40% |

The `OVERALL` row summarizes the same ten ARC problems. Count them only once.

## Advanced Usage

### Customize Evaluation Parameters

 **Example 1. Adjusting Model Loading and Inference Generation Parameters**

You can fine-tune the control of model loading, inference generation, and dataset configuration by passing JSON-formatted strings.

```shell
evalscope eval \
 --model Qwen/Qwen3-0.6B \
 --model-args '{"revision": "master", "precision": "torch.float16", "device_map": "auto"}' \
 --generation-config '{"do_sample":true,"temperature":0.6,"max_tokens":512}' \
 --dataset-args '{"gsm8k": {"few_shot_num": 0, "few_shot_random": false}}' \
 --datasets gsm8k \
 --limit 10
```

**Common Parameter Descriptions:**
- `--model-args`: Model loading parameters, such as `revision` (version), `precision` (precision), `device_map` (device mapping).
- `--generation-config`: Inference generation parameters, such as `do_sample` (sampling), `temperature` (temperature), `max_tokens` (maximum length).
- `--dataset-args`: Dataset-specific parameters, keyed by dataset name. For example, `few_shot_num` (number of few-shot examples).

 **Example 2. Adjusting Result Aggregation Methods**

For tasks that require multiple generations (such as math problems), you can specify the number of repeated generations k using the `--repeats` parameter, and adjust the result aggregation method through `dataset-args`, such as `mean_and_vote_at_k`, `mean_and_pass_at_k`, `mean_and_pass_hat_k`.

These aggregators retain the ordinary mean and every k-specific result. The example uses mean accuracy as the report headline by default.

```shell
evalscope eval \
 --model Qwen/Qwen2.5-0.5B-Instruct \
 --datasets gsm8k \
 --limit 10 \
 --dataset-args '{"gsm8k": {"aggregation": "mean_and_vote_at_k"}}' \
 --repeats 5
```

To select vote@5 instead, use `"primary_metric": {"name": "accuracy", "aggregation": "vote_at_k", "dimensions": {"k": 5}}`. Use canonical metric names (for example, `accuracy`) in structured selectors. The same mapping is supported in JSON and YAML configuration files, including saved task configurations.

```{seealso}
To view all configurable options, please refer to: [Complete Parameter Description](parameters.md)
```

### Evaluate Online Model APIs

EvalScope supports evaluating model services compatible with OpenAI API format. Simply specify the service address, API Key, and set `eval-type` to `openai_api`.

For System One decision models, use `--eval-type systemone_api`. See [System One Evaluation](../user_guides/systemone.md).

**Using an existing endpoint**

Set `MODEL_NAME` to your deployed model name, `OPENAI_API_BASE_URL` to the API base URL (typically ending in `/v1`), and `OPENAI_API_KEY` to the service key.

```shell
evalscope eval \
 --model "$MODEL_NAME" \
 --api-url "$OPENAI_API_BASE_URL" \
 --api-key "$OPENAI_API_KEY" \
 --eval-type openai_api \
 --datasets gsm8k \
 --limit 5
```

**1. Start Model Service**

Using vLLM as an example, start a model service:
```shell
# Please install vLLM first: pip install vllm
export VLLM_USE_MODELSCOPE=True
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --served-model-name qwen2.5 \
  --trust-remote-code \
  --port 8801
```

**2. Run Evaluation**

Use the following command to evaluate the API service:
```shell
evalscope eval \
 --model qwen2.5 \
 --api-url http://127.0.0.1:8801/v1 \
 --api-key EMPTY \
 --eval-type openai_api \
 --datasets gsm8k \
 --limit 10
```

For OpenAI's official Responses API, use `--eval-type openai_responses_api` and point `--api-url` at the API root:
```shell
evalscope eval \
 --model gpt-4.1-mini \
 --api-url https://api.openai.com/v1 \
 --api-key "$OPENAI_API_KEY" \
 --eval-type openai_responses_api \
 --datasets gsm8k \
 --limit 10 \
 --generation-config '{"stream": true, "max_tokens": 512}'
```

### Using Judge Models for Assessment

For certain subjective or open-ended tasks (such as `chinese_simpleqa`), you can specify a powerful "judge model" to evaluate the target model's output.

```python
import os
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    model='qwen2.5-7b-instruct',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.getenv('DASHSCOPE_API_KEY'),
    eval_type='openai_api',
    datasets=['chinese_simpleqa'],
    limit=5,
    judge={
        'strategy': 'auto',
        'models': {
            'model_id': 'qwen2.5-72b-instruct',
            'api_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
            'api_key': os.getenv('DASHSCOPE_API_KEY'),
        },
    }
)

run_task(task_cfg=task_cfg)
```

```{seealso}
For detailed configuration of judge models, please refer to: [Judge Model Parameters](./parameters.md#judge-parameters)
```

### Loading Datasets from Hugging Face

EvalScope loads datasets from ModelScope by default. To use Hugging Face Hub instead, set `--dataset-hub` to `huggingface`. When a dataset uses different repository IDs on Hugging Face and ModelScope, override the dataset's `dataset_id` via `--dataset-args`.

For example, the default ID for `ocr_bench` is `evalscope/OCRBench` on ModelScope, while its Hugging Face counterpart is `echo840/OCRBench`:

```shell
evalscope eval \
 --model Qwen/Qwen2.5-VL-7B-Instruct \
 --datasets ocr_bench \
 --dataset-hub huggingface \
 --dataset-args '{"ocr_bench": {"dataset_id": "echo840/OCRBench"}}' \
 --limit 5
```

Equivalent Python usage:

```python
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    model='Qwen/Qwen2.5-VL-7B-Instruct',
    datasets=['ocr_bench'],
    dataset_hub='huggingface',
    dataset_args={
        'ocr_bench': {
            'dataset_id': 'echo840/OCRBench',
        },
    },
    limit=5,
)

run_task(task_cfg=task_cfg)
```

```{tip}
If a dataset uses the same repository ID on both Hugging Face and ModelScope, just set `--dataset-hub huggingface` — no need to override `dataset_id`.
```

### Offline Evaluation

In offline environments, you can use locally cached models and datasets for evaluation.

**1. Prepare Local Datasets**

Datasets are hosted on [ModelScope](https://modelscope.cn/datasets) by default and require internet connection to load. For offline environments, you can use local datasets and models with the following process:

1) First, check the ModelScope ID of the dataset you want to use: Find the **Dataset ID** of the dataset you need in the [Supported Datasets](./supported_dataset/index.md) list, for example, the ID for `mmlu_pro` is `modelscope/MMLU-Pro`.
2) Use the modelscope command to download the dataset: Click "Dataset Files" tab -> Click "Download Dataset" -> Copy the command line
```bash
# Download dataset
modelscope download --dataset modelscope/MMLU-Pro --local_dir ./data/mmlu_pro
```
3) Use the directory `./data/mmlu_pro` as the value for the `local_path` parameter.

**2. Prepare Local Models**

Model files are hosted on the ModelScope Hub and require internet connection to load. When you need to create evaluation tasks in an offline environment, you can download models locally in advance:

For example, use the modelscope command to download the [Qwen2.5-0.5B-Instruct](https://modelscope.cn/models/Qwen/Qwen2.5-0.5B-Instruct) model locally:
```bash
modelscope download --model Qwen/Qwen2.5-0.5B-Instruct --local_dir ./model/qwen2.5
```

```{seealso}
For more download options, please refer to [ModelScope Download Guide](https://modelscope.cn/docs/models/download).
```

**3. Run Offline Evaluation**

In the evaluation command, point `--model` to the local model path and specify the dataset's `local_path` through `--dataset-args`.

```shell
evalscope eval \
 --model ./model/qwen2.5 \
 --datasets mmlu_pro \
 --dataset-args '{"mmlu_pro": {"local_path": "./data/mmlu_pro"}}' \
 --limit 10
```

### Continue Evaluation from Existing/Interrupted Results

For Native evaluations, resume an interrupted run by repeating the original command with `--use-cache` set to its output directory. Use the directory containing `predictions/`, `reviews/`, `reports/`, and `configs/`, such as `outputs/20261009_120000`, rather than one of those subdirectories. You can find this path in the original run's logs.

For example, if the following evaluation was interrupted:

```shell
evalscope eval \
 --model Qwen/Qwen2.5-0.5B-Instruct \
 --datasets gsm8k \
 --limit 10
```

Resume it using the actual output directory from that run:

```shell
evalscope eval \
 --model Qwen/Qwen2.5-0.5B-Instruct \
 --datasets gsm8k \
 --limit 10 \
 --use-cache outputs/20261009_120000
```

EvalScope matches cached results by sample ID:

- Samples with both a cached prediction and review reuse their scores.
- Samples with a cached prediction but no review run only the scoring step.
- Samples without a valid cached prediction run inference and scoring.

The run writes remaining results and regenerates reports in the same output directory. Keep the original model, dataset selection, prompts, generation settings, and scoring configuration when continuing the same evaluation. Native evaluations validate the cached evaluation identity before reusing results; incompatible settings are rejected.

To deliberately re-score existing predictions, add `--rerun-review` to the resume command. This recomputes reviews instead of reusing cached scores and atomically replaces the review cache after success. Samples without cached predictions still require inference. `--rerun-review` also explicitly allows an evaluation identity mismatch, so use it only when those cached predictions are appropriate for the new scoring configuration.

### Skip Samples with Evaluation Errors

In some cases, the model may fail to infer due to overly long inputs, timeouts, model service crashes, or other reasons, or unknown errors may occur during the evaluation process. In such cases, the program will throw an exception and interrupt the evaluation flow. You can use the `--ignore-errors` parameter to skip these error samples and continue evaluating the remaining ones. In the evaluation report, these samples will be ignored, meaning the final number of evaluated samples will be reduced.

```shell
evalscope eval \
 --model Qwen/Qwen2.5-0.5B-Instruct \
 --datasets gsm8k \
 --limit 10 \
 --ignore-errors
```

## Migration from v0.1.x

If you previously used v0.1.x version, please note the following major changes after upgrading to v1.0+:

1.  **Local Datasets**: `zip` compressed package format is no longer supported. Please refer to the [Offline Evaluation](#offline-evaluation) guide and use the `local_path` parameter to load local datasets.
2.  **Visualization Compatibility**: The output report format in v1.0 has been updated, and old reports are incompatible with the new visualization tools.
3.  **Inference Parameters**: The model inference parameter `n` has been removed. Please use the `repeats` parameter to control the number of repeated generations.
4.  **Evaluation Process Control**: The `stage` parameter has been removed. Added `rerun_review` parameter to force re-execution of the scoring step when `use_cache=True`.
5.  **Dataset Names**: The `gpqa` dataset has been renamed to `gpqa_diamond` and no longer requires manual specification of `subset_list`.

## Frequently Asked Questions

Encountering issues during evaluation? We've compiled a list of frequently asked questions to help you solve problems.

```{seealso}
Reference: [Frequently Asked Questions](faq.md)
```

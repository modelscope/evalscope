# LongBench-Write

## Description

LongBench-Write measures how closely a model follows a requested length and how well it writes. Length scoring runs locally. Quality scoring requires a judge model. Start with one custom input to check the workflow before using the full dataset.

GitHub: [LongWriter](https://github.com/THUDM/LongWriter)

Technical Report: [Minimum Tuning to Unlock Long Output from LLMs with High Quality Data as the Key](https://arxiv.org/abs/2410.10210)


## Usage

### Installation

```bash
pip install -U evalscope matplotlib
pip install -U vllm
```

Skip vLLM installation and startup if you already have a compatible local model service. The evaluation environment also needs PyTorch.

### Run Model Inference

This example serves LongWriter on one 80 GB A100. Review the model repository before enabling `--trust-remote-code`. Start the service in a separate terminal.

```bash
CUDA_VISIBLE_DEVICES=0 VLLM_USE_MODELSCOPE=True vllm serve ZhipuAI/LongWriter-glm4-9b \
  --max-model-len 65536 --gpu-memory-utilization 0.95 --trust-remote-code
```

### Task configuration

Save the following line as `sample.jsonl`. The `length` field gives the target length. Request the same length in the prompt.

```json
{"prompt":"Write a 100-word introduction to solar energy.","length":100}
```

For the full [built-in dataset](https://github.com/modelscope/evalscope/blob/main/evalscope/third_party/longbench_write/resources/longbench_write.jsonl), set `input_data_path=None` and choose a new output directory to avoid overwriting the trial. You can also pass the path of a [JSON](https://github.com/modelscope/evalscope/blob/main/evalscope/third_party/longbench_write/default_task.json) or [YAML](https://github.com/modelscope/evalscope/blob/main/evalscope/third_party/longbench_write/default_task.yaml) configuration to `run_task`.

### Run Evaluation

Run this in the directory containing `sample.jsonl`. The `infer` stage saves responses to `pred.jsonl` and `eval_l` scores length. This example uses a local service that requires no API key.

```python
from evalscope.third_party.longbench_write import run_task

task_cfg = {
    'stage': ['infer', 'eval_l'],
    'model': 'ZhipuAI/LongWriter-glm4-9b',
    'input_data_path': 'sample.jsonl',
    'output_dir': './outputs',
    'infer_config': {
        'openai_api_base': 'http://127.0.0.1:8000/v1/chat/completions',
        'is_chat': True,
        'generation_kwargs': {'max_new_tokens': 32768, 'temperature': 0.5, 'repetition_penalty': 1.0},
        'proc_num': 1,
    },
    'eval_config': {},
}
run_task(task_cfg)
```

### Configure the quality judge

The official LongBench-Write quality evaluation script uses `gpt-4o-2024-05-13`. OpenAI removed this snapshot from its API on October 23, 2026. [Official scoring script](https://github.com/THUDM/LongWriter/blob/main/evaluation/eval_quality.py) · [OpenAI deprecation notice](https://developers.openai.com/api/docs/deprecations)

To score writing quality, continue in the same Python session. The next step reuses the saved responses. Set `JUDGE_MODEL_ID`, `JUDGE_API_KEY` and `JUDGE_API_URL`. Use the full Chat Completions endpoint, such as `https://api.openai.com/v1/chat/completions`. The judge receives the prompts and responses.

```python
import os

run_task({
    **task_cfg,
    'stage': ['eval_q'],
    'eval_config': {
        'openai_gpt_model': os.environ['JUDGE_MODEL_ID'],
        'openai_api_key': os.environ['JUDGE_API_KEY'],
        'openai_api_base': os.environ['JUDGE_API_URL'],
    },
})
```

The service and model must accept the `max_tokens`, `temperature`, and `stop` request fields and return JSON with all six rubric scores in `choices[0].message.content`. Try a few samples first to check that requests succeed and scores are parsed. When reporting quality scores from a custom judge, include the model ID and interpret the scores separately from the official results.

### Results and metrics

Open `outputs/ZhipuAI__LongWriter-glm4-9b/` and compare the responses in `pred.jsonl` with these files.

- `score_l` in `eval_length.jsonl` is the mean length score. Matching the target earns 100. Longer and shorter responses lose points.
- `total` in `eval_quality.jsonl` averages six dimensions on a 100-point scale. Record the judge model and dataset scope with the result.

**Check the logs before citing a quality score.** If you see `Failed to extract scores`, missing ratings default to 3, equivalent to 50 points. Even a run with no parseable ratings can produce `total=50`. Fix the judge configuration and rerun `eval_q`.

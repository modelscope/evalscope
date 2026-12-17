# Evaluate OSWorld 2.1 on E2B

Use a vision model with native function calling to control a remote Ubuntu desktop. EvalScope's default `desktop` selection covers five tasks in file management, spreadsheets, GIMP and image localization. Each task gets a fresh sandbox from the shared [OSWorld-Verified](osworld_verified.md) template. No local Docker, Node.js or image build is needed.

## First run

Install `evalscope` and `e2b>=2.63.0`. Request access to the [task code](https://modelscope.cn/datasets/evalscope/osworld_v2_tasks) and [assets](https://modelscope.cn/datasets/evalscope/osworld_v2_assets_gated) on ModelScope. Sign in with the approved account or set `MODELSCOPE_API_TOKEN`.

EvalScope verifies the selected files and sends them to a private E2B sandbox running the [official evaluator](https://github.com/xlang-ai/OSWorld-V2/tree/osworld-v2.1). Setup can take a few minutes. The evaluator is shared across tasks in one run and released at the end. With `eval_batch_size=1`, allow two concurrent sandboxes, one for evaluation and one for the desktop. Both incur charges.

## Run one task

Set `E2B_API_KEY` and `DASHSCOPE_API_KEY`. This example allows up to 20 model turns and incurs model and sandbox charges.

```python
import os
from evalscope import TaskConfig, run_task

run_task(TaskConfig(
    model='qwen3.8-flash',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    eval_type='openai_api',
    datasets=['osworld_v2_1'],
    dataset_args={'osworld_v2_1': {'extra_params': {'task_ids': ['012']}}},
    eval_batch_size=1,
    agent_config={'max_steps': 20},
    generation_config={'max_tokens': 900, 'extra_body': {'enable_thinking': False}},
))
```

Omit `dataset_args` to run tasks 012, 040, 051, 054 and 099. The default budget is 50 turns per phase. Each turn uses one `desktop` call or, where a user simulator is enabled, one `ask_user` call.

## Read the results

The official evaluator checks the desktop before the sandbox closes. Inspect each `result.json` under `artifacts/osworld_v2_1` for the original result. The report averages valid `reward` values, including partial credit. Check `execution_summary` for successful and failed sessions. Keep screenshots, task content and logs private.

Some evaluators change the desktop during scoring. For example, task 054 may export a missing image from GIMP. Use the saved first result when comparing runs.

To resume, point `use_cache` at the previous output directory and keep the selection, order, model, template and step budget unchanged. Live scoring cannot be repeated after teardown, so `rerun_review=True` is unsupported.

## Other subsets

Select one official list with `subset_list` set to `['offline']` (82 tasks) or `['all']` (108 tasks), then filter with `task_ids`. Provision any required apps, disk space, sites, proxies or additional model services first. Even the offline list can require extra setup. Use `sandbox={'default_config': {'template': '<template_id>:<build_id>'}}` for a compatible 1920 × 1080 desktop. Only the five default tasks have been tested on the public template. Report their scores separately from full benchmark results.

Tasks 026 and 041 require `GITLAB_URL` and `GITLAB_PRIVATE_TOKEN` for a dedicated test instance. Only these two tasks receive the token. For model-based grading, set `OSWORLD_EVAL_MODEL_PROVIDER`, `OSWORLD_EVAL_MODEL_NAME`, `OSWORLD_EVAL_MODEL_API_KEY` and optionally `OSWORLD_EVAL_MODEL_BASE_URL`. Use separate credentials for the private evaluator.

If you have the pinned files, set `OSWORLD_V2_TASKS` and `OSWORLD_FILE_BASE_URL` to the local folders containing `task_012.py` and `task_012/`, respectively.

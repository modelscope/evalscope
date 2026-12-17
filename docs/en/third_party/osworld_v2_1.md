# Evaluate OSWorld 2.1 on E2B

Use a vision model with native function calling to control a remote Ubuntu desktop. EvalScope's default `desktop` selection covers five tasks in file management, spreadsheets, GIMP and image localization. Each task gets a fresh sandbox from the shared [OSWorld-Verified](osworld_verified.md) template. No local Docker, Node.js or image build is needed.

## First run

On macOS or Linux, install EvalScope and Git. Request access to the [task code](https://modelscope.cn/datasets/evalscope/osworld_v2_tasks) and [assets](https://modelscope.cn/datasets/evalscope/osworld_v2_assets_gated) on ModelScope. Set `MODELSCOPE_API_TOKEN` for the approved account or use an existing ModelScope login.

The first run downloads pinned versions of [OSWorld 2.1](https://github.com/xlang-ai/OSWorld-V2/tree/osworld-v2.1) and the E2B provider. EvalScope sets up Python 3.12 in `~/.cache/osworld-v2-1` and installs uv there via pip if needed. Allow time and disk space for a large initial download. Later runs reuse the environment and download and verify selected tasks and assets on demand. Use a trusted host. The desktop runs on E2B, while the official evaluator runs locally with access to the E2B key.

Of the five default tasks, only task 051 needs ImageMagick on the host. If `identify` or `convert` is missing, EvalScope uses an existing Conda installation to install ImageMagick in the cache. Without Conda, install ImageMagick first or choose another task.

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

To resume, point `use_cache` at the previous output directory and keep the selection, order, model, template and step budget unchanged. Live scoring cannot be repeated after teardown, so `rerun_review=True` is unsupported.

## Other subsets

Select one official list with `subset_list` set to `['offline']` (82 tasks) or `['all']` (108 tasks), then filter with `task_ids`. Provision any required apps, disk space, sites, proxies or additional model services first. Even the offline list can require extra setup. EvalScope installs FFmpeg on demand for media tasks. Use `sandbox={'default_config': {'template': '<template_id>:<build_id>'}}` for a compatible 1920 × 1080 desktop. Only the five default tasks have been tested on the public template. Report their scores separately from full benchmark results.

Set `OSWORLD_V2_ROOT` to change the runtime directory or `OSWORLD_V2_PYTHON` to use an interpreter with dependencies already installed. If you have the pinned files, set `OSWORLD_V2_TASKS` and `OSWORLD_FILE_BASE_URL` to the local folders containing `task_012.py` and `task_012/`, respectively.

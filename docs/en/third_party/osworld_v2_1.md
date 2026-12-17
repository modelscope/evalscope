# Evaluate OSWorld 2.1 on E2B

Use a vision model with native function calling to control a remote Ubuntu desktop. EvalScope's default `desktop` selection covers five tasks in file management, spreadsheets, GIMP and image localization. Each task gets a fresh sandbox from the shared [OSWorld-Verified](osworld_verified.md) template. No local Docker, Node.js or image build is needed.

## One-time setup

Request access to the [task code](https://modelscope.cn/datasets/evalscope/osworld_v2_tasks) and [assets](https://modelscope.cn/datasets/evalscope/osworld_v2_assets_gated) on ModelScope. Install EvalScope, Git and uv on macOS or Linux. Task051 also needs the ImageMagick commands `identify` and `convert` on the host.

The [2.1 release](https://github.com/xlang-ai/OSWorld-V2/tree/osworld-v2.1) uses Python tasks. Set `MODELSCOPE_API_TOKEN` to the token for the approved account. The commands below register E2B in a separate runtime and cache the asset index. EvalScope downloads the selected scripts and assets at run time and verifies cached files before use. The initial dependency download can take a while. Use trusted code and environments because the worker runs evaluator code locally with your E2B key.

```bash
modelscope login --token "$MODELSCOPE_API_TOKEN"

export OSWORLD_V2_ROOT="$HOME/.cache/osworld-v2-1"
provider="$HOME/.cache/osworld-v2-e2b"
git clone --branch osworld-v2.1 --depth 1 https://github.com/xlang-ai/OSWorld-V2.git "$OSWORLD_V2_ROOT"
git clone https://github.com/mattteufel-e2b/osworld-v2-e2b.git "$provider"
git -C "$provider" checkout --detach d86f8fee669efab362554e6e1bd0e1262e76baaf
python -m evalscope.benchmarks.osworld_v2_1.prepare "$OSWORLD_V2_ROOT" "$provider"

(
  cd "$OSWORLD_V2_ROOT" || exit 1
  uv sync --python 3.12 --frozen --no-install-project
  uv pip install --python .venv/bin/python -r "$provider/runner/requirements-e2b.txt"
)
```

If the default Verified Python 3.12 environment already exists, use the following commands in the 2.1 checkout instead of the two `uv` installation commands above. This reuses the Verified packages without modifying them. Keep both environments in place.

```bash
verified="$HOME/.cache/osworld-e2b/runner/OSWorld/.venv/lib/python3.12/site-packages"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python websockets==17.4 openai==3.72.0
echo "$verified" > .venv/lib/python3.12/site-packages/verified.pth
```

If you already have the pinned downloads, set `OSWORLD_V2_TASKS` to the folder containing `task_012.py` and `OSWORLD_FILE_BASE_URL` to the folder containing `task_012/`. For an existing installation, rerun `prepare` to update the index. Set `OSWORLD_V2_PYTHON` to override the worker interpreter.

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

Select one official list with `subset_list` set to `['offline']` (82 tasks) or `['all']` (108 tasks), then filter with `task_ids`. Provision any required apps, disk space, sites, proxies or additional model services first. Even the offline list can require extra setup. Use `sandbox={'default_config': {'template': '<template_id>:<build_id>'}}` for a compatible 1920 × 1080 desktop. Only the five default tasks have been tested on the public template. Report their scores separately from full benchmark results.

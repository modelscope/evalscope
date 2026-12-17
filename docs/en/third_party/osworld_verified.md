# Run OSWorld-Verified on E2B

EvalScope runs model requests and the official evaluator on the host. Each task uses a fresh remote Ubuntu desktop. The shared E2B build includes GNOME, Chrome, VS Code, LibreOffice, VLC and GIMP. Users need no local Docker, Node.js or image build.

EvalScope downloads setup files and reference outputs from the [public ModelScope dataset](https://modelscope.cn/datasets/xlangai/ubuntu_osworld_file_cache) without signing in. The pinned OSWorld checkout provides the task definitions and evaluators. Some tasks also visit specific websites.

## Prepare the runner once

Install EvalScope, Git and uv on macOS or Linux. The following commands prepare an isolated Python 3.12 environment and the OSWorld E2B provider. Allow for a large initial dependency download. The host needs network access to the model API, E2B and task assets.

```bash
git clone https://github.com/e2b-dev/osworld-e2b.git "$HOME/.cache/osworld-e2b"
git -C "$HOME/.cache/osworld-e2b" checkout --detach d762ce2d248085d9cf64624c56d6dedf2e327171
bash "$HOME/.cache/osworld-e2b/runner/setup.sh" --profile current-v1
```

The default checkout is `~/.cache/osworld-e2b/runner/OSWorld`. For another location set `OSWORLD_ROOT` to the directory containing `desktop_env` and `evaluation_examples`. Set `OSWORLD_PYTHON` to override its `.venv/bin/python`. Use only a trusted runner since it receives the E2B credential and executes the upstream evaluator.

## Try one task

Set `E2B_API_KEY` and the model provider's `DASHSCOPE_API_KEY` in your environment. This example allows four model turns. Model and E2B charges apply. Each sandbox uses 4 vCPUs and 8 GiB of RAM. Start at concurrency one because the upstream provider replaces the sandbox on the initial reset.

```python
import os
from evalscope import TaskConfig, run_task

run_task(TaskConfig(
    model='qwen3.8-flash',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    eval_type='openai_api',
    datasets=['osworld_verified'],
    dataset_args={'osworld_verified': {'extra_params': {
        'task_ids': ['28cc3b7e-b194-4bc9-8353-d04c0f4d56d2'],
    }}},
    eval_batch_size=1,
    agent_config={'max_steps': 4},
    generation_config={'max_tokens': 800, 'extra_body': {'enable_thinking': False}},
))
```

- Remove `dataset_args` to run all 312 default tasks and remove `agent_config` for the 50-turn default. Use `limit` to cap the sample count.
- To use the [361-task inventory](https://github.com/e2b-dev/osworld-e2b/blob/d762ce2d248085d9cf64624c56d6dedf2e327171/validation/inventories/current-v1-nogdrive.json), replace the selection with `dataset_args={'osworld_verified': {'subset_list': ['nogdrive']}}`. Set `PROXY_CONFIG_FILE` to a local JSON file with a non-empty array of HTTP proxies. Each entry needs `host`, integer `port`, `username` and `password`. The 49 additional tasks use a proxy. Use dedicated short-lived credentials because setup writes the proxy configuration inside the guest. Both suites omit eight Google Drive tasks.
- The default template is `z5mh0bepqq5fzpby2kmo:aea78b1d-7c00-45f8-b9fd-e3e700e88a42`. To override it, pass `sandbox={'default_config': {'template': '<template_id>:<build_id>'}}` to `TaskConfig`. Use a compatible immutable build with a 1920 × 1080 desktop. A generic E2B code sandbox lacks OSWorld's desktop services.

## Read the results

The model makes one native `desktop` tool call per turn using pixel coordinates. The model sees up to three recent screenshots. Plain text and Python code are never parsed as actions. Explicit `DONE` or `FAIL` and budget exhaustion trigger official `evaluate()` on the current desktop. Explicit `FAIL` can receive full credit for an infeasible task.

The report JSON under `reports` shows mean `reward` across valid samples, including partial credit. Check `execution_summary` for requested, successful and errored counts. Invalid sessions are excluded. The report description records the suite, inventory digest and template build. Compare scores only with the subset, valid sample count and step budget stated.

To resume an interrupted run, keep the same configuration and set `use_cache` to the previous output directory. Tasks with saved rewards do not need another desktop. The official evaluator needs the live desktop, so OSWorld-Verified does not support `rerun_review=True`. To evaluate again, omit `use_cache` and use a new output directory.

Inspect `predictions` and `reviews` for tool traces. Per-task screenshots, cache, worker logs and sandbox lifecycle events are under `artifacts/osworld_verified`. Keep screenshots and logs private as they may contain sensitive information.

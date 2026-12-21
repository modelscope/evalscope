# Run OSWorld-Verified on E2B

Install `evalscope` and `e2b>=2.63.0`. EvalScope calls your model locally and starts the official evaluator in a private E2B sandbox. Each task gets a fresh Ubuntu desktop in a separate sandbox. No local OSWorld, Docker or image build is required.

The first uncached task prepares the evaluator. Allow a few minutes for setup. Tasks in the same run share the evaluator, which closes when the run finishes. Start with `eval_batch_size=1` and allow two concurrent sandboxes. Both incur E2B charges.

Task definitions come from a pinned GitHub release. Setup files and reference outputs come from the [public ModelScope dataset](https://modelscope.cn/datasets/xlangai/ubuntu_osworld_file_cache). Some tasks also visit external sites.

## Try one task

Set `E2B_API_KEY` and your model provider's `DASHSCOPE_API_KEY`. This example allows four model turns.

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

Some official checks run commands on the desktop. The separate evaluator protects its own files and credentials, but those checks still depend on the desktop’s response.

The model makes one native `desktop` tool call per turn using pixel coordinates. The model sees up to three recent screenshots. Plain text and Python code are never parsed as actions. Explicit `DONE` or `FAIL` and budget exhaustion trigger official `evaluate()` on the current desktop. Explicit `FAIL` can receive full credit for an infeasible task.

The report JSON under `reports` shows mean `reward` across valid samples, including partial credit. Check `execution_summary` for requested, successful and errored counts. Invalid sessions are excluded. The report description records the suite, inventory digest and template build. Compare scores only with the subset, valid sample count and step budget stated.

To resume an interrupted run, keep the same configuration and set `use_cache` to the previous output directory. Tasks with saved rewards do not need another desktop. The official evaluator needs the live desktop, so OSWorld-Verified does not support `rerun_review=True`. To evaluate again, omit `use_cache` and use a new output directory.

Inspect `predictions` and `reviews` for tool traces. Per-task screenshots and official results are under `artifacts/osworld_verified`. Keep screenshots and logs private as they may contain sensitive information.

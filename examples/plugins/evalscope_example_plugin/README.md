# EvalScope example plugin

A minimal plugin package showing how to extend EvalScope's native evaluation from a separately
installed distribution, without forking EvalScope. It registers, with the existing decorators:

| Kind | Name | Selected with |
| --- | --- | --- |
| Model API | `example_arith_api` | `evalscope eval --eval-type` |
| Benchmark | `example_arith` | `evalscope eval --datasets` |
| Metric | `example_numeric_match` | the benchmark's `metric_list` |

Plugin metrics are not yet declared in EvalScope's metric semantics catalog, so the report shows
`example_numeric_match` as a diagnostic value without a primary score (see the Limitations section
of the plugins guide).

The model API talks to a toy HTTP endpoint (`evalscope_example_plugin/server.py`) that speaks a
small non-OpenAI protocol: `POST /v1/arith` with `{"model", "prompt", "max_tokens"}` returns
`{"id", "text", "usage": {"input_tokens", "output_tokens"}}`. The model API sends each sample
once, without retries, and keeps the raw response and request id in the prediction metadata.

## How a plugin is declared

`pyproject.toml` points an entry point in the `evalscope.plugins` group at a module.
Importing the module runs the `@register_*` decorators:

```toml
[project.entry-points."evalscope.plugins"]
example = "evalscope_example_plugin"
```

Installing the package does not change EvalScope's behavior. The plugin is imported only when
it is enabled by its entry point name when the process starts.

## Run it

From the repository root:

```bash
pip install -e .
pip install -e examples/plugins/evalscope_example_plugin

# Terminal 1: the toy endpoint
python -m evalscope_example_plugin.server --port 8901
```

With the stock CLI:

```bash
evalscope eval --plugin example \
  --eval-type example_arith_api --model arith-demo --api-url http://127.0.0.1:8901/v1 \
  --datasets example_arith
```

From Python, load the plugin once before running tasks:

```python
from evalscope import TaskConfig, run_task
from evalscope.plugins import load_plugins

load_plugins(['example'])
run_task(
    TaskConfig(
        eval_type='example_arith_api',
        model='arith-demo',
        api_url='http://127.0.0.1:8901/v1',
        datasets=['example_arith'],
    )
)
```

Each run records the plugins loaded in the process: `configs/task_config.yaml` contains a
`plugin_packages` entry with the distribution, version and the names each plugin registered,
and the cache identity includes the plugin versions, so `use_cache` refuses predictions made
with another plugin version.

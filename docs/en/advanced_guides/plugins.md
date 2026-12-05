# Plugins

A plugin is a separately installed Python package that adds model APIs, benchmarks, metrics or
filters to native evaluation with the existing `register_*` decorators. It works with the stock
`evalscope eval` command and the Python API without forking EvalScope.

## Declare a plugin

Point an entry point in the `evalscope.plugins` group at a module. Importing the module must run
the registrations:

```toml
# pyproject.toml of your package
[project.entry-points."evalscope.plugins"]
company-audit = "company_audit.evalscope_plugin"
```

```python
# company_audit/evalscope_plugin.py
from . import benchmarks, metrics, model_api  # each module uses @register_* decorators
```

Installing the package does not change EvalScope's behavior: a plugin is imported only when it is
enabled by its entry point name.

## Enable it when the process starts

```bash
evalscope eval --plugin company-audit --eval-type company_api --datasets company_bench ...
```

`--plugin` can be repeated or followed by several names. In Python, load plugins once before
running tasks:

```python
from evalscope import TaskConfig, run_task
from evalscope.plugins import load_plugins

load_plugins(['company-audit'])
run_task(TaskConfig(eval_type='company_api', datasets=['company_bench'], ...))
```

What the plugin registers is still selected with `--eval-type`, `--datasets` and the benchmark's
metrics. Registrations cannot be undone, so every later run in the same process uses the loaded
plugins.

## Errors

- An enabled name that no installed package provides stops the run and lists the installed plugins.
- A plugin that fails to import stops the run. The error names the plugin, its package and version,
  and the original exception; anything it registered before failing is removed, while built-in
  entries that its imports registered are kept.
- A plugin that registers a name that is already registered (built-in or from another plugin)
  stops the run with a conflict error naming the registry and the name.

## Reproducibility

Each run records the plugins loaded in the process, with their package name, version and
registered names, under `plugin_packages` in `configs/task_config.yaml`. The log also contains a
`Using plugin ...` line. The cache identity includes the loaded plugin versions, so `use_cache`
refuses predictions made with another version unless `rerun_review=True` explicitly reuses them.

## Example

[`examples/plugins/evalscope_example_plugin`](https://github.com/modelscope/evalscope/tree/main/examples/plugins/evalscope_example_plugin)
registers a model API, a benchmark and a metric, and ships a toy endpoint so that every command in
its README runs locally.

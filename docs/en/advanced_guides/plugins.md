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
metrics. Registrations cannot be undone, so every later run in the same process can use the
loaded plugins.

## Limitations

Metrics registered by a plugin are computed and stored in the review results, but they are not
yet declared in EvalScope's metric semantics catalog. They are reported as diagnostic values: the
run logs `[metric-semantics] undeclared metric`, the report has no primary score
(`Report.score` is `None`), and selecting a plugin metric as `primary_metric` fails the run with
`Primary metric selector matched diagnostic identity`. Declaring semantics for plugin metrics is
left to a later version.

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
`Using plugin ...` line.

A plugin owns the names registered while it loads, and the names registered from the package of its
entry point module whenever that happened. A script that imports the plugin's modules before
`load_plugins`, or a plugin whose module another plugin imports, is therefore still recorded and
keyed. Two limits remain:

- The plugin has to be enabled. A module that is only imported, without `--plugin` or
  `load_plugins`, is not recorded and does not affect the cache.
- A name registered from outside that package, such as another top-level package of the same
  distribution, is attributed only if it is registered while the plugin loads.

The cache identity of each benchmark includes the versions of the plugins that provide a component
it selects:

- the model API given by `eval_type`, for the evaluated model and the judge models;
- the benchmark itself, and its metrics, filters and aggregation, including the benchmark's defaults;
- the strategy, tools, environment or external framework named in `agent_config`.

`use_cache` refuses predictions made with another version of those plugins unless
`rerun_review=True` explicitly reuses them. Other loaded plugins do not affect the cache, and a
plugin that changes behavior without being selected in one of these ways is not detected.

## Example

[`examples/plugins/evalscope_example_plugin`](https://github.com/modelscope/evalscope/tree/main/examples/plugins/evalscope_example_plugin)
registers a model API, a benchmark and a metric, and ships a toy endpoint so that every command in
its README runs locally.

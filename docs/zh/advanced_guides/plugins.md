# 插件

插件是单独安装的 Python 包，用现有的 `register_*` 装饰器为原生评测注册模型 API、评测集、指标或过滤器。
无需 fork EvalScope，即可通过标准的 `evalscope eval` 命令和 Python API 使用。

## 声明插件

在 `evalscope.plugins` 入口点组中指向一个模块，导入该模块时完成注册：

```toml
# 插件包的 pyproject.toml
[project.entry-points."evalscope.plugins"]
company-audit = "company_audit.evalscope_plugin"
```

```python
# company_audit/evalscope_plugin.py
from . import benchmarks, metrics, model_api  # 各模块使用 @register_* 装饰器
```

只安装插件包不会改变 EvalScope 的行为，只有按入口点名称启用后才会导入。

## 在进程启动时启用

```bash
evalscope eval --plugin company-audit --eval-type company_api --datasets company_bench ...
```

`--plugin` 可以重复使用，也可以一次跟多个名称。Python 中在运行任务前加载一次：

```python
from evalscope import TaskConfig, run_task
from evalscope.plugins import load_plugins

load_plugins(['company-audit'])
run_task(TaskConfig(eval_type='company_api', datasets=['company_bench'], ...))
```

插件注册的内容仍通过 `--eval-type`、`--datasets` 和评测集的指标选择。注册无法撤销，同一进程中之后的每次运行都可以使用已加载的插件。

## 限制

插件注册的指标会正常计算并写入评测结果，但目前还没有在 EvalScope 的指标语义目录中声明，只作为诊断值报告：
日志中会出现 `[metric-semantics] undeclared metric`，报告没有主分数（`Report.score` 为 `None`），
把插件指标设为 `primary_metric` 会以 `Primary metric selector matched diagnostic identity` 报错并中止运行。
插件指标的语义声明留待后续版本支持。

## 报错

- 启用的名称没有任何已安装包提供：运行中止，并列出已安装的插件。
- 插件导入失败：运行中止，报错包含插件名、包名和版本以及原始异常；失败前插件注册的内容会被撤销，插件导入内置模块时顺带注册的内置条目会保留。
- 插件注册了已存在的名称（内置的或其他插件的）：运行中止，报冲突错误并指出注册表和名称。

## 可复现

每次运行都会在 `configs/task_config.yaml` 的 `plugin_packages` 下记录进程中已加载的插件及其包名、版本和注册的名称，
日志中也有一行 `Using plugin ...`。

插件拥有它加载期间注册的名称，以及从入口模块所在的包里注册的名称（不论注册发生在何时）。因此，脚本在 `load_plugins`
之前先导入了插件的模块，或者插件的模块被另一个插件导入，都仍会被记录并计入缓存身份。仍有两点限制：

- 插件必须被启用。只导入模块、没有使用 `--plugin` 或 `load_plugins` 时，不会被记录，也不影响缓存。
- 从该包之外注册的名称（例如同一发行包里的另一个顶层包），只有在插件加载期间注册时才会归到它名下。

每个评测集的缓存身份包含为它提供所选组件的插件的版本：

- `eval_type` 指定的模型 API，包括被测模型和裁判模型；
- 评测集本身，以及它的指标、过滤器和聚合方式，包括评测集自带的默认值；
- `agent_config` 中指定的策略、工具、环境或外部框架。

这些插件的版本变化后，`use_cache` 会拒绝复用旧预测，除非用 `rerun_review=True` 显式复用。其他已加载的插件不影响缓存；
插件如果没有以上述方式被选用却改变了行为，则不会被识别。

## 示例

[`examples/plugins/evalscope_example_plugin`](https://github.com/modelscope/evalscope/tree/main/examples/plugins/evalscope_example_plugin)
注册了模型 API、评测集和指标，并附带一个本地示例服务，README 中的命令都可以在本机直接运行。

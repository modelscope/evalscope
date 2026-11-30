# 支持的数据集

本章节列出了EvalScope框架原生支持的和通过其他框架支持的评测数据集。

```{tip}
若您需要的数据集不在列表中，可以提交[issue](https://github.com/modelscope/evalscope/issues)，我们会尽快支持；也可以参考[基准评测添加指南](../../advanced_guides/add_benchmark.md)，自行添加数据集并提交[PR](https://github.com/modelscope/evalscope/pulls)，欢迎贡献。

多模态模型评测推荐使用 Native 后端，已原生支持 OCRBench、MMMU、MMBench、MathVista、ChartQA、DocVQA 等主流评测集，详见 [VLM 评测集](vlm.md)。如有特殊需求，也可使用本框架集成的其他工具进行评测，如 [OpenCompass](../../user_guides/backend/opencompass_backend.md) 进行语言模型评测；或使用 [VLMEvalKit](../../user_guides/backend/vlmevalkit_backend.md) 进行多模态模型评测。
```

## 导出评测集目录

使用 `benchmark-info --list` 查看当前安装版本的评测集目录。通过 `--tag`
按标签筛选（不区分大小写），通过 `--format` 导出：

```bash
evalscope benchmark-info --list --tag Coding --format json > coding-benchmarks.json
evalscope benchmark-info --list --format markdown > benchmarks.md
```

JSON 输出为按名称排序的数组，包含 `name`、`pretty_name`、`category`、
`tags`（数组），以及 `metrics` 和 `subsets` 数量。筛选结果为空时输出 `[]`，
不附加表格或总数，便于脚本直接解析标准输出。默认文本格式仍为可读表格。

## 导出指定评测集的详细信息

要一次导出 MMLU 和 GSM8K 的子集名称、指标等信息，可以运行下面的命令。

```bash
evalscope benchmark-info mmlu gsm8k --format jsonl > benchmarks.jsonl
```

生成的 `benchmarks.jsonl` 每行是一个 JSON 对象，第一行是 MMLU，第二行是 GSM8K。
每行的内容与对该评测集单独使用 `--format json` 时相同，展示的是评测集的默认设置。

如果不知道评测集名称，先运行 `evalscope benchmark-info --list` 查询，再把选中的
名称填入导出命令。目录查询和文档维护选项（如 `--list`、`--all`、`--tag`
和 `--update`）需要单独运行。

导出只读取评测集元数据。遇到名称写错或缺少 Python 依赖等问题时，命令会输出错误
并返回非零退出码。前面成功导出的记录可能已写入文件，脚本应在命令成功后再使用文件。

:::{toctree}
:maxdepth: 2

llm.md
vlm.md
agent.md
aigc.md
other/index.md
:::

# Supported Benchmarks

EvalScope supports a variety of datasets for evaluating different types of models, including language models, AIGC models, and other models. Below is a list of the supported datasets categorized by their respective model types.


```{tip}
If the dataset you need is not on the list, you may submit an [issue](https://github.com/modelscope/evalscope/issues), and we will support it as soon as possible. Alternatively, you can refer to the [Benchmark Addition Guide](../../advanced_guides/add_benchmark.md) to add datasets by yourself and submit a [PR](https://github.com/modelscope/evalscope/pulls). Contributions are welcome.

For multimodal evaluation, the Native backend is recommended. It already supports 40+ mainstream VLM benchmarks including OCRBench, MMMU, MMBench, MathVista, ChartQA, DocVQA — see [VLM Benchmarks](vlm.md) for the full list. If needed, you can also use other tools integrated with this framework, such as [OpenCompass](../../user_guides/backend/opencompass_backend.md) for language model evaluation or [VLMEvalKit](../../user_guides/backend/vlmevalkit_backend.md) for multimodal model evaluation.
```

## Export the benchmark catalog

Use `benchmark-info --list` to inspect the installed benchmark catalog. Add
`--tag` to select categories (case-insensitive), and `--format` to export it:

```bash
evalscope benchmark-info --list --tag Coding --format json > coding-benchmarks.json
evalscope benchmark-info --list --format markdown > benchmarks.md
```

JSON output is a name-sorted array containing `name`, `pretty_name`, `category`,
`tags` (an array), and the `metrics` and `subsets` counts. An empty selection
produces `[]`, without a table or a trailing total, so scripts can parse stdout
directly. The default text format remains a human-readable table.

### Export detailed metadata for selected benchmarks

Use JSON Lines to read detailed metadata for several explicit benchmark names:

```bash
evalscope benchmark-info mmlu gsm8k --format jsonl > benchmarks.jsonl
```

Each line is one JSON object, in the requested order, using the same payload as
single-benchmark `--format json` (persisted metadata when available, otherwise
adapter metadata). Unlike the catalog's counts, this includes subset names and
metric configurations. These are benchmark defaults, not resolved runtime settings.
Existing JSON output is unchanged. No datasets are loaded or evaluations run;
the selected adapters' optional dependencies are still required.

JSONL requires explicit names and cannot be combined with `--all`, `--list`,
`--tag`, `--update`, `--compute-stats`, `--translate`, `--force`, `--generate-docs`,
or `--update-index`. Errors go to stderr and return a nonzero exit status; if a
later name fails, stdout may already contain records for earlier names.

:::{toctree}
:maxdepth: 2

llm.md
vlm.md
agent.md
aigc.md
other/index.md
:::

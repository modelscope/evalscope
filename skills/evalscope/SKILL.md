---
name: evalscope
description: >-
  Use EvalScope to find benchmarks, evaluate models or agents, score saved
  traces, compare reports, diagnose failures, test inference performance, or
  measure RAG and retrieval quality. 适用于评测集查询、模型与 Agent 评测、
  离线重评分、报告对比、结果诊断、推理压测和 RAG 评测。
---

# EvalScope

Start with the user's input. A saved run often contains everything needed to answer the question.

| Input or goal | Where to start |
| --- | --- |
| A topic or dataset name | Search the installed benchmark catalog below |
| A checkpoint, model endpoint or agent | [Evaluation, judges, tools and sandboxes](eval-reference.md) |
| Predictions, reviews or an OpenTelemetry trace | [Resume, rescore or import a trace](eval-reference.md#saved-runs-and-agent-traces) |
| Scores, failed samples or past runs | [Reports and diagnosis](#reports-and-diagnosis) |
| Concurrency, request rate, TTFT, throughput or SLA | [Load testing](perf-reference.md) |
| RAG answers, embeddings, reranking or image retrieval | [RAG and retrieval quality](rag-reference.md) |
| A command to adapt or a failed run | [Examples](examples.md) or [troubleshooting](troubleshooting.md) |

## Choose a benchmark

```bash
evalscope --version
evalscope benchmark-info --list --tag Math Reasoning
evalscope benchmark-info gsm8k
evalscope benchmark-info gsm8k --format json
```

Use `evalscope benchmark-info --list` for exact IDs. Multiple tags match any of the supplied tags.
Check subsets, metrics, extra dependencies, judge requirements and code execution before choosing a suite.
Use the installed command’s `--help` if it differs from these examples.

## Plan a run

- Use the requested model, service and dataset. Without an API URL, a model name may trigger a checkpoint download.
- For an initial check, try one small subset. `--limit 5` applies to **each subset**. Repeats, agent steps and judge calls can multiply the work.
- `evalscope eval --dry-run` prints the parsed configuration without inference. It does not check live connectivity, dataset access or the sandbox.
- Keep credentials out of examples and shared logs. Use the user's configured credentials for authorized calls.
- When reporting results, include the actual sample or request counts, settings that affect comparison, failures and the output path. Identify dry runs and partial results.

## Reports and diagnosis

For a native run, open `reports/report.html` for the summary or `reports/<model_id>/<dataset>.json` for metrics.
Use `predictions/` for model outputs and `reviews/` for scoring evidence.

```bash
evalscope service --host 127.0.0.1
```

Open the printed URL. To scan existing runs, add `--outputs PATH` with their **parent directory**. The path must exist.
For a new task, use **Benchmarks → Cost estimate** when available. **Configure task** carries over datasets,
global sampling settings and repeats. Check for a full-dataset selection and verify the model settings before starting.

In **Evaluations**, compare reports that used the same samples and scoring settings. In **Prediction Comparison**,
choose a common subset and select **Split** to find disagreements. For a regression, select **Above** for the baseline
and **Below** for the candidate. Open **Performance** for load tests.

To find regressions on single-turn text questions, compare two **run directories** on one benchmark.
Check the common and excluded counts before interpreting the change in pass rate.

```bash
evalscope analyze --baseline-dir "$BASELINE_DIR" --run-dir "$RUN_DIR" --benchmark "$BENCHMARK"
```

Add `--format json` for feedback on saved runs. Check coverage per metric. Use `--detail samples` for references,
then `--detail evidence --select <record_ref>` for authorized excerpts. Keep test evidence out of skill updates.

For subset weights, paired seeds or development-set selection, see
[Compare evaluation runs](https://evalscope.readthedocs.io/en/latest/user_guides/compare.html).

For a single run, use the **run directory** instead of its parent:

```bash
evalscope analyze --run-dir "$RUN_DIR" --level facts
```

`facts` uses saved reviews without model calls. For model-assisted diagnosis, check which samples may be sent,
configure an explicit analysis model and bound `--max-samples` per benchmark. See the
[diagnosis guide](https://evalscope.readthedocs.io/en/latest/user_guides/diagnosis.html).

## Installation

Install `evalscope` in the environment that runs the commands. Add only the extras the task needs,
such as `'evalscope[perf]'`, `'evalscope[service]'`, `'evalscope[rag]'` or `'evalscope[sandbox]'`.
For a source checkout, build the WebUI with `make web-build`. When installing this skill separately,
copy the entire `skills/evalscope` directory so its references stay available.

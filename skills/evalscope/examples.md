# EvalScope examples

Replace the example model names and endpoints with those configured by the user.
The loopback examples assume a local service without authentication.

## Find a benchmark

```bash
evalscope benchmark-info --list --tag Chinese
evalscope benchmark-info ceval --format markdown
```

Check the benchmark’s subsets before setting a sample budget. A limit of five per subject can exceed five questions in total.

## Check a model evaluation

```bash
evalscope eval --model qwen3.8-flash --api-url http://127.0.0.1:8000/v1 \
  --datasets gsm8k --limit 5 --analysis-report --dry-run
```

Remove `--dry-run` to run the five questions and generate basic analysis.
For a local checkpoint, replace the model and API arguments with `--model "$CHECKPOINT" --eval-type llm_ckpt`.
Use the checkpoint environment only if the required weights and compute are available.

## Compare saved reports

From the repository root:

```bash
evalscope service --host 127.0.0.1 --outputs examples/viz
```

In **Evaluations**, select both reports. Compare IFEval on the `default` subset.
At a threshold of 0.99, sample 8 is the only disagreement. The signature `[Your Name]` violates the lowercase requirement.
This example needs the repository’s sample files and no inference endpoint.

## Resume or rescore

Set `RUN_DIR` to the original run directory. For the GSM8K example above:

```bash
evalscope eval --model qwen3.8-flash --api-url http://127.0.0.1:8000/v1 \
  --datasets gsm8k --limit 5 --analysis-report --use-cache "$RUN_DIR"
```

Missing samples can trigger new requests. To replace reviews after a scoring change, verify prediction coverage
and add `--rerun-review`. See [cache reuse](eval-reference.md#saved-runs-and-agent-traces).

## Inspect a recorded agent

From a repository checkout:

```bash
python examples/agent/otel_trace_import.py
```

Set `RUN_DIR` to the printed `outputs/recorded-...` path. Inspect the two reviews without calling a model:

```bash
evalscope analyze --run-dir "$RUN_DIR" --level facts
```

After editing the example’s scoring rule, reuse the saved responses and observations:

```bash
python examples/agent/otel_trace_import.py --rerun-review "$RUN_DIR"
```

## Test concurrency or arrival rate

Choose the run that matches the question. Both examples send real requests.

```bash
evalscope perf --model model-A --url http://127.0.0.1:8000/v1 --api openai \
  --prompt 'Summarize the water cycle.' --max-tokens 128 --stream \
  --parallel 1 4 --number 10 20
```

This schedules 10 measured requests at concurrency 1, then 20 at concurrency 4.
To send requests at fixed rates instead, use open loop:

```bash
evalscope perf --model model-A --url http://127.0.0.1:8000/v1 --api openai \
  --prompt 'Summarize the water cycle.' --max-tokens 128 --stream \
  --open-loop --rate 2 5 --number 20 50 --duration 10
```

The time budget applies separately to each rate. Check the actual counts, success rate and latency percentiles.
For a realistic workload, replace the repeated prompt with a representative [dataset](perf-reference.md#choose-a-load-pattern).

For embedding quality, use the [MTEB configuration](rag-reference.md#mteb). The embedding perf API measures serving performance.

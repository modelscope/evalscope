# Troubleshooting EvalScope

Check `evalscope --version` in the environment running the command. Use the matching subcommand’s `--help`.
For native evaluation, start with `logs/eval_log.log` in the run directory. Redact credentials, prompts and private data before sharing logs.

## Endpoint or authentication errors

- **Connection refused or timeout.** Check the host and port from the machine or container running EvalScope.
  In the WebUI, `localhost` refers to the EvalScope server. Verify one small request before increasing concurrency.
- **401 or 403.** Check the credential and permissions for the failing service. The model, judge and embedding service can each use a different key.
- **404.** Verify the requested model ID and endpoint path. For OpenAI-compatible chat, a typical base URL is
  `http://127.0.0.1:8000/v1`. Responses, Anthropic, embedding and reranking APIs use different routes.
- **400 or 422.** Check the protocol and payload. Remove unsupported generation options and check the context budget.
  For perf, `--no-test-connection` skips preflight only. It cannot repair a bad endpoint.

## Unexpected scores or missing samples

- **Unknown benchmark.** Check `evalscope benchmark-info --list` for the exact ID.
  For import failures, inspect the benchmark’s own dependencies before installing another backend.
- **Unexpected count.** Check the selected subsets, `--limit`, repeats and any failed or excluded samples.
  An invalid judge response can reduce the scored count. Inspect the review and judge errors.
- **Interrupted run.** Check the original config and [reuse its cache](eval-reference.md#saved-runs-and-agent-traces).
  A different model, changed prompts or different sample IDs can invalidate a comparison.
- **Out of memory.** For local evaluation try `--eval-batch-size 1` and check context and output lengths.
  For an API, check server capacity and request concurrency.
- **MTEB configuration errors.** Use `models` and `eval.task_names`. CLIP instead expects `eval.models`.
  See the [backend examples](rag-reference.md).

## Dashboard

- **404 from a source checkout.** Install the service extra, run `make web-build` at the repository root and restart the service.
- **No reports.** Scan the parent directory of the runs. For diagnosis, `--run-dir` takes a single run.
  The sample directory `examples/viz` exists in the repository checkout.
- **Missing controls.** Match the installed version and frontend build. If **Split** is unavailable, set
  **Above** for one report and **Below** for the other to find one direction of disagreement.

## Unexpected load-test results

- **Sweep rejected.** Pair `--number` with `--parallel` for closed loop or `--rate` for open loop.
  Multi-turn counts conversations and does not support open loop.
- **Low throughput or missing TTFT.** Check failed requests, streaming support, actual output lengths and provider usage fields.
  Compare like workloads and use a matching tokenizer for local token counts.
- **Truncated answers.** Check the finish reason and output limit. Some providers count reasoning tokens against the limit.
- **SLA rejected.** Use metric names as JSON keys and include time units.
  For example, `--sla-params '[{"p99_latency":"<=2s"}]'`. See [supported criteria](perf-reference.md#sla-tuning).

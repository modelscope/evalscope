# Load testing with EvalScope

Use `evalscope perf` to measure a service. For answer quality, use [evaluation](eval-reference.md).
Install `'evalscope[perf]'` and check `evalscope perf --help` for the installed options.

## Match the service

Pass the request model name via `--model`, the server URL via `--url` and the protocol via `--api`.
The client adds the protocol’s endpoint path when given a compatible base URL.
For a custom gateway, check the final URL against its routing rules.

| Service | `--api` | Workload |
| --- | --- | --- |
| Chat Completions | `openai` | `--prompt`, `openqa` or `random` |
| Responses | `openai_responses` or `responses` | Text generation |
| Anthropic Messages | `anthropic` | Text generation |
| Embeddings | `openai_embedding` or `embedding` | `embedding` or `random_embedding` |
| Reranking | `openai_rerank` or `rerank` | `rerank` or `random_rerank` |
| Local inference | `local` or `local_vllm` | Check device capacity and dependencies first |

Start with a bounded request if the endpoint is unfamiliar. For a local chat service without authentication:

```bash
evalscope perf --model model-A --url http://127.0.0.1:8000/v1 --api openai \
  --prompt 'What is the capital of France?' --parallel 1 --number 1 --max-tokens 32 --stream
```

This sends test traffic. A connection check runs by default and can incur an additional charge.
For authenticated endpoints supply `--api-key "$MODEL_API_KEY"`. The perf CLI has no eval-style `--dry-run`.

## Choose a load pattern

| Question | Settings | Interpretation |
| --- | --- | --- |
| What happens as concurrency grows? | `--parallel 1 4 8 --number 10 40 80` | Three closed-loop runs, 130 measured requests planned |
| Can the service sustain a target arrival rate? | `--open-loop --rate 2 5 --number 20 50` | Two runs with scheduled arrivals at 2 and 5 requests/s |
| How does a conversation behave? | `--multi-turn --dataset custom_multi_turn --dataset-path chats.jsonl --parallel 2 --number 10` | Ten conversations, two in flight at a time |

- Pair each `--number` with one `--parallel` in closed loop or one `--rate` in open loop.
  In closed loop, `--rate` can cap dispatch while concurrency stays bounded.
  Open loop has no concurrency cap. Outstanding requests can grow if the service falls behind.
- Multi-turn uses closed loop. Count conversations separately from requests. For synthetic turns use
  `random_multi_turn` with the model tokenizer and explicit turn and length limits.
  Pass plugin-specific options through `--dataset-args`. See [multi-turn datasets](https://evalscope.readthedocs.io/en/latest/user_guides/stress_test/multi_turn.html) for formats and replay.
- `--duration` applies per run. Dispatch stops at the first count or time limit. In-flight requests and claimed conversations finish.
  Budget extra time for warmup (`--warmup-num`) and connection checks.
- A repeated `--prompt` can benefit from prefix caching. For comparable input lengths, use `--dataset random`,
  a matching `--tokenizer-path` and explicit `--min-prompt-length` and `--max-prompt-length`.
  For vision workloads, `random_vl` also supports image size and count. Keep generation settings consistent.

## SLA tuning

Use a bounded search only when the service can accept the planned load. This example varies concurrency from 1 to 8:

```bash
evalscope perf --model model-A --url http://127.0.0.1:8000/v1 --api openai \
  --prompt 'Explain how a heat pump works.' --max-tokens 128 --stream \
  --sla-auto-tune --sla-variable parallel --sla-lower-bound 1 --sla-upper-bound 8 \
  --sla-params '[{"p95_latency":"<=2s","p95_ttft":"<=500ms"}]'
```

Metrics in one object must all pass. Separate objects define independent targets. Use explicit time units.
A failed request fails a group by default. Include a `success_rate` target such as `">=99%"` to set a different tolerance.
For embeddings and reranking, use latency, `rps` and success rate. For an extremum such as `[{"tps":"max"}]`, supply one metric alone.

`--sla-variable rate` tunes request rate. Use `--sla-fixed-parallel` to bound workers.
Account for repeated probes (`--sla-num-runs`) and per-probe volume (`--sla-number-multiplier`).
Report the highest **tested** value that passed, the search bounds and any failed probes.
See [SLA tuning](https://evalscope.readthedocs.io/en/latest/user_guides/stress_test/sla_auto_tune.html) for the search rules.

## Read the report

Use the printed output path under `--outputs-dir`. Look for `performance_summary.txt` and `perf_report.html`.
In the WebUI, open **Performance → Runs → Requests** to check status, finish reason and token usage.

- Report successful and failed requests alongside achieved requests/s. Scheduled rate and achieved rate can differ.
- Compare latency percentiles at the same workload. Use streaming for time to first token (TTFT) and time per output token after the first (TPOT).
- Check output tokens/s alongside response length and truncations. A successful HTTP request can end at the output limit.
- For multi-turn results, separate per-request latency from end-to-end conversation time. Inspect `trace_summary.json` when available.

# SLA Auto-Tuning

How many requests can a service handle concurrently while keeping P99 latency at or below two seconds? Set this service level agreement (SLA) with `evalscope perf --sla-auto-tune`. EvalScope tests several concurrency levels and reports the highest one that met your target.

## Features

- **Find a limit for a latency or success rate target.** Set `--sla-variable parallel` to tune concurrency or `--sla-variable rate` to tune requests sent per second. Compare several groups of targets in one test.
- **Optimize throughput.** Use `{"tps":"max"}` to find the tested concurrency level with the highest output token throughput.

Start with the [commands and sample results](#usage-examples). Set `--sla-upper-bound` to a level your service can handle. By default, the request count per run is twice the value under test, with three runs per value. At concurrency 64, that adds up to 384 requests for that level alone.

## Parameter Description

| Parameter | Type | Description | Default |
|------|------|------|--------|
| `--sla-auto-tune` | `bool` | Whether to enable SLA auto-tuning mode | `False` |
| `--sla-variable` | `str` | Variable for auto-tuning<br>Options: `parallel` (concurrency), `rate` (request rate) | `parallel` |
| `--sla-params` | `str` | One or more [groups of targets](#sla-params-logic) in JSON | `None` |
| `--sla-upper-bound` | `int` | Upper bound of the tuned SLA variable search range | `65536` |
| `--sla-lower-bound` | `int` | Lower bound of the tuned SLA variable search range | `1` |
| `--sla-fixed-parallel` | `int` | Fixed parallel workers used when `--sla-variable=rate`; defaults to `--sla-upper-bound` for backward compatibility | `None` |
| `--sla-num-runs` | `int` | Number of repeated runs per test point (average taken to reduce fluctuation) | `3` |
| `--sla-number-multiplier` | `float` | Multiplier of total requests relative to the tuned variable (concurrency or rate), i.e. `number = round(variable × N)`; defaults to `2` when not set | `None` |

## Supported Metrics and Operators

| Metric Category | Metric Name | Description | Supported Operators |
|----------|----------|------|------------|
| **Latency** | `avg_latency`, `p95_latency`, `p99_latency` | Mean, P95 and P99 end-to-end latency | `<=`, `<`, `min` |
| | `avg_ttft`, `p50_ttft`, `p90_ttft`, `p95_ttft`, `p99_ttft` | Time from sending a request to receiving the first token | `<=`, `<`, `min` |
| | `avg_tpot`, `p50_tpot`, `p90_tpot`, `p95_tpot`, `p99_tpot` | Time per output token after the first token | `<=`, `<`, `min` |
| **Throughput** | `rps` | Successful requests per second | `>=`, `>`, `max` |
| | `tps` | Output tokens per second | `>=`, `>`, `max` |
| **Success rate** | `success_rate` | Percentage of requests that succeeded, from 0 to 100 | `>=`, `>`, `max` |

Include `s` or `ms` in time thresholds. Without a suffix, `latency` uses seconds and `ttft` and `tpot` use milliseconds. For a 50 ms limit, use `<=50ms` or `<=0.05s`. An older configuration such as `"avg_tpot":"<=0.05"` sets a limit of just 0.05 ms.

Embedding and rerank APIs support only `avg_latency`, `p95_latency`, `p99_latency`, `rps` and `success_rate`. Other metrics cause an error before the test starts.

(sla-params-logic)=
## `--sla-params` Logic

Pass a JSON array to `--sla-params`. Each object defines a group of targets that must all pass together. EvalScope searches each group independently and reports a separate result for each.

### AND Example: Satisfy TTFT and TPOT Simultaneously

Write multiple metrics in the **same object** to indicate they must **all** be satisfied:

```bash
--sla-params '[{"avg_ttft": "<=2s", "avg_tpot": "<=50ms"}]'
```

Meaning: Find the maximum concurrency satisfying **`avg_ttft <= 2s` AND `avg_tpot <= 50ms`**. Only when both metrics are met does that concurrency level pass.

### OR Example: Independently Evaluate Multiple TTFT Thresholds

Write each metric in a **different object** so each group of conditions is evaluated **independently**:

```bash
--sla-params '[{"p99_ttft": "<50ms"}, {"p99_ttft": "<10ms"}]'
```

With `--sla-variable rate`, the results show the highest tested request rate for each P99 time-to-first-token target, one under 50 ms and one under 10 ms.

### AND + OR Combined Example

```bash
--sla-params '[{"avg_ttft": "<=1s", "avg_tpot": "<=50ms"}, {"p99_latency": "<=5s"}]'
```

Meaning:
- **Group 1**: `avg_ttft <= 1s` **AND** `avg_tpot <= 50ms` (both satisfied simultaneously)
- **Group 2**: `p99_latency <= 5s`
- Each group independently completes a binary search and outputs its maximum concurrency value separately.

### Extremum Optimization Mode

When the array has **only one object with only one metric**, and the operator is `max` or `min`, the tool enters extremum optimization mode and directly finds the pressure value corresponding to the optimal metric:

```bash
--sla-params '[{"tps": "max"}]'
```

Meaning: Find the concurrency corresponding to maximum TPS (token throughput).

`max` and `min` cannot be combined with thresholds or another group. Empty groups are also rejected.

## Workflow

EvalScope starts at the value of `--parallel` or `--rate` and tests each value three times by default. It increases the load after a pass, decreases it after a failure and searches between the two. If performance fluctuates or throughput has several peaks, the selection reflects only the values tested.

### Allow some requests to fail

By default, a single failed request fails the group. To tolerate some failures, include the success rate and latency target in the same group. For example, to require at least 90% success and a mean per-run P95 latency of at most two seconds, replace the `--sla-params` argument with the following.

```bash
--sla-params '[{"success_rate": ">=90%", "p95_latency": "<=2s"}]'
```

Suppose you test ten runs of ten requests each. All requests succeed in nine runs and all fail in one.

- The success rate includes every request. The result is 90 / 100 = 90%, meeting the threshold.
- The failed run has no measurable response latency. The latency row shows 9 in `Runs` because only those nine P95 values contribute to the mean. The group passes only if that mean is also at most two seconds.

TTFT and TPOT also use runs with at least one successful request. If such a run lacks a required metric, a group that needs it still fails. For example, a one-token response has no decode interval to measure TPOT. Missing values do not count as zeros.

## Result Contract

Start with `Selected` under `Selections` for each group. `best_observed` identifies the best value found and `none` means no tested value qualified. Then check the success counts and `Groups` under `Probes`. A row showing both `VALID` and `1:FAIL` means the measurement was valid but missed the first group's target.

For `FAILED` rows, check `Reason` for failed requests and missing metrics by run. Groups are independent, so a missing metric in one group may still allow another group to select that value. If a group with a `success_rate` criterion passes, the row can show `VALID` while retaining the failure details.

The CLI and web dashboard show how many runs contributed to each metric. A single run has no statistics table. With two runs, the table shows the mean and sample standard deviation. With three or more, it also shows a two-sided 95% confidence interval for the mean. For P99, the interval applies to the mean of per-run P99 values. EvalScope warns when you use fewer than five runs.

`sla_summary.json` groups results by concurrency or request rate. For example, `parallel_2` represents concurrency 2. The following excerpt shows a few fields.

```json
{
  "parallel_2": {
    "metrics": {"Total Requests": 12, "Success Requests": 12},
    "percentiles": {"Percentiles": ["99%"]}
  }
}
```

In Python, use the return value's `probes` attribute for individual tests and `selections` for each group's final choice. These attributes are omitted from JSON. The service API returns the selections in `table`.

## Usage Examples

These commands assume a local OpenAI-compatible service. Substitute your model name, tokenizer path and service URL. The logs show a selection of tested values.

### 1. Find Maximum Concurrency Meeting P99 Latency <= 2s

```bash
evalscope perf \
 --model Qwen2.5-0.5B-Instruct \
 --tokenizer-path Qwen/Qwen2.5-0.5B-Instruct \
 --url http://127.0.0.1:8801/v1/chat/completions \
 --api openai \
 --dataset random \
 --max-tokens 1024 \
 --prefix-length 0 \
 --min-prompt-length 1024 \
 --max-prompt-length 1024 \
 --sla-auto-tune \
 --sla-variable parallel \
 --sla-params '[{"p99_latency": "<=2s"}]' \
 --parallel 2 \
 --sla-upper-bound 64
```

```text
SLA Auto-tune Summary:
Probes:
┌────────────┬───────────────────┬──────────────┬──────────┬──────────┐
│   Pressure │ Succeeded/Total   │ Run status   │ Groups   │ Reason   │
├────────────┼───────────────────┼──────────────┼──────────┼──────────┤
│          2 │ 12/12             │ VALID        │ 1:PASS   │ -        │
├────────────┼───────────────────┼──────────────┼──────────┼──────────┤
│          4 │ 24/24             │ VALID        │ 1:PASS   │ -        │
├────────────┼───────────────────┼──────────────┼──────────┼──────────┤
│          5 │ 30/30             │ VALID        │ 1:PASS   │ -        │
├────────────┼───────────────────┼──────────────┼──────────┼──────────┤
│          6 │ 36/36             │ VALID        │ 1:FAIL   │ -        │
├────────────┼───────────────────┼──────────────┼──────────┼──────────┤
│          8 │ 48/48             │ VALID        │ 1:FAIL   │ -        │
└────────────┴───────────────────┴──────────────┴──────────┴──────────┘

Selections:
┌──────────────────┬────────────┬───────────────┬───────────────────────────────────────────┐
│ Criteria         │   Selected │ Status        │ Reason                                    │
├──────────────────┼────────────┼───────────────┼───────────────────────────────────────────┤
│ p99_latency <=2s │          5 │ best_observed │ Satisfied at the selected tested pressure │
└──────────────────┴────────────┴───────────────┴───────────────────────────────────────────┘
```

At concurrency 5, all 30 requests succeeded and P99 latency met the target. At concurrency 6, all 36 requests succeeded but P99 latency missed the target. The selected value is therefore 5.

### 2. Find Concurrency with Maximum TPS

```bash
evalscope perf \
 --model Qwen2.5-0.5B-Instruct \
 --tokenizer-path Qwen/Qwen2.5-0.5B-Instruct \
 --url http://127.0.0.1:8801/v1/chat/completions \
 --api openai \
 --dataset random \
 --max-tokens 1024 \
 --prefix-length 0 \
 --min-prompt-length 1024 \
 --max-prompt-length 1024 \
 --sla-auto-tune \
 --sla-variable parallel \
 --sla-params '[{"tps": "max"}]' \
 --parallel 4 \
 --sla-upper-bound 512
```

Example output:
```text
SLA Auto-tune Summary:
Probes:
┌────────────┬───────────────────┬──────────────┬──────────┬──────────┐
│   Pressure │ Succeeded/Total   │ Run status   │ Groups   │ Reason   │
├────────────┼───────────────────┼──────────────┼──────────┼──────────┤
│         32 │ 192/192           │ VALID        │ 1:PASS   │ -        │
├────────────┼───────────────────┼──────────────┼──────────┼──────────┤
│         64 │ 384/384           │ VALID        │ 1:PASS   │ -        │
├────────────┼───────────────────┼──────────────┼──────────┼──────────┤
│        128 │ 768/768           │ VALID        │ 1:PASS   │ -        │
├────────────┼───────────────────┼──────────────┼──────────┼──────────┤
│        256 │ 1536/1536         │ VALID        │ 1:PASS   │ -        │
├────────────┼───────────────────┼──────────────┼──────────┼──────────┤
│        384 │ 2304/2304         │ VALID        │ 1:PASS   │ -        │
├────────────┼───────────────────┼──────────────┼──────────┼──────────┤
│        512 │ 3072/3072         │ VALID        │ 1:PASS   │ -        │
└────────────┴───────────────────┴──────────────┴──────────┴──────────┘

Selections:
┌────────────┬────────────┬───────────────┬──────────────────────────────────┐
│ Criteria   │   Selected │ Status        │ Reason                           │
├────────────┼────────────┼───────────────┼──────────────────────────────────┤
│ tps max    │        384 │ best_observed │ Best observed tps: 8057.14 tok/s │
└────────────┴────────────┴───────────────┴──────────────────────────────────┘
```

### 3. Find Maximum Request Rate Meeting TTFT < 50ms and TTFT < 10ms in Specific Range

```bash
evalscope perf \
 --model Qwen2.5-0.5B-Instruct \
 --tokenizer-path Qwen/Qwen2.5-0.5B-Instruct \
 --url http://127.0.0.1:8801/v1/chat/completions \
 --api openai \
 --dataset random \
 --max-tokens 512 \
 --prefix-length 0 \
 --min-prompt-length 512 \
 --max-prompt-length 512 \
 --sla-auto-tune \
 --sla-variable rate \
 --sla-params '[{"p99_ttft": "<50ms"}, {"p99_ttft": "<10ms"}]' \
 --rate 10 \
 --sla-num-runs 1 \
 --sla-fixed-parallel 40 \
 --sla-lower-bound 10 \
 --sla-upper-bound 40
```

Example output:
```text
SLA Auto-tune Summary:
Probes:
┌────────────┬───────────────────┬──────────────┬────────────────┬──────────┐
│   Pressure │ Succeeded/Total   │ Run status   │ Groups         │ Reason   │
├────────────┼───────────────────┼──────────────┼────────────────┼──────────┤
│         10 │ 20/20             │ VALID        │ 1:PASS, 2:FAIL │ -        │
├────────────┼───────────────────┼──────────────┼────────────────┼──────────┤
│         15 │ 30/30             │ VALID        │ 1:PASS, 2:FAIL │ -        │
├────────────┼───────────────────┼──────────────┼────────────────┼──────────┤
│         17 │ 34/34             │ VALID        │ 1:PASS, 2:FAIL │ -        │
├────────────┼───────────────────┼──────────────┼────────────────┼──────────┤
│         18 │ 36/36             │ VALID        │ 1:PASS, 2:FAIL │ -        │
├────────────┼───────────────────┼──────────────┼────────────────┼──────────┤
│         19 │ 38/38             │ VALID        │ 1:PASS, 2:FAIL │ -        │
├────────────┼───────────────────┼──────────────┼────────────────┼──────────┤
│         20 │ 40/40             │ VALID        │ 1:FAIL, 2:FAIL │ -        │
└────────────┴───────────────────┴──────────────┴────────────────┴──────────┘

Selections:
┌────────────────┬────────────┬───────────────┬───────────────────────────────────────────┐
│ Criteria       │ Selected   │ Status        │ Reason                                    │
├────────────────┼────────────┼───────────────┼───────────────────────────────────────────┤
│ p99_ttft <50ms │ 19         │ best_observed │ Satisfied at the selected tested pressure │
├────────────────┼────────────┼───────────────┼───────────────────────────────────────────┤
│ p99_ttft <10ms │ None       │ none          │ Failed at lower bound (10)                │
└────────────────┴────────────┴───────────────┴───────────────────────────────────────────┘
```

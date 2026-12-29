# Quick Start

Use `evalscope perf` to compare latency and throughput at different concurrency levels. Check the request success rate first, then compare how long users wait for the first token and how many tokens the service produces per second.

## Environment Preparation

Install EvalScope with the performance dependencies using either method.

::::{tab-set}
:::{tab-item} pip installation
```shell
# Install additional dependencies
pip install -U 'evalscope[perf]'
```
:::

:::{tab-item} Source installation
```shell
git clone https://github.com/modelscope/evalscope.git
cd evalscope
pip install -e '.[perf]'
```
:::
::::

For high-concurrency runs, use Python 3.12 or later when possible. Record the Python and `aiohttp` versions for each run when comparing results. EvalScope measures time to first token (TTFT) on the client, so task scheduling and request upload can contribute to the reported time.

## Check a hosted endpoint with one request

By default, `evalscope perf` sends a connection probe before the measured requests. On a metered service, that probe can also incur a charge. To check the endpoint with one request, combine `--number 1` with `--no-test-connection` and leave warmup disabled.

For example, set `SPICY_API_KEY` to your SpicyAPI key and `SPICY_MODEL` to the full ID of a text model. With `--api openai`, EvalScope appends `/chat/completions` to the base URL.

```bash
evalscope perf \
  --api openai --url https://api.spicyapi.ai/v1 \
  --api-key "$SPICY_API_KEY" --model "$SPICY_MODEL" \
  --prompt "Reply with OK." --max-tokens 16 --no-stream \
  --parallel 1 --number 1 --no-test-connection
```

`--prompt` supplies the input without downloading a dataset. When the response includes token counts in `usage`, EvalScope does not need a local tokenizer. Check that one request succeeded before increasing concurrency. A single sample is insufficient to estimate throughput.

## Basic Usage

The example uses Qwen2.5-0.5B-Instruct served by vLLM on an A100, with 1,024 input and 1,024 output tokens. Start an OpenAI-compatible service and set the URL, model name and tokenizer path to match it. If the service requires authentication, set the API key as described in the [parameters guide](./parameters.md).

Choose either the CLI or Python example. Both test five concurrency levels with 730 measured requests in total, excluding connection probes.

::::{tab-set}
:::{tab-item} Command line startup
```bash
evalscope perf \
  --parallel 1 10 50 100 200 \
  --number 10 20 100 200 400 \
  --model Qwen2.5-0.5B-Instruct \
  --url http://127.0.0.1:8801/v1/chat/completions \
  --api openai \
  --dataset random \
  --max-tokens 1024 \
  --min-tokens 1024 \
  --prefix-length 0 \
  --min-prompt-length 1024 \
  --max-prompt-length 1024 \
  --tokenizer-path Qwen/Qwen2.5-0.5B-Instruct \
  --extra-args '{"ignore_eos": true}'
```
:::

:::{tab-item} Python script startup
```python
from evalscope.perf.main import run_perf_benchmark
from evalscope.perf.arguments import Arguments

task_cfg = Arguments(
    parallel=[1, 10, 50, 100, 200],
    number=[10, 20, 100, 200, 400],
    model='Qwen2.5-0.5B-Instruct',
    url='http://127.0.0.1:8801/v1/chat/completions',
    api='openai',
    dataset='random',
    min_tokens=1024,
    max_tokens=1024,
    prefix_length=0,
    min_prompt_length=1024,
    max_prompt_length=1024,
    tokenizer_path='Qwen/Qwen2.5-0.5B-Instruct',
    extra_args={'ignore_eos': True}
)
results = run_perf_benchmark(task_cfg)
```
:::
::::

**Parameter description**:

- `parallel`: Number of concurrent requests, multiple values can be passed, separated by spaces
- `number`: Number of total requests for each concurrency, multiple values can be passed, separated by spaces (corresponding one-to-one with `parallel`)
- `url`: Request URL address
- `model`: Name of the model used
- `api`: API service used, default is `openai`
- `dataset`: Dataset name, here it's `random`, indicating randomly generated dataset, for specific usage instructions [refer to](./examples.md#random-dataset); for more available (multimodal) datasets, please refer to [Dataset Configuration](./parameters.md#dataset-configuration)
- `tokenizer-path`: Model's tokenizer path, used to calculate the number of tokens (necessary for random datasets)
- `extra-args`: Additional parameters in the request, passed as a JSON format string, e.g., `{"ignore_eos": true}` indicates ignoring the end token

```{seealso}
[Complete parameter description](./parameters.md)
```

### Output Results

The output test report summary includes basic information (model, dataset, API type, etc.) and the following four tables:

1. **Performance Overview**: One row per concurrency config, showing RPS, output throughput, success rate, and other scalar metrics
2. **Per-Request Metrics**: Distribution metrics (avg / p50 / p99) for latency, TTFT, TPOT, input/output tokens, etc.
3. **Per-Trace Metrics**: Trace-level metrics for multi-turn conversations (only shown in multi-turn mode)
4. **Workload Throughput**: Global token throughput rates across time windows (Overall / Last 30s / Steady)

The **Performance Overview** below uses simulated data. Check **Success** first, then compare **RPS** (completed requests per second) and **Gen/s** (generated tokens per second).

![Request counts, throughput and success rates at concurrency levels 1, 10, 50, 100 and 200](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/performance.webp)

```{note}
- The summary report covers test results across multiple concurrency levels, allowing users to compare model performance under different concurrency settings. No summary report is generated for a single concurrency level.
- This report will be saved in `outputs/<timestamp>/<model>/performance_summary.txt`, which users can view as needed.
- For explanations of the metrics in the table below, please refer to the "Metric Descriptions" section that follows. Results will be saved in `outputs/<timestamp>/<model>/benchmark.log`.
```

Each concurrency level also gets a separate report. In the run below, all 400 requests succeeded at concurrency 200 in 38.31 seconds. **Test Duration (s)** measures the time from the first request starting to the last one finishing. When `--duration` expires, scheduling stops but outstanding requests still have time to finish, so the run can take longer.

The Performance dashboard and HTML report also show the duration per run. A missing value appears as `—`. The column is hidden if all durations are missing.

```text
Benchmarking summary:
┌───────────────────────────┬───────────────┐
│ Metric                    │         Value │
├───────────────────────────┼───────────────┤
│ ── General ──             │               │
│ Test Duration (s)         │         38.31 │
│ Concurrency               │           200 │
│ Request Rate (req/s)      │         -1.00 │
│ Total / Success / Failed  │ 400 / 400 / 0 │
│ Req Throughput (req/s)    │         10.44 │
│ ── Latency ──             │               │
│ Avg Latency (s)           │         18.78 │
│ TTFT (ms)                 │        717.63 │
│ TPOT (ms)                 │         17.66 │
│ ITL (ms)                  │         17.64 │
│ ── Tokens ──              │               │
│ Avg Input Tokens          │       1024.00 │
│ Avg Output Tokens         │       1024.00 │
│ Output Throughput (tok/s) │      10692.45 │
│ Total Throughput (tok/s)  │      21384.91 │
└───────────────────────────┴───────────────┘
                                                                                         
Percentile results:
┌────────────────┬─────────┬─────────┬─────────┬─────────┬─────────┬─────────┬─────────┬─────────┬─────────┐
│ Metric         │      1% │      5% │     10% │     25% │     50% │     75% │     90% │     95% │     99% │
├────────────────┼─────────┼─────────┼─────────┼─────────┼─────────┼─────────┼─────────┼─────────┼─────────┤
│ Latency (s)    │   17.25 │   17.46 │   17.74 │   18.14 │   18.71 │   19.23 │   20.28 │   20.62 │   20.84 │
│ TTFT (ms)      │  176.30 │  212.60 │  246.76 │  279.87 │  333.79 │ 1082.24 │ 1812.13 │ 2097.23 │ 2319.52 │
│ ITL (ms)       │    0.00 │    0.01 │    0.01 │   10.62 │   15.67 │   20.37 │   26.97 │   32.50 │   50.11 │
│ TPOT (ms)      │   16.61 │   16.80 │   17.02 │   17.31 │   17.76 │   18.06 │   18.18 │   18.28 │   18.36 │
│ Input tokens   │ 1024.00 │ 1024.00 │ 1024.00 │ 1024.00 │ 1024.00 │ 1024.00 │ 1024.00 │ 1024.00 │ 1024.00 │
│ Output tokens  │ 1024.00 │ 1024.00 │ 1024.00 │ 1024.00 │ 1024.00 │ 1024.00 │ 1024.00 │ 1024.00 │ 1024.00 │
│ Output (tok/s) │   49.15 │   49.75 │   50.55 │   53.33 │   54.79 │   56.48 │   57.73 │   58.73 │   59.45 │
│ Total (tok/s)  │   98.30 │   99.50 │  101.09 │  106.66 │  109.58 │  112.97 │  115.46 │  117.45 │  118.89 │
│ Decode (tok/s) │   54.46 │   54.74 │   55.07 │   55.38 │   56.31 │   57.80 │   58.77 │   59.55 │   60.24 │
└────────────────┴─────────┴─────────┴─────────┴─────────┴─────────┴─────────┴─────────┴─────────┴─────────┘
```

### Metric Descriptions

#### Basic Metrics

| Metric | Explanation | Formula |
|--------|-------------|---------|
| Test Duration (s) | Total time from the start to the end of the test process | Last request end time - First request start time |
| Concurrency | Number of clients sending requests simultaneously | Preset value |
| Request Rate (req/s) | Target request scheduling rate; -1 means no rate pacing, while the default closed-loop mode is still bounded by the `--parallel` concurrency cap | Preset value |
| Total / Success / Failed | Total number of requests sent during the test and their success/failure counts | Successful requests + Failed requests |
| Req Throughput (req/s) | Average number of successful requests processed per second | Successful requests / Test Duration |
| Avg Latency (s) | Average time from sending a request to receiving a complete response | Total latency / Successful requests |
| TTFT (ms) | Average time from sending a request to receiving the first response token | Total first chunk latency / Successful requests |
| TPOT (ms) | Time per output token after the first token | Mean request TPOT across streamed replies with a decode phase |
| ITL (ms) | Average gap between successive streamed chunks, each of which may contain multiple tokens | Sum of all inter-chunk intervals / Number of intervals |
| Steady ITL (ms) | Optional metric shown only with `--enable-pd-metrics`; average inter-output chunk interval after excluding each request's first interval | Total inter-output chunk latency after the first interval / Number of post-handoff intervals |
| PD Handoff Latency (ms) | Optional metric shown only with `--enable-pd-metrics`; first interval after the first streamed output chunk, used as a P-D handoff latency proxy in PD-disaggregated serving | First inter-output chunk latency |
| PD Handoff Overhead (ms) | Optional metric shown only with `--enable-pd-metrics`; estimated extra P-D handoff cost after subtracting steady decode latency | max(0, first inter-output chunk latency - median(subsequent inter-output chunk latencies)) |
| Avg Input Tokens | Average number of input tokens per request | Total input tokens / Successful requests |
| Avg Output Tokens | Average number of output tokens per request | Total output tokens / Successful requests |
| Output Throughput (tok/s) | Average number of output tokens processed per second | Total output tokens / Test Duration |
| Total Throughput (tok/s) | Average number of tokens (input + output) processed per second | (Total input tokens + Total output tokens) / Test Duration |
| Decode (tok/s) | Summary and comparison tables use the average TPOT. An average of 20 ms gives 50 tok/s. | 1000 / average TPOT in ms |

#### Multi-Turn Metrics

The following metrics are only shown in multi-turn conversation mode. For details, see [Multi-Turn Stress Testing](./multi_turn.md).

| Metric | Explanation | Formula |
|--------|-------------|---------|
| Turns/Req | Average number of historical dialogue turns per request in multi-turn conversations (1 for single-turn) | Total input turns / Successful requests |
| Cache Hit (%) | Estimated prefix cache hit rate based on the ratio of cached tokens to input tokens (requires prefix caching enabled on the server and `cached_tokens` field returned) | Total cached tokens / Total input tokens × 100% |
| 1st-Turn TTFT (ms) | Average TTFT for the first turn (cold prefill) in multi-turn conversations | Sum of all first-turn TTFTs / Number of conversations |
| Subseq. TTFT (ms) | Average TTFT for subsequent turns (can hit prefix cache) in multi-turn conversations | Sum of all subsequent-turn TTFTs / Number of subsequent-turn requests |

#### Speculative Decoding Metrics

The following metrics are only shown in speculative decoding scenarios.

| Metric | Explanation | Formula |
|--------|-------------|---------|
| Decoded Tok/Iter | Average number of tokens accepted per model forward pass (iteration), reflecting draft model accuracy | (Total output tokens − 1) / (Total chunks − 1) |
| Spec. Accept Rate | Approximate token acceptance rate for speculative decoding; closer to 1 means a more accurate draft model | 1 − 1 / (Decoded Tok/Iter) |

#### Percentile Metrics

> For latency, P99 is the time within which about 99% of requests finished. ITL measures gaps between streamed chunks, so one request can contribute several intervals.

| Metric | Explanation |
|--------|-------------|
| Latency (s) | Time from sending the request to receiving the complete response. With TTFT and TPOT in milliseconds, latency in seconds for a streamed request is `(TTFT + TPOT × (output tokens − 1)) / 1000`. |
| TTFT (ms) | The time from sending a request to generating the first token (in milliseconds), assessing the initial packet delay. |
| ITL (ms) | Percentiles across the gaps between successive streamed chunks. A high P99 can indicate occasional long pauses. |
| Steady ITL (ms) | Optional `--enable-pd-metrics` metric. It excludes the first inter-output chunk interval from each request and reports percentiles over the remaining intervals. |
| PD Handoff Latency (ms) | Optional `--enable-pd-metrics` metric. It uses the first inter-output chunk interval as a proxy for P-D handoff latency. |
| PD Handoff Overhead (ms) | Optional `--enable-pd-metrics` metric. It subtracts the median of later inter-output chunk intervals from the first interval and clamps negative values to 0. |
| TPOT (ms) | The time required to generate each output token (excluding the first token, in milliseconds), assessing decoding speed. |
| Input tokens | The number of tokens input in the request. |
| Output tokens | The number of tokens generated in the response. |
| Output (tok/s) | The number of tokens output per second: Output tokens / Latency. |
| Total (tok/s) | The number of tokens processed per second: (Input tokens + Output tokens) / Latency. |
| Decode (tok/s) | Calculate `1000 / TPOT` for each request using TPOT in milliseconds, then take percentiles of those rates. |

#### Per-Trace and Workload Throughput Metrics

In multi-turn mode, two additional tables are output: **Per-Trace Metrics** (trace-level distribution metrics) and **Workload Throughput** (global token throughput rates across time windows). For details, see [Multi-Turn Stress Testing — Output Metrics](./multi_turn.md#output-metrics).


## Visualizing Test Results

### View a performance report offline

By default, `perf_report.html` loads Plotly.js from a CDN. To save a separate copy with interactive charts, point
`output_dir` at the directory containing the `parallel_*` or `rate_*` subdirectories of a completed test.

```python
from evalscope.perf.utils.report.generate_report import gen_perf_html_report

gen_perf_html_report(
    output_dir='outputs/<timestamp>/<model>',
    results={},
    args=None,
    output_html_name='perf_report_offline.html',
    offline=True,
)
```

This reads the saved results without rerunning the test. Embedding Plotly.js once adds a few MB. Copy just
`perf_report_offline.html` to the offline machine and open it in a browser. No server is needed.

### Web Dashboard

After the test, start the service from the directory containing `outputs`. If it is already running, scan the output root in **Performance**.

```bash
pip install -U 'evalscope[service]'
evalscope service --host 127.0.0.1 --outputs outputs
```

Open a report in **Performance** and select **Runs → Requests**. All eight requests below succeeded, but responses 2 and 6 hit the 512-token limit and were cut short.

![Two of eight successful requests reached the output limit, with reasoning and text token counts shown separately](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/requests-en.webp)

Request 2 used 352 tokens for reasoning, leaving 160 for the answer. For incomplete answers, check whether the provider counts reasoning tokens toward the output limit. A dash means no value was recorded.

To [compare latency and throughput](../../get_started/visualization.md#compare-performance-runs), set several concurrency levels when [creating the load test](../web_tasks.md#create-a-load-test).

### Using WandB

First, install wandb and obtain the corresponding [API Key](https://wandb.ai/settings):
```bash
pip install wandb
```

To upload the test results to the wandb server and visualize them, add the following parameters when launching the evaluation:
```bash
# ...
--visualizer wandb
--name 'name_of_wandb_log'
```

For example:

![wandb sample](https://modelscope.oss-cn-beijing.aliyuncs.com/resource/wandb_sample.png)


### Using SwanLab

First, install SwanLab and obtain the corresponding [API Key](https://swanlab.cn/space/~/settings):
```bash
pip install swanlab
```

To upload the test results to the swanlab server and visualize them, add the following parameters when launching the evaluation:
```bash
# ...
--visualizer swanlab
--name 'name_of_swanlab_log'
```

For example:

![swanlab sample](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/swanlab.png)

If you prefer to use [SwanLab in local dashboard mode](https://docs.swanlab.cn/guide_cloud/self_host/offline-board.html), install swanlab dashboard first:

```bash
pip install 'swanlab[dashboard]'
```

and set the following parameters instead:
```bash
--swanlab-api-key local
```

Then, use `swanlab watch <log_path>` to launch the local visualization dashboard.

### Using ClearML
Please install ClearML using the following command:
```bash
pip install clearml
```

Initialize the ClearML server:
```bash
clearml-init
```

Add the following parameters before starting the test:
```bash
# You can use the CLEARML_PROJECT_NAME environment variable to specify the project name
--visualizer clearml
--name 'name_of_clearml_task'
```

![clearml sample](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/clearml_vis.jpg)

# Visualization

Use the WebUI to [open existing results](#installation-and-startup) or [start an evaluation or load test](../user_guides/web_tasks.md).

(quick-experience)=
## Compare the sample reports

The repository includes two IFEval reports. You can compare them without an API key. If you already have a checkout, skip `git clone` and `cd` and run the commands from the repository root.

```bash
pip install -U 'evalscope[service]'
git clone --depth 1 https://github.com/modelscope/evalscope.git
cd evalscope
evalscope service --host 127.0.0.1 --outputs examples/viz
```

1. Open the URL printed in the terminal. In **Evaluations**, select `qwen-plus` and `qwen3-max` and click **Compare**.
2. In **Score Comparison**, choose **Vs Baseline** and set `qwen-plus` as the baseline. The IFEval scores are 90% and 80%, respectively.
3. In **Prediction Comparison**, select **IFEval** and the `default` subset. Keep the threshold at 0.99 and click **Split**. On versions without **Split**, select **Above** for `qwen-plus` and **Below** for `qwen3-max`.

Only one of the ten samples has different scores. Sample **#8** asks for a letter entirely in lowercase. The `qwen3-max` response scores zero because its signature, `[Your Name]`, contains two capital letters. The `qwen-plus` response earns full credit.

You can also [compare these reports on the command line](../user_guides/compare.md) to list regressions.

If the list is empty, check that `examples/viz/qwen-plus/reports` exists under the current directory. The screenshots below show other runs.

## Installation and Startup

### 1. Install Dependencies

Skip this step if you installed the package above. The release includes the frontend. When working from the main branch, [build the frontend from source](installation.md).

```bash
pip install -U 'evalscope[service]'
```

### 2. Start Service

Run this command from the directory containing `outputs`. If the directory does not exist yet, omit `--outputs outputs`.

```bash
evalscope service --host 127.0.0.1 --outputs outputs
```

Open the URL printed in the terminal, usually `http://127.0.0.1:9000/dashboard`.

- **Change directories.** In **Dashboard** or **Evaluations**, enter the parent directory of your runs (default `./outputs`) and click **Scan**. A single run’s `reports` folder excludes the other runs.
- **Change ports.** If port 9000 is busy, add `--port 9001`.
- **Allow remote access.** Use a path the server can read. Omitting `--host` binds the service to all network interfaces (`0.0.0.0`). Restrict access to trusted users.

### 3. Interface Settings

Change the language or theme at the top right. See the [FAQ](faq.md) for missing reports and 404 errors.

(feature-introduction)=
## Features

### Evaluation Report List

In **Evaluations**, filter by model or dataset, or group runs by model. Click a row for details. Select one report to open the HTML version or several to compare scores. Check that the runs use the same samples and scoring method.

![Select three reports from the same round and click Compare at the bottom right](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/reports-en.webp)

### Multi-Model Comparison

#### Score Comparison

**Absolute** shows raw scores. Choose **Vs Baseline** and select a reference report to see differences in percentage points (pp).

![Scores by benchmark, differences from model-A and a radar chart for all three models](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/scores-en.webp)

#### Prediction Comparison

Select a dataset and subset shared by two or three reports. **Split** shows samples where at least one model meets the threshold and another falls below it. To find regressions, select **Above** for the baseline and **Below** for the new model.

![52 of 100 FormatQA samples have split scores. Only model-C passes on this order](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/predictions-en.webp)

This task requires JSON. Both `"168"` and `"true"` are strings. Only model-C returns the amount as a number (`168`) and the shipping status as a boolean (`true`).

The filters show each model’s pass rate across scored samples. The percentage above each answer is its score on the current sample. Missing scores are ignored. Changing the threshold leaves the scores intact.

#### Model Management

Add reports under **Selected Reports**. Score comparison includes all selected reports. Choose two or three at a time for prediction comparison.

### Single Model Evaluation Details

#### Results tab

Choose a dataset on the left to see overall and per-subset scores. When available, the report also shows time to first token (TTFT), average latency and token counts.

![Eight MMLU subset scores for model-C with latency and token usage](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/results-en.webp)

#### Diagnosis tab

Select an issue to inspect the affected samples and tool calls. Basic analysis uses saved results. Before running model analysis, check what data will be sent and the request limit. See [Evaluation diagnosis](../user_guides/diagnosis.md).

#### Samples tab

Choose a subset to inspect prompts, responses, references and scores. Click an image to enlarge it. [Agent Trace](../user_guides/agent/index.md#trace-visualization) shows each tool call and its result together. For longer traces, use the sidebar to jump to a step. Direct shows what the CLI recorded. Bridge also shows forwarded model requests. Return to Reports to [import or score traces](../advanced_guides/custom_dataset/recorded_agent.md).

#### Dataset Navigation

The selected dataset stays active across Results, Diagnosis and Samples.

### Dashboard

In **Dashboard → Eval**, search for a model or benchmark and expand a row to see past scores. Select two runs and click **Compare** to see which answers changed.

![Expanded history showing 18 ARC scores for model-A and the latest change](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/dashboard-en.webp)

Searching and switching tabs preserve the selection. Rescanning or changing directories clears it.

### Benchmark Browser

In **Benchmarks → Browse**, filter by task type, tag or name. Open a card to check the task, sample count and metrics. You can then [estimate evaluation costs](../user_guides/web_tasks.md#estimate-evaluation-costs).

### Compare performance runs

In **Performance**, select runs and click **Compare**. To compare throughput across concurrency levels, keep input lengths, output limits, streaming and load patterns consistent. Check success rates and latency alongside throughput.

![Latency, TTFT, TPOT, throughput and success rates for three services across 12 concurrency levels](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/perf-en.webp)

For latency percentiles and individual finish reasons, open [Runs](../user_guides/stress_test/quick_start.md#web-dashboard).

### Online Evaluation and Stress Test

Choose **Evaluation** or **Performance** under **Tasks**. See [Create tasks in the WebUI](../user_guides/web_tasks.md) for model connections, sampling and execution environments.

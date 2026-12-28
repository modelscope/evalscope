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
3. Click **-10 pp** for IFEval. **Answer Comparison** opens on **Newly incorrect**. On older versions, open **Prediction Comparison**, choose IFEval and `default`, set the threshold to 0.99 and select **Above** for `qwen-plus` and **Below** for `qwen3-max`.

Only one of the ten samples has different scores. Sample **#8** asks for a letter entirely in lowercase. The `qwen3-max` response scores zero because its signature, `[Your Name]`, contains two capital letters. The `qwen-plus` response earns full credit.

You can also [compare these reports on the command line](../user_guides/compare.md#compare-in-the-cli-and-python) to list regressions.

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

In **Evaluations**, select one report to [inspect scores, usage and individual answers](../user_guides/reports.md).

### Multi-Model Comparison

<span id="score-comparison"></span><span id="model-management"></span>

Select several reports and click **Compare**. [Find fixes and regressions](../user_guides/compare.md) or recalculate pass rates for your workload.

<span id="prediction-comparison"></span>

#### Answer Comparison

To inspect two or three answers side by side, [filter by score](../user_guides/compare.md#filter-by-score).

### Single Model Evaluation Details

<span id="results-tab"></span><span id="diagnosis-tab"></span><span id="samples-tab"></span><span id="dataset-navigation"></span>

Open **Diagnosis** in a report to [investigate failures](../user_guides/diagnosis.md).

[Agent Trace](../user_guides/agent/index.md#trace-visualization) shows each tool call and its result together. For longer traces, use the sidebar to jump to a step. Direct shows what the CLI recorded. Bridge also shows forwarded model requests. Return to Reports to [import or score traces](../advanced_guides/custom_dataset/recorded_agent.md).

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

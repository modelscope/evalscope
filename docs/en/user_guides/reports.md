# Read an evaluation report

[Start the WebUI](../get_started/visualization.md#installation-and-startup) and open **Evaluations**. To see which answers improved after a model change, [compare two runs](compare.md).

## Evaluation Report List

In **Evaluations**, filter by model or dataset, or group runs by model. Click a row for details. Select one report to open the HTML version or several to compare scores. Check that the runs use the same samples and scoring method.

![Select three reports from the same round and click Compare at the bottom right](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/reports-en.webp)

## Results tab

Choose a dataset on the left to see overall and per-subset scores. When available, the report also shows time to first token (TTFT), average latency and token counts.

![Eight MMLU subset scores for model-C with latency and token usage](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/results-en.webp)

## Diagnosis tab

Select an issue to inspect the affected samples and tool calls. Basic analysis uses saved results. Before running model analysis, check what data will be sent and the request limit. See [Evaluation diagnosis](diagnosis.md).

## Samples tab

Choose a subset to inspect prompts, responses, references and scores. Click an image to enlarge it. For tool arguments and results, open the [agent trace](agent/index.md#trace-visualization).

## Dataset Navigation

The selected dataset stays active across Results, Diagnosis and Samples.

# Create tasks in the WebUI

[Start the WebUI](../get_started/visualization.md#installation-and-startup) and choose **Evaluation** or **Performance** under **Tasks**. Both can use the same model connection. To test a new connection, [try five questions](#run-a-small-evaluation).

## Estimate evaluation costs

Version 1.16.0 does not include the cost estimator. To use it, [install from the main branch and build the frontend](../get_started/installation.md).

1. Select benchmarks under **Benchmarks → Cost estimate**. Click **Selected only** to review the list.
2. Choose a preset or enter your provider’s currency and rates per million tokens. Set the cache hit rate, Thinking option and repeat count. Expand a row to adjust input and output lengths per sample.
3. Check the total and the breakdown by benchmark. At ¥3 per million input tokens and ¥12 per million output tokens, the 5,140 samples across nine benchmarks below cost an estimated ¥121.79.

![Per-sample usage, total tokens and estimated costs for nine benchmarks](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/budget-en.webp)

In **Settings**, set **Sampling mode** to **Count** and enter 50 per subset. Each benchmark here has one subset, so the estimate drops to ¥10.82 for 450 samples.

![Check the new sample count and estimated cost after setting a per-subset limit](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/limit-en.webp)

The limit applies to each subset. If subset sizes are unknown, the estimator uses the total sample count. Judge calls use the same prices with no cache hits. Tools, sandboxes and some media generation may cost extra. Click **Export CSV** to save the breakdown.

```{important}
**Configure task** copies the selected datasets, global sampling settings and repeat count. Selecting all samples schedules a full evaluation. Per-row estimates, prices and the Thinking option only affect the estimate. Check the sample limit and model settings before submitting.
```

## Run a small evaluation

For an OpenAI-compatible service, open **Tasks → Evaluation**.

1. Select **OpenAI-compatible**. Enter the model name accepted by the service, its base URL (such as `http://localhost:8000/v1`) and the API key if required. Here `localhost` means the machine running EvalScope. The task alias is for display only.
2. Select `gsm8k` alone, choose **Count**, enter 5 and run once. New forms default to five samples per subset. Drafts, templates and the cost estimator can override that setting.
3. Click **Preview settings** to check the model, sample count, repeats, scoring and execution environment. The preview makes no model calls or sandbox connections.
4. Click **Start Evaluation**. The service validates the settings again. Paid APIs may incur charges. When the run finishes, check the GSM8K `main` subset for five scored samples.

Under **More Parameters**, leave temperature blank for the service default or enter `0` to set it to zero. Apply or cancel any pending JSON edits.

The task below uses six datasets with up to 100 samples per subset. Save a template to reuse the configuration.

![Six datasets, the limit per subset and the effective evaluation settings](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/tasks-en.webp)

### Model connections and keys

| API type | Example model API URL | Supported tasks |
|---|---|---|
| OpenAI-compatible | `http://localhost:8000/v1` | Evaluation and load testing |
| OpenAI Responses | `https://api.openai.com/v1` | Evaluation and load testing |
| Anthropic Messages | `https://api.anthropic.com` or `https://api.anthropic.com/v1/messages` | Evaluation and load testing |
| Local Transformers | Loads a model on the server without a URL or key | Load testing |

For the DashScope Anthropic-compatible endpoint, select **Anthropic Messages** and use `https://dashscope.aliyuncs.com/apps/anthropic`. The `evalscope[service]` installation includes the Anthropic SDK.

The browser stores keys in plain text only when you choose to save them. **Avoid saving keys on shared devices.** Re-enter temporary keys and custom JSON extensions after reloading. Recreate connections, drafts and templates saved in the old format. Old entries, including saved keys, remain in browser storage.

### Tasks that run code

The form lists environments supported by all selected benchmarks. Split the task if no environment works for all of them. Drafts and templates restore the previous choice, including host execution.

- HumanEval supports a sandbox or the service host. **Code run on the host has no sandbox isolation.** MBPP requires a sandbox. Check the requirements of custom benchmarks.
- Select Docker for DeepSWE and Claw-Eval. Both manage their own containers.
- Select a Harbor environment for each Terminal-Bench version. Configure Harbor’s E2B connection on the server.
- For [remote E2B](sandbox.md), use the server defaults or specify an API URL and domain. A different destination requires a temporary key.

## Create a load test

Choose a connection and dataset under **Tasks → Performance**. Closed-loop mode limits concurrency. Open-loop mode sends requests at a target rate without a concurrency cap.

The closed-loop test below pairs concurrency levels `1,2,4,8,12` with request counts `64,128,256,256,256` in order, for 960 scheduled test requests. The output limit is 128 tokens. Whether reasoning tokens count toward it depends on the provider.

![Five closed-loop concurrency levels, request counts and the output limit](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/perfForm-en.webp)

Review the settings and click **Start Performance Test**. For a first test, try one level and check for truncated responses in [Runs](stress_test/quick_start.md#web-dashboard). With multiple levels, [compare latency and throughput](../get_started/visualization.md#compare-performance-runs).

## Monitor tasks and open reports

The task page shows progress, logs and report links. You can reload the page or return to the form to start another task from the same draft.

**Tasks** lists active tasks and the 20 most recent launches on this service. For older reports or command-line runs, scan the output directory in **Evaluations** or **Performance**.

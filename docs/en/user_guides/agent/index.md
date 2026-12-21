# Agent Evaluation

You can run a new evaluation or import existing agent traces to review tool calls and score the final answers.

## Choose an evaluation method

| Goal | Method |
|---|---|
| Test how well a model uses tools on benchmarks such as GSM8K or AIME | [Native AgentLoop](native.md) |
| Run an agent CLI such as Claude Code, Codex, OpenCode, Gemini CLI, Hermes or DeepSeek Harness and route its model requests to the model under test | [External Agent Bridge](bridge.md) |
| Review existing OpenTelemetry traces or score past runs with a new rule | [Offline Agent Evaluation](../../advanced_guides/custom_dataset/recorded_agent.md) |

For a new run, use `TaskConfig.agent_config` to select AgentLoop or Agent Bridge. The offline example reads trace files directly and needs no `agent_config`.

## Trace visualization

[Start the WebUI](../../get_started/visualization.md#installation-and-startup). In **Evaluations**, open a report, choose a dataset and select **Samples**. Open **Agent Trace** for a sample with a recorded trace.

The timeline groups model responses, tool calls and results by step. It also shows reasoning, latency, token usage, sandbox commands, reminders and errors when recorded.

For example, the user asks whether order `A4217` will arrive before 6 pm. The agent passes the tracking ID `PKG-7391` from `get_order` to `track_package`. The returned delivery window of 4:30–5:30 pm matches the answer.

![The agent looks up the order, then uses its tracking ID to retrieve the delivery window](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/trace-en.webp)

## FAQ

**When should I set `agent_config`, and when should I rely on a benchmark's built-in AgentLoop?**

- **Add tool calls to a regular task.** To let a model check its GSM8K calculations with Python, set `TaskConfig.agent_config` to [`NativeAgentConfig`](native.md). To evaluate a standalone agent CLI, use [`ExternalAgentConfig`](bridge.md).
- **Use the benchmark’s tools and environment.** For GAIA or SWE-bench Agentic, you can omit `agent_config`. To change the native strategy or step limit, set `strategy` or `max_steps` in `NativeAgentConfig`. You can add tools with `tools`. If the benchmark already supplies a tool with the same name, such as `bash`, its implementation takes precedence.
- **Run an external CLI in the benchmark’s environment.** For example, `swe_bench_pro` prepares an environment for each sample. Omit `environment` when configuring the [external Agent Bridge](bridge.md).

For mode-specific issues, see each sub-page: [Native AgentLoop FAQ](native.md#faq) · [External Agent Bridge FAQ](bridge.md#faq).

```{toctree}
:hidden:

native.md
bridge.md
../../advanced_guides/custom_dataset/recorded_agent.md
```

After evaluation, use [Evaluation diagnostics](../diagnosis.md) to inspect facts, trace findings and example samples.

# Agent Evaluation

EvalScope's **Agent Evaluation** lets either the model itself or an off-the-shelf agent CLI complete an evaluation sample inside a controlled multi-turn tool-use loop. The full interaction is recorded for step-by-step replay in the Web UI.

## Two modes

| Mode | When to use | Docs |
|------|-------------|------|
| **Native AgentLoop** | Wrap a regular benchmark (GSM8K, AIME, SWE-bench, …) in a tool-use loop to evaluate the **model's own** tool-use ability | [Native AgentLoop Mode](native.md) |
| **External Agent Bridge** | Evaluate **Claude Code / Codex / OpenCode / Gemini CLI / Hermes / DeepSeek Harness** and similar off-the-shelf agent CLIs; EvalScope forwards the CLI's LLM traffic to your evaluation model | [External Agent Bridge Mode](bridge.md) |

Both modes are configured through `TaskConfig.agent_config`. A single evaluation picks exactly one mode.

## Trace visualization

After the evaluation, check which tools the model called for each sample and what each call returned.

1. [Install the dashboard dependencies](../../get_started/visualization.md). From the directory containing `outputs`, run `evalscope service --host 127.0.0.1 --outputs ./outputs`.
2. Open the report in the dashboard, choose a dataset and select **Samples**.
3. Open a sample with a trace and follow its model responses, tool calls and results in the Agent Trace view.

In chronological order the view shows:

- **The model's reply at each step** (reasoning, latency, token usage)
- **Tool calls and their observations** (multiple calls within one step are grouped)
- **Sandbox commands** (bash, python_exec, or the external CLI's actual command line)
- **System reminders and errors** (nudges when the model fails to call a tool, plus parse / tool-execution errors)

In this simulated trip, expand `get_weather` and check the city, date, and forecast. Does the tool result support the suggestion to bring an umbrella?

![An agent checks trains, plans a route and uses the weather forecast in its reply](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/trace-en.webp)

```{seealso}
For the Web dashboard in general (report comparison, sample details, …), see [Visualization](../../get_started/visualization.md).
```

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
```

After evaluation, use [Evaluation diagnostics](../diagnosis.md) to inspect facts, trace findings and example samples.

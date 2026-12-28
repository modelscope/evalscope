# Agent Evaluation

You can run a new evaluation or import existing agent traces to review tool calls and score the final answers.

![EvalScope agent evaluation architecture. The benchmark defines the workspace and scoring, the agent runs the task, and external traces can be imported separately.](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/agent/20261225-b819267d/agent-evaluation-en.webp){.evalscope-zoomable}

For example, choose Codex and E2B for Terminal-Bench. Harbor prepares the task environment in E2B, and EvalScope starts Codex there. Codex can call the model directly or send requests through Agent Bridge. Harbor then runs the official tests. The EvalScope report shows the score alongside the trace.

## Choose a starting point

| Goal | What to use |
|---|---|
| Test the model directly or use the benchmark’s built-in agent | Leave out `agent_config` to keep the benchmark defaults |
| Give the model tools such as Python | [Native AgentLoop](native.md) |
| Run Codex, Claude Code or DSH, or switch between Docker and E2B | [Run an agent](execution.md) |
| Connect a CLI to a model that only supports Chat Completions | [Forward requests with Bridge](bridge.md) |
| Evaluate an agent you run yourself or rescore a past run | [Import or receive traces](../../advanced_guides/custom_dataset/recorded_agent.md) |

## Trace visualization

[Start the WebUI](../../get_started/visualization.md#installation-and-startup). In **Evaluations**, open a report, choose a dataset and select **Samples**. If a sample has a recorded trace, it appears below the question.

Each tool call appears with its result. If a command fails, look for its exit code or error message. Use the sidebar to navigate longer traces. Expand **Full Trace (JSON)** to inspect the original events and IDs.

For example, the user asks whether order `A4217` will arrive before 6 pm. The agent passes the tracking ID `PKG-7391` from `get_order` to `track_package`. The returned delivery window of 4:30–5:30 pm matches the answer.

![The agent looks up the order, then uses its tracking ID to retrieve the delivery window](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/trace-en.webp)

Each tool card pairs a call with its result. Commands that share a terminal response show that output once. Missing output, duration or exit status means the source did not report it. Check the sample score to see whether the task passed.

```{toctree}
:hidden:

native.md
execution.md
bridge.md
../../advanced_guides/custom_dataset/recorded_agent.md
```

After evaluation, use [Evaluation diagnostics](../diagnosis.md) to inspect facts, trace findings and example samples.

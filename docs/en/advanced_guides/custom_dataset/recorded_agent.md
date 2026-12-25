# Import and evaluate agent traces

Import a file or send traces directly from your agent. **You decide when to score them.** If you already have test cases with reference answers, see [batch evaluation](#batch).

## Start with a file

Choose a private directory for traces. Replace `run.otlp.json` with your file. You can also import Collector JSONL, OTLP protobuf (`.pb`) or Harbor `trajectory.json`. Reading `trajectory.atif.jsonl` and `trajectory.atif-e.jsonl` requires `atif` 2.0. Conversion may omit v2-specific fields.

```bash
export EVALSCOPE_TRACE_DIR="$PWD/private-traces"
evalscope trace import run.otlp.json
evalscope trace list
```

Set `KEY` to the record key printed by the import command. Inspect the trace and score the entire task.

```bash
evalscope trace show "$KEY"
evalscope trace score "$KEY"
```

For one subagent, set `AGENT_SPAN_ID` to its node ID from `show` and replace `42` with the reference answer. To rescore the same snapshot, set `SNAPSHOT_PATH` to the path printed by `score`.

```bash
evalscope trace score "$KEY" --root "$AGENT_SPAN_ID" --reference '42'
evalscope trace rescore "$SNAPSHOT_PATH"
```

## Receive traces over HTTP

Install `evalscope[service]`. Runs started with the same directory configured also save their traces there. Remove secrets from messages and tool output before sending them. Restrict access to the directory and token.

Set `EVALSCOPE_TRACE_TOKEN`, run `evalscope service` and expand **Import or evaluate traces** on Reports. For a single sample open **Samples → Inspect and score trace**. Send `Authorization: Bearer <token>` on all trace requests. OTLP/HTTP accepts JSON or protobuf with optional gzip at `POST /v1/traces`. Both compressed and decoded payloads are limited to 8 MiB. Intake stores evidence without scoring. Duplicate spans are idempotent. A conflict rejects the batch.

| Action | Endpoint |
|---|---|
| Browse | GET /api/v1/traces and GET /api/v1/traces/{key} |
| Score | POST /api/v1/traces/score with `{"records":[{"key":"…","version":"…","root":"…","reference":"42"}]}` |
| Rescore | POST /api/v1/traces/score with `{"snapshot":"…"}` |

Use `--attempt` or the `X-EvalScope-Attempt` header to bind records explicitly. For whole tasks, `--usage-key` or `usage_key` selects one historical usage source. A subtree contains only descendants identified by parent IDs. Tool success uses known outcomes and reports coverage separately. Exact match requires a terminal answer. Replays write separate reports without launching the evaluated model or sandbox. Use `--judge-config` with a JudgeConfig JSON file for optional, separately billed judge calls.

(batch)=
## Batch evaluation with reference answers

Use this workflow to match recordings to a fixed set of test cases and reference answers.

## Review a sample report and trace

[Install EvalScope](../../get_started/installation.md) and download the [EvalScope repository](https://github.com/modelscope/evalscope). Run the [example script](https://github.com/modelscope/evalscope/blob/main/examples/agent/otel_trace_import.py) from the repository root. It reads two bundled traces and needs no model API key.

```bash
python examples/agent/otel_trace_import.py
```

Expect `Num=2`, `Correct=2` and `Score=100%`. Open `reports/report.html` in the `outputs/recorded-…` directory printed by the script to see the scores.

To check whether the agent’s reply matches the forecast for Paris, [open the dashboard](../../user_guides/agent/index.md#trace-visualization), select the `recorded-agent` report and open the Paris weather trace under **Samples**.

| What to check in Agent Trace | Recorded value |
|---|---|
| Which tool did the agent call and with what arguments? | `get_weather` with `{"city": "Paris"}` |
| What did the tool return? | `rainy` |
| What did the user receive? | `The weather in Paris is rainy.` |

**What does the score mean?** The demo checks that the reply contains the reference answer and at least one tool result matches it exactly. If a tool returned `rainy`, the answer can pass even if the agent looked up the wrong city or replied `It is not rainy.`

## Import your own traces

This example covers a single agent that calls tools sequentially, gets successful results and returns text. Each trace must include the user’s question, the final reply, tool calls and their results. Latency and token counts alone are insufficient.

Prepare two files in the repository root.

1. **Test cases** in `cases.jsonl`. Each line contains a unique string ID, the original user question and a reference answer you provide.
2. **Traces** in `traces.jsonl`. Record one run per case. Set the custom attribute `evalscope.sample_id` on the run’s `invoke_agent` span to the corresponding `case_id`. The script also checks that the questions match exactly.

Here is one line of `cases.jsonl`. The bundled [Paris weather trace](https://github.com/modelscope/evalscope/blob/main/tests/agent/fixtures/otel/0.otlp.json) uses the same sample ID, `0`.

```json
{"case_id":"0","question":"What is the weather in Paris?","answer":"rainy"}
```

::::{dropdown} How do I export traces with OpenTelemetry Collector?
Add the file exporter below to your Collector Contrib configuration and include `file/recorded` in the existing `service.pipelines.traces.exporters` list. Copy the exported `/out/traces.jsonl` to the repository root or point `--traces` to the file where the script can read it.

```yaml
exporters:
  file/recorded:
    path: /out/traces.jsonl
    format: json
```
::::

::::{dropdown} Which OTLP fields do I need?
Enable message content capture in your application. Each trace must contain exactly one completed `invoke_agent` span. Model and tool calls cannot overlap. Compare `gen_ai.operation.name` and the associated attributes with the [example instrumentation](https://github.com/modelscope/evalscope/blob/main/tests/agent/fixtures/otel/_generate.py).

| Where to record it | Required content |
|---|---|
| `invoke_agent` | Match `evalscope.sample_id` to `case_id`. Omitting `evalscope.subset` selects `default`. |
| `invoke_agent` | Use one user message matching `question` exactly in `gen_ai.input.messages` and one assistant message with the actual reply to the user in `gen_ai.output.messages`. |
| Model output or `execute_tool` | Record `id`, `name` and `arguments` in the model’s `tool_call`, or set `gen_ai.tool.call.id`, `gen_ai.tool.name` and `gen_ai.tool.call.arguments` on the tool span. If both sources record the call, they must agree. |
| `execute_tool` or subsequent model input | Supply `gen_ai.tool.call.result` or a subsequent `tool_call_response.response` with the same call ID. Calls shown only as prompt examples do not count as evidence. |
::::

Run the following command from the repository root. You can also pass a single OTLP JSON file or a directory of `*.otlp.json` files to `--traces`.

```bash
python examples/agent/otel_trace_import.py --data cases.jsonl --traces traces.jsonl
```

To try the single case above, replace `traces.jsonl` with `tests/agent/fixtures/otel/0.otlp.json`. Expect `Correct=1`. Save the printed run directory for re-scoring.

If the script stops before scoring, check for duplicate IDs, mismatched questions and missing tool results. Incomplete records stop the import. A complete record that fails the scoring rule scores zero.

## Re-score with a new rule

Suppose you want to check that the agent looked up Paris and followed your weather app’s required sentence format. To add these checks, edit the Python scoring function in the example script.

::::{dropdown} Python example — Check the city, tool result and reply format
Use this rule only for the Paris weather case above. In the [example scoring function](https://github.com/modelscope/evalscope/blob/main/examples/agent/otel_trace_import.py#L115-L122), replace the two lines starting with `observations =` and `correct =`. Indent the snippet to match the existing `return Score(...)`.

```python
calls = {
    call.id
    for message in task_state.messages
    if message.role == 'assistant'
    for call in message.tool_calls or []
    if call.function.name == 'get_weather' and call.function.arguments.get('city') == 'Paris'
}
has_result = any(
    isinstance(message, ChatMessageTool) and message.tool_call_id in calls and message.text == reference
    for message in task_state.messages
)
correct = has_result and original_prediction.strip() == f'The weather in Paris is {reference}.'
```

The call ID ties the result to the Paris lookup. This rule rejects `It is not rainy.`, but it also rejects correct paraphrases. Adapt the last line if you allow free-form replies.
::::

Keep the same case IDs and questions. Replace `outputs/recorded-…` with the run directory printed during import. Save a copy of the original report first if you want to compare scores.

```bash
python examples/agent/otel_trace_import.py --data cases.jsonl --rerun-review outputs/recorded-…
```

Re-scoring reads the saved replies and tool results without needing the original OTLP file. The Paris weather answer still scores 1 under the new rule. If the questions or traces change, import them again with `--traces`.

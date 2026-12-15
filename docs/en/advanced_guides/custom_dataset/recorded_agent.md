# Score a recorded agent run

If you already record agent replies and tool calls with OpenTelemetry, you can score those runs offline. When the scoring rule changes, reuse the same answers without calling the model or tools again.

## Try the two bundled recordings

With EvalScope installed, run the [example script](https://github.com/modelscope/evalscope/blob/main/examples/agent/otel_trace_import.py) from the root of the [EvalScope repository](https://github.com/modelscope/evalscope). It reads two questions and their recordings from the repository.

```bash
python examples/agent/otel_trace_import.py
```

Expect `Num=2`, `Correct=2` and `Score=100%`. For the Paris weather question, the reference answer is `rainy`. The example requires the final reply to contain `rainy` and at least one recorded tool result to equal `rainy`. A complete run that fails this rule scores zero. Missing or ambiguous evidence stops the import before scoring.

The terminal prints the run directory, `outputs/recorded-…`. Open `reports/report.html` in that directory for scores or inspect `predictions/` for the final answer, ordered messages and tool events. Use `agent_trace.trial_id` to find the original trace.

## Prepare the cases and traces

This example covers a single agent that calls tools sequentially, receives successful tool results and returns text. To check whether the agent created a file or updated an order, adapt the scorer to inspect the artifact or external state.

Save the cases in a UTF-8 file named `cases.jsonl`, one per line. Give each case a unique, stable string ID.

```json
{"case_id":"weather-paris","question":"What is the weather in Paris?","answer":"rainy"}
```

Enable message content capture in your application. Record the following fields on the single completed `invoke_agent` span for each case.

| Field | Value |
|---|---|
| `evalscope.sample_id` | The `case_id`, here `weather-paris`. The example uses the `default` subset. |
| `gen_ai.input.messages` | One user message matching `question` exactly. |
| `gen_ai.output.messages` | One assistant message with the text the application returned to the caller. |

Record each tool call in the model output for this run or in an `execute_tool` span. Calls shown only as prompt examples do not count.

- **Call ID and arguments**. If both sources record the call, `tool_call.id` and `gen_ai.tool.call.id` must match. Supply arguments in `tool_call.arguments` or `gen_ai.tool.call.arguments`. If both are present, they must agree.
- **Tool result**. Use `gen_ai.tool.call.result` or a subsequent model input's `tool_call_response.response` with the same call ID.

If you use Collector Contrib, define the file exporter below and add `file/recorded` to your existing `service.pipelines.traces.exporters` list. Make sure the scoring script can read the exported file.

```yaml
exporters:
  file/recorded:
    path: /out/traces.jsonl
    format: json
```

## Run and re-score

Point `--traces` to the export. The script accepts OTLP JSON, Collector JSONL or a directory of tagged `*.otlp.json` files. Repeat this command whenever you change the recordings.

```bash
python examples/agent/otel_trace_import.py --data cases.jsonl --traces /out/traces.jsonl
```

If only the scoring rule changed, keep the original case IDs and questions. Replace `outputs/recorded-…` with the run directory printed by the first command.

```bash
python examples/agent/otel_trace_import.py --data cases.jsonl --rerun-review outputs/recorded-…
```

Re-scoring uses saved predictions and tool results, so the original OTLP file can be moved. If a case lacks a matching prediction or a tool result cannot be traced to its call, import the complete original recordings again.

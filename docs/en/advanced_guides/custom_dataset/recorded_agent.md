# Score a recorded agent run

Use the [custom adapter example](https://github.com/modelscope/evalscope/blob/main/examples/agent/otel_trace_import.py) to score a text QA agent from a completed OpenTelemetry run. The example awards one point when the final reply contains the reference answer and a recorded tool observation equals that answer. A wrong answer scores zero. Missing or ambiguous evidence stops the import before scoring.

## Prepare the cases and traces

Create a UTF-8 JSONL file with one case per line. Give each case a stable string ID.

```json
{"case_id":"weather-paris","question":"What is the weather in Paris?","answer":"rainy"}
```

Enable content capture in the application that runs the agent. On the single completed `invoke_agent` span for this case, record:

- `evalscope.sample_id` equal to the case ID. The example uses the `default` subset.
- `gen_ai.input.messages` with one user message containing the original question, exactly as written in the dataset.
- `gen_ai.output.messages` with one assistant text message containing the reply actually returned to the caller. Set it at the point where the application returns the answer. Later internal model calls can produce other text.

A tool call must appear in this run's model output or an `execute_tool` span. Match the model's `tool_call.id` with the tool span's `gen_ai.tool.call.id`. Either source can record the arguments (`tool_call.arguments` or `gen_ai.tool.call.arguments`). If both provide them, the values must agree. Supply the result in `gen_ai.tool.call.result` or a subsequent model input's `tool_call_response.response` with that ID. Tool calls shown only as prompt examples are excluded from scoring.

The example supports a sequential single-agent conversation with successful tool calls and text replies. Its scorer needs the observations themselves. It cannot grade a sandbox artifact or an external state change.

Configure the Collector Contrib file exporter in your traces pipeline:

```yaml
exporters:
  file/recorded:
    path: /out/traces.jsonl
    format: json
```

## Run and re-score

From the repository root with EvalScope installed:

```bash
python examples/agent/otel_trace_import.py --data cases.jsonl --traces /out/traces.jsonl
```

The script accepts OTLP JSON, Collector JSONL or a directory of tagged `*.otlp.json` files. Running the command without arguments uses the two bundled cases and their SDK recordings. Predictions saved in the run directory contain the final output, ordered messages and tool events. The trace ID is stored in `agent_trace.trial_id`.

For a new recording, run a fresh import. To apply an updated scoring rule to the saved evidence, supply the same cases and the original run directory:

```bash
python examples/agent/otel_trace_import.py --data cases.jsonl --rerun-review outputs/<run>
```

Re-review reads the saved predictions, including tool observations. It requires a matching prediction for every selected case and works after the original OTLP file is moved. Predictions saved without source span IDs for their tool calls require one fresh import from the original recording. To adapt this to another task, implement its evidence checks and scoring rule in the custom adapter.

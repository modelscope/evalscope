# Model and agent evaluation

## Choose the interface

Use `evalscope eval` with `--datasets` (plural). Run `evalscope eval --help` for the installed options.

| Model or service | Configuration |
| --- | --- |
| OpenAI-compatible chat | `--model MODEL --api-url http://127.0.0.1:8000/v1` selects `openai_api` for text generation |
| OpenAI Responses | `--eval-type openai_responses_api` with the service API root |
| Anthropic Messages | `--eval-type anthropic_api` with the provider’s base URL |
| LiteLLM | `--eval-type litellm --model provider/model` |
| Local weights or hub ID | `--eval-type llm_ckpt --model PATH_OR_ID`. Check memory, device and download requirements |
| Pipeline check | `--model mock --eval-type mock_llm`. Dataset loading and scoring can still run |
| Image or speech generation | Select the compatible benchmark and `text2image`, `image_editing` or `text2speech` |

`--model` is the request model name. `--model-id` labels the run in reports. Keep IDs distinct when comparing deployments.

## Select samples and generation settings

```bash
evalscope eval --model qwen3.8-flash --api-url http://127.0.0.1:8000/v1 \
  --datasets gsm8k arc --limit 5 \
  --dataset-args '{"gsm8k":{"few_shot_num":0},"arc":{"subset_list":["ARC-Challenge"]}}' \
  --generation-config '{"temperature":0,"max_tokens":1024,"timeout":120}' \
  --dry-run
```

This selects up to ten items, five from GSM8K and five from ARC-Challenge. Remove `--dry-run` to execute.
For authenticated services, pass `--api-key "$MODEL_API_KEY"` using the environment variable set for that endpoint.

- A positive integer `--limit` caps each subset. A fraction such as `0.1` samples a share of each subset.
  Set `--repeats` for repeated attempts. Record the seed, subset selection and generation settings when comparing runs.
- Set `--eval-batch-size` to control evaluation parallelism. The default depends on the model interface.
- Put timeout and streaming under `--generation-config`. Check finish reasons before treating truncated responses as reasoning failures.
- For local data, use `--dataset-args` keyed by benchmark ID with `local_path` and the format expected by the adapter.
  For non-native suites, choose `--eval-backend OpenCompass`, `VLMEvalKit` or `RAGEval` and pass the backend configuration via `--eval-config`.

## Scoring and diagnosis

Check the benchmark’s scoring policy first. The default `auto` follows the adapter.
For a benchmark requiring a judge, provide a separate judge connection. This example assumes a local service without authentication.

```bash
evalscope eval --model model-A --api-url http://127.0.0.1:8000/v1 \
  --datasets simple_qa --limit 3 \
  --judge '{"strategy":"llm","models":{"model_id":"model-B","api_url":"http://127.0.0.1:8001/v1"}}' \
  --dry-run
```

A judge can use a different endpoint and key. For authenticated judges, construct `TaskConfig.judge` in Python using
an environment variable for `models.api_key`. Check judge repeats and position swaps when estimating cost.
On benchmarks using the judge contract, invalid or failed judge calls can exclude samples from a metric.
Compare each metric’s count with the expected count and inspect the reviews.

`--analysis-report` generates a basic analysis after evaluation. To investigate a completed run, use
[offline diagnosis](SKILL.md#reports-and-diagnosis). Diagnosis does not rescore answers.

## Agents and code execution

Check whether the benchmark already supplies its own tools and environment. For an ordinary benchmark,
`--agent-config` can add a native tool loop or select an external agent CLI.

```bash
evalscope eval --model model-A --api-url http://127.0.0.1:8000/v1 \
  --datasets gsm8k --limit 1 \
  --agent-config '{"mode":"native","tools":["python_exec"],"environment":"docker","max_steps":5}' \
  --dry-run
```

- A native loop needs a model that supports the chosen tool protocol. The example executes generated Python in Docker.
- For an external CLI, set `mode` to `external` and specify the `framework`. Check the CLI installation, permissions,
  bridge protocol and environment in the [Agent Bridge guide](https://evalscope.readthedocs.io/en/latest/user_guides/agent/bridge.html).
- For benchmarks that run generated code during scoring, use the benchmark’s supported sandbox. For example,
  HumanEval accepts `--sandbox '{"enabled":true,"engine":"docker"}'`. Check Docker availability before running.
  Host execution runs model-generated code directly. Some benchmarks require a sandbox or manage their own containers.

## Saved runs and agent traces

| Goal | Action |
| --- | --- |
| Continue an interrupted evaluation | Repeat the original command with `--use-cache "$RUN_DIR"`. Missing predictions can trigger new inference |
| Change the scoring rule | Add `--rerun-review` to `--use-cache "$RUN_DIR"`. Preserve the original run if old reviews are needed |
| Inspect failures without rescoring | Run `evalscope analyze --run-dir "$RUN_DIR" --level facts` |
| Score recorded tool calls | Import the trace with a matching case file and scoring rule |

Cache lookup uses sample IDs. Check the input data, model, prompt, sampling and generation settings before reuse.
For offline rescoring, verify the predictions cover the intended samples. Recomputing reviews can invoke a judge or sandbox.

In a repository checkout, `python examples/agent/otel_trace_import.py` scores two bundled cases without invoking an agent.
For your own recordings, supply `--data cases.jsonl --traces traces.jsonl`. The example checks the reference against
the final answer and a tool result. Adapt that rule to the task. To change only the rule, the **example script** accepts
`--rerun-review "$RUN_DIR"`, whereas the **eval CLI** takes the path on `--use-cache`.
See [Offline agent evaluation](https://evalscope.readthedocs.io/en/latest/advanced_guides/custom_dataset/recorded_agent.html) for the trace and case formats.

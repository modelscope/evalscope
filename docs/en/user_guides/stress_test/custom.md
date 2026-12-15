# Custom Usage

For standard OpenAI Chat Completions endpoints, start with the [load test examples](examples.md). The two standalone scripts below skip the extra connection probe and send one request each. Use the first to adapt an endpoint and the second to read questions from a file. If you already have results, [query slow requests](#custom-result-analysis).

[Install the perf dependencies](quick_start.md). Set `MODEL_NAME` to the served model name and `CHAT_URL` to the full URL ending in `/v1/chat/completions`. Set `API_KEY` if authentication is required. If the service omits token usage, also set `TOKENIZER_PATH` to the matching tokenizer directory or model ID.

## Custom API Requests

Suppose the service requires a unique `request_id` on each request but otherwise accepts OpenAI messages and streams OpenAI responses. Register and use the plugin in the same script to keep the built-in message formatting and token counting.

```python
import os
import uuid

from evalscope.perf.arguments import Arguments
from evalscope.perf.main import run_perf_benchmark
from evalscope.perf.plugin.api.openai_api import OpenaiPlugin
from evalscope.perf.plugin.registry import register_api


@register_api('request_id_chat')
class RequestIdChat(OpenaiPlugin):
    def build_request(self, messages, param=None):
        body = super().build_request(messages, param)
        body['request_id'] = uuid.uuid4().hex
        return body


args = Arguments(
    model=os.environ['MODEL_NAME'],
    url=os.environ['CHAT_URL'],
    api_key=os.getenv('API_KEY'),
    tokenizer_path=os.getenv('TOKENIZER_PATH'),
    number=1,
    no_test_connection=True,
    parallel=1,
    max_tokens=16,
    stream=True,
    api='request_id_chat',
    prompt='What is 2 + 3?',
)
run_perf_benchmark(args)
```

Check the server for the new `request_id`. Verify that the request succeeded and that a nonempty answer has a positive output token count. The plugin reads `usage` when available. Otherwise it joins the streamed `delta.content` chunks and estimates the count with the tokenizer. If your endpoint rejects extra fields, replace `request_id` with a supported field or remove that line.

## Custom Dataset

For plain text with one prompt per line, use `--dataset line_by_line`. For a custom JSONL file with a `question` field, save this example as `questions.jsonl`.

```json
{"question": "What is 2 + 3?"}
```

Run this script in the same directory. Replace `question` with the field name in your records.

```python
import json
import os

from evalscope.perf.arguments import Arguments
from evalscope.perf.main import run_perf_benchmark
from evalscope.perf.plugin.datasets.base import DatasetPluginBase
from evalscope.perf.plugin.registry import register_dataset


@register_dataset('question_jsonl')
class QuestionDataset(DatasetPluginBase):
    def build_messages(self):
        for line in self.dataset_line_by_line(self.query_parameters.dataset_path):
            if line.strip():
                question = json.loads(line)['question']
                yield [{'role': 'user', 'content': question}]


args = Arguments(
    model=os.environ['MODEL_NAME'],
    url=os.environ['CHAT_URL'],
    api_key=os.getenv('API_KEY'),
    tokenizer_path=os.getenv('TOKENIZER_PATH'),
    number=1,
    no_test_connection=True,
    parallel=1,
    max_tokens=16,
    stream=True,
    dataset='question_jsonl',
    dataset_path='questions.jsonl',
)
run_perf_benchmark(args)
```

Confirm that the user message on the server is `What is 2 + 3?` before increasing `number` and `parallel`.

## Custom Result Analysis

Set `PERF_DB` to the path ending in `benchmark_data.db` printed after `Save the data base to`. This query returns the database row number and time to first chunk in seconds for up to ten successful requests, longest wait first.

```python
import os
import sqlite3
from pathlib import Path

db = Path(os.environ['PERF_DB']).resolve()
with sqlite3.connect(db.as_uri() + '?mode=ro', uri=True) as conn:
    for row in conn.execute(
        'SELECT rowid, first_chunk_latency FROM result '
        'WHERE success = 1 ORDER BY first_chunk_latency DESC LIMIT 10'
    ):
        print(row)
```

## Notes

- For fixed fields, try `--extra-args`. For message templates, try `--query-template`.
- For a custom response format, extend `DefaultApiPlugin` and implement `build_request` and `parse_responses`. Return the input and output token counts from the latter. Override `process_request` if the transport also differs.
- If the service uses another field for per-request output limits, override `set_request_max_tokens` to write it.

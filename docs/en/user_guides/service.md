# EvalScope Service Deployment

## Introduction

To submit jobs from a script or CI, start EvalScope on one machine and use HTTP to run jobs, check progress and retrieve reports. To browse existing results, simply open `http://127.0.0.1:9000` after starting the service.

## Features

- [Model evaluation](../get_started/parameters.md) uses `POST /api/v1/eval/invoke` to measure answer quality on selected datasets.
- [Performance testing](./stress_test/parameters.md) uses `POST /api/v1/perf/invoke` to measure latency and throughput.

## Environment Setup

(full-installation-recommended)=
### Install the service package

Install the service components on the machine running EvalScope.

```bash
pip install -U 'evalscope[service]'
```

### Development Environment Installation

For development, use `pip install -e '.[service]'` from the repository root instead.

## Starting the Service

### Command Line Launch

Bind to loopback for a local trial. The default `evalscope service` listens on `0.0.0.0:9000`. Restrict access to trusted clients when deploying remotely.

```bash
evalscope service --host 127.0.0.1 --port 9000
```

Deletion of saved evaluation and performance results is disabled by default. On a trusted deployment, pass
`--allow-result-deletion` to enable deletion for every client that can reach the service.

### Python Code Launch

Alternatively, start the same service from Python. Use only one launch method.

```python
from evalscope.service import run_service

run_service(host='127.0.0.1', port=9000, debug=False)
```

For a trusted deployment, `allow_result_deletion=True` enables the same deletion controls.

## API Endpoints

### 1. Health Check

Run this command in a second terminal. A `status` of `ok` indicates that EvalScope is running. You still need a separate model service.

```bash
curl -sS http://127.0.0.1:9000/health
```

## Usage Examples

These examples assume an OpenAI-compatible service on port `8000` of the EvalScope host, serving `my-model` without authentication. Replace the address and model name with your own. For authenticated endpoints, include the model service’s `api_key` in the JSON body.

Supply a new `EvalScope-Task-Id` request header for each submission. Keep this ID to check progress and retrieve reports. Both endpoints wait for the job to finish before replying, so allow a long enough client timeout.

(testing-evaluation-endpoint-with-curl)=
### 2. Model Evaluation

Use the service base URL for `api_url`. Start with one GSM8K question to check that the model responds and scoring completes.

EvalScope omits `temperature` by default, so the model API uses its own sampling temperature. To specify a value, set `generation_config.temperature` in the request body.

```bash
eval_id="eval-$(date +%s)"
curl -sS http://127.0.0.1:9000/api/v1/eval/invoke \
  -H "EvalScope-Task-Id: $eval_id" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "my-model",
    "api_url": "http://127.0.0.1:8000/v1",
    "api_key": "EMPTY",
    "datasets": ["gsm8k"],
    "limit": 1
  }'
```

Check that `task_id` matches `$eval_id` and `status` is `completed`. Read `result` for structured data or `table` for a summary. Check the sample count and metric, then download the HTML report in the same terminal.

```bash
curl -fSs "http://127.0.0.1:9000/api/v1/eval/report?task_id=$eval_id" -o evaluation.html
```

(testing-performance-endpoint-with-curl)=
### 3. Performance Testing

For this test, `url` includes the full `/v1/chat/completions` path. Start with two requests at concurrency one before increasing the load. A connection check may send an additional request.

```bash
perf_id="perf-$(date +%s)"
curl -sS http://127.0.0.1:9000/api/v1/perf/invoke \
  -H "EvalScope-Task-Id: $perf_id" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "my-model",
    "url": "http://127.0.0.1:8000/v1/chat/completions",
    "api": "openai",
    "api_key": "EMPTY",
    "number": 2,
    "parallel": 1,
    "max_tokens": 64
  }'
```

Once `status` is `completed`, check successful requests in `table` before reading latency and throughput. Two requests only verify the setup. Use the performance task ID for the detailed report.

```bash
curl -fSs "http://127.0.0.1:9000/api/v1/perf/report?task_id=$perf_id" -o performance.html
```

### View the performance report

Open the downloaded `performance.html` in a browser. If the report is empty, check that the task completed and the ID used for the download belongs to this run.

### Using Python requests

Check both HTTP and job status when integrating with an automated workflow.

```python
from uuid import uuid4

import requests

task_id = uuid4().hex
response = requests.post(
    'http://127.0.0.1:9000/api/v1/eval/invoke',
    headers={'EvalScope-Task-Id': task_id},
    json={
        'model': 'my-model',
        'api_url': 'http://127.0.0.1:8000/v1',
        'api_key': 'EMPTY',
        'datasets': ['gsm8k'],
        'limit': 1,
    },
    timeout=600,
)
response.raise_for_status()
job = response.json()
if job['status'] != 'completed':
    raise RuntimeError(job)
print(job['task_id'], job['table'])
```

## Important Notes

While a task runs, request `GET /api/v1/eval/progress?task_id=<id>` or `GET /api/v1/perf/progress?task_id=<id>` from a second terminal. Replace `progress` with `log` to read the log. If the client times out, check the original task before resubmitting.

## Error Codes

- `400` usually indicates a missing task ID, incomplete payload or invalid endpoint. Read `error` in the response.
- `404` may indicate an incorrect path or a report that is not yet available. Submission paths end in `/invoke`.
- `500` means execution failed. Check the log for that task ID.
- Always inspect `status`, even for HTTP 200. A cancelled task returns `stopped`.

## Example Scenarios

(scenario-1-quick-evaluation-of-qwen-model)=
### Check one model

Replace `model` and `api_url` in the evaluation example and keep `limit` at 1. Open the report and verify the model name and a single scored example in the GSM8K `main` subset.

(scenario-2-stress-testing-locally-deployed-model)=
### Compare concurrency settings on a local service

Use `number` for the measured request count and `parallel` for concurrency. Keep input and output lengths consistent and use a different task ID for each run.

(scenario-3-multi-dataset-evaluation)=
### Evaluate multiple datasets

Add names to `datasets`, for example `["gsm8k", "iquiz"]`. The `limit` applies per subset, so more datasets or subsets may increase model calls.

# NL2RepoBench


## Overview

[NL2RepoBench](https://github.com/multimodal-art-projection/NL2RepoBench) evaluates whether coding agents can
build a Python repository from a natural-language specification and an empty project directory.

## Task Description

- **Task Type**: Repository generation with a native Bash agent
- **Input**: An upstream project specification in `start.md`
- **Output**: The completed Python source tree
- **Domain**: Python libraries

## Key Features

- The ModelScope index contains all 104 upstream tasks. Each repository is a named subset with its own prediction
  cache and uses the same adapter with its pinned test configuration.
- The agent reads the specification from the pinned upstream Git revision. Hidden tests run in a separate sandbox.

## Evaluation Notes

- `test_pass_rate` divides the number of passed hidden tests by the expected test count for the repository.
  `resolved` requires all expected tests to pass. The grader stages the submitted workspace, preserves the
  image's packaging configuration and hidden tests, and runs the task's official setup and pytest commands.
  Model-generated test files and pytest configuration are excluded from grading.
- Collection errors are reported separately from individual test failures. Empty submissions and submissions
  that reach the pytest time limit score zero. Missing upstream test assets and failures to start the grader
  or retrieve its report leave the score unavailable.
- Grading containers run offline. The grader supplements selected pinned images with checksum-verified
  dependency wheels. The task's setup commands run before testing, and setup failures are reported
  separately from test outcomes.
- The grading image protects hidden test sources and leaves required test resources writable. The grader
  counts outcomes from the unprivileged pytest runner and checks them against its exit status. It requires
  the target project to be imported from the submitted workspace.
- Install `evalscope[sandbox]`, enable the E2B sandbox engine, and set `extra_params.grader_template` to a template
  with a running x86-64 Docker daemon. It can pull the pinned image from GHCR or use a preloaded copy with the same
  Docker image ID. A template built with 25,600 MiB of free disk was verified to pull and run the
  `pytorch-grad-cam` image. The inference environment uses the provider's `base` template by default and runs offline.
- The pinned `pytz` image is missing `test_zdump.py`, so the grader reports an unavailable score.
  The `pyautogui` keyboard tests require a focused terminal inside the display server. The grader reports an
  unavailable score when the test suite tries to read from a terminal that the sandbox runner cannot provide.
- Set shared `sandbox_timeout` and `env_vars` in `sandbox.default_config`. Set CPU, memory and disk when building
  the E2B templates. The coding environment accepts `interpreter` and `expected_duration` in
  `agent_config.environment_extra`; use `agent_config.command_timeout` for the Bash tool's default timeout.


## Properties

| Property | Value |
|----------|-------|
| **Benchmark Name** | `nl2repobench` |
| **Dataset ID** | [evalscope/NL2RepoBench-Index](https://modelscope.cn/datasets/evalscope/NL2RepoBench-Index/summary) |
| **Paper** | [Paper](https://proceedings.mlr.press/v306/ding26j.html) |
| **Tags** | `Agent`, `Coding` |
| **Metrics** | `test_pass_rate`, `resolved` |
| **Default Shots** | 0-shot |
| **Evaluation Split** | `test` |


## Data Statistics

| Metric | Value |
|--------|-------|
| Total Samples | 104 |
| Prompt Length (Mean) | 273.56 chars |
| Prompt Length (Min/Max) | 267 / 286 chars |

**Per-Subset Statistics:**

| Subset | Samples | Prompt Mean | Prompt Min | Prompt Max |
|--------|---------|-------------|------------|------------|
| `aiofiles` | 1 | 272 | 272 | 272 |
| `arguably` | 1 | 272 | 272 | 272 |
| `arxiv-mcp-server` | 1 | 280 | 280 | 280 |
| `asteval` | 1 | 271 | 271 | 271 |
| `autojump` | 1 | 272 | 272 | 272 |
| `autopep8` | 1 | 272 | 272 | 272 |
| `autorccar` | 1 | 273 | 273 | 273 |
| `binaryalert` | 1 | 275 | 275 | 275 |
| `bleach` | 1 | 270 | 270 | 270 |
| `boltons` | 1 | 271 | 271 | 271 |
| `boto` | 1 | 268 | 268 | 268 |
| `box` | 1 | 267 | 267 | 267 |
| `cachier` | 1 | 271 | 271 | 271 |
| `cerberus` | 1 | 272 | 272 | 272 |
| `cherry` | 1 | 270 | 270 | 270 |
| `cookiecutter` | 1 | 276 | 276 | 276 |
| `coverage_shield` | 1 | 279 | 279 | 279 |
| `databases` | 1 | 273 | 273 | 273 |
| `dbutils` | 1 | 271 | 271 | 271 |
| `decouple` | 1 | 272 | 272 | 272 |
| `deepdiff` | 1 | 272 | 272 | 272 |
| `deslib` | 1 | 270 | 270 | 270 |
| `dictdatabase` | 1 | 276 | 276 | 276 |
| `docopt-ng` | 1 | 273 | 273 | 273 |
| `emoji` | 1 | 269 | 269 | 269 |
| `fastapi-users` | 1 | 277 | 277 | 277 |
| `flask-restful` | 1 | 277 | 277 | 277 |
| `flasky` | 1 | 270 | 270 | 270 |
| `freezegun` | 1 | 273 | 273 | 273 |
| `frontmatter` | 1 | 275 | 275 | 275 |
| `ftfy` | 1 | 268 | 268 | 268 |
| `funcy` | 1 | 269 | 269 | 269 |
| `fuzzywuzzy` | 1 | 274 | 274 | 274 |
| `gitingest` | 1 | 273 | 273 | 273 |
| `google-images-download` | 1 | 286 | 286 | 286 |
| `graphneuralnetwork` | 1 | 282 | 282 | 282 |
| `humanize` | 1 | 272 | 272 | 272 |
| `icecream` | 1 | 272 | 272 | 272 |
| `ipytest` | 1 | 271 | 271 | 271 |
| `jinja` | 1 | 269 | 269 | 269 |
| `jsonlines` | 1 | 273 | 273 | 273 |
| `justext` | 1 | 271 | 271 | 271 |
| `markdownify` | 1 | 275 | 275 | 275 |
| `markupsafe` | 1 | 274 | 274 | 274 |
| `math-verify` | 1 | 275 | 275 | 275 |
| `mechanicalsoup` | 1 | 278 | 278 | 278 |
| `mootdx` | 1 | 270 | 270 | 270 |
| `more-itertools` | 1 | 278 | 278 | 278 |
| `paillier` | 1 | 272 | 272 | 272 |
| `pandarallel` | 1 | 275 | 275 | 275 |
| `parse` | 1 | 269 | 269 | 269 |
| `pathlib2` | 1 | 272 | 272 | 272 |
| `pdfplumber-stable` | 1 | 281 | 281 | 281 |
| `plac` | 1 | 268 | 268 | 268 |
| `pss` | 1 | 267 | 267 | 267 |
| `pyautogui` | 1 | 273 | 273 | 273 |
| `pyjwt` | 1 | 269 | 269 | 269 |
| `pylama` | 1 | 270 | 270 | 270 |
| `pyperclip` | 1 | 273 | 273 | 273 |
| `pypinyin` | 1 | 272 | 272 | 272 |
| `pyquery` | 1 | 271 | 271 | 271 |
| `pysondb-v2` | 1 | 274 | 274 | 274 |
| `pytest-cov` | 1 | 274 | 274 | 274 |
| `pytestify` | 1 | 273 | 273 | 273 |
| `python-dotenv` | 1 | 277 | 277 | 277 |
| `python-fsutil` | 1 | 277 | 277 | 277 |
| `python-jose` | 1 | 275 | 275 | 275 |
| `python-pathspec` | 1 | 279 | 279 | 279 |
| `python-patterns` | 1 | 279 | 279 | 279 |
| `python-pytest-cases` | 1 | 283 | 283 | 283 |
| `python-slugify` | 1 | 278 | 278 | 278 |
| `pythonprojecttemplate` | 1 | 285 | 285 | 285 |
| `pytorch-grad-cam` | 1 | 280 | 280 | 280 |
| `pytz` | 1 | 268 | 268 | 268 |
| `records` | 1 | 271 | 271 | 271 |
| `requests-html` | 1 | 277 | 277 | 277 |
| `retrying` | 1 | 272 | 272 | 272 |
| `rich-click` | 1 | 274 | 274 | 274 |
| `schedule-master` | 1 | 279 | 279 | 279 |
| `schema` | 1 | 270 | 270 | 270 |
| `six` | 1 | 267 | 267 | 267 |
| `sklearn` | 1 | 271 | 271 | 271 |
| `sortedcontainers` | 1 | 280 | 280 | 280 |
| `sqlparse` | 1 | 272 | 272 | 272 |
| `stable-baselines3` | 1 | 281 | 281 | 281 |
| `stamina` | 1 | 271 | 271 | 271 |
| `structlog` | 1 | 273 | 273 | 273 |
| `synthetic` | 1 | 273 | 273 | 273 |
| `tablib` | 1 | 270 | 270 | 270 |
| `tenacity` | 1 | 272 | 272 | 272 |
| `tinydb` | 1 | 270 | 270 | 270 |
| `tqdm` | 1 | 268 | 268 | 268 |
| `trimming` | 1 | 272 | 272 | 272 |
| `tsfresh` | 1 | 271 | 271 | 271 |
| `typing_extensions` | 1 | 281 | 281 | 281 |
| `uiautomator` | 1 | 275 | 275 | 275 |
| `unidecode` | 1 | 273 | 273 | 273 |
| `unittest-parametrize` | 1 | 284 | 284 | 284 |
| `verifiers` | 1 | 273 | 273 | 273 |
| `voluptuous` | 1 | 274 | 274 | 274 |
| `wifiphisher` | 1 | 275 | 275 | 275 |
| `wsgidav` | 1 | 271 | 271 | 271 |
| `xlrd` | 1 | 268 | 268 | 268 |
| `ydata-profiling` | 1 | 279 | 279 | 279 |

## Sample Example

**Subset**: `aiofiles`

```json
{
  "input": [
    {
      "id": "003305e6",
      "content": "Implement the complete Python project described in start.md in the current working directory. Read start.md with Bash and follow the repository layout described there for aiofiles. The coding sandbox is offline. End with a final response once your implementation is ready."
    }
  ],
  "target": "",
  "id": 0,
  "group_id": 0,
  "tools": [
    {
      "name": "bash",
      "description": "Execute a bash command inside the sandbox environment. Returns the combined stdout / stderr output of the command.",
      "parameters": {
        "properties": {
          "command": {
            "type": "string",
            "description": "The bash command to execute."
          },
          "timeout": {
            "type": "number",
            "description": "Maximum execution time in seconds (default: 60).",
            "default": 60
          }
        },
        "required": [
          "command"
        ]
      }
    }
  ],
  "subset_key": "aiofiles",
  "metadata": {
    "instance_id": "aiofiles"
  }
}
```

## Prompt Template

**Prompt Template:**
```text
{question}
```

## Extra Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `instance_id` | `str` | `None` | Legacy alias for selecting one subset. |
| `agent_template` | `str` | `base` | Clean E2B Python agent template. |
| `grader_template` | `str` | `None` | E2B template with a running Docker daemon. |
| `grader_timeout` | `int` | `600` | Time limit in seconds for the hidden pytest run and for pulling the image. |

## Usage

Set `E2B_API_KEY` and `DASHSCOPE_API_KEY` in the environment to run these examples on official E2B.
Use `dataset_args.nl2repobench.subset_list` to select repositories by name. The limit applies per subset.
Select a few subsets for a smoke test, or omit the selection to evaluate all 104 repositories.

### Using CLI

```bash
evalscope eval \
    --model qwen3.8-flash \
    --api-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
    --api-key "$DASHSCOPE_API_KEY" \
    --datasets nl2repobench \
    --sandbox '{"enabled":true,"engine":"e2b"}' \
    --dataset-args '{"nl2repobench":{"subset_list":["aiofiles"],"extra_params":{"grader_template":"e2b-with-docker"}}}' \
    --agent-config '{"mode":"native","max_steps":25}' \
    --generation-config '{"temperature":0.0,"max_tokens":6144,"extra_body":{"enable_thinking":false}}' \
    --limit 1
```

### Using Python

```python
import os

from evalscope import TaskConfig, run_task

run_task(TaskConfig(
    model='qwen3.8-flash',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    datasets=['nl2repobench'],
    sandbox={'enabled': True, 'engine': 'e2b'},
    dataset_args={'nl2repobench': {'subset_list': ['aiofiles'], 'extra_params': {'grader_template': 'e2b-with-docker'}}},
    agent_config={'mode': 'native', 'max_steps': 25},
    generation_config={'temperature': 0.0, 'max_tokens': 6144, 'extra_body': {'enable_thinking': False}},
    limit=1,
))
```

# τ³-bench

## Introduction

[τ³-bench](https://github.com/sierra-research/tau2-bench/tree/v1.0.0) adds banking knowledge retrieval to the three customer service domains in [τ²-bench](tau2_bench.md). Try different retrieval methods to see how access to policies and procedures affects the agent’s ability to resolve requests. This example evaluates text conversations only.

Supported Evaluation Domains:
- airline: Airline customer service
- retail: Retail customer service
- telecom: Telecom customer service
- banking_knowledge: Banking customer service backed by 698 policy/procedure documents (RAG)

## Installation

Use a separate Python 3.12 or 3.13 environment. τ² and τ³ both use the package name `tau2`, so installing one replaces the other. Banking retrieval requires the `knowledge` extra. Version 1.0.0 also imports speech modules for text conversations. On macOS, run `brew install portaudio` before installing the dependencies below.

```bash
pip install evalscope
pip install "tau2[knowledge] @ git+https://github.com/sierra-research/tau2-bench@v1.0.0"
pip install pyaudio elevenlabs deepgram-sdk websockets jiwer pydub aiohttp scipy
```

```{important}
- The dataset is automatically pulled from ModelScope (Dataset ID: `evalscope/tau3-bench-data`), and TAU2_DATA_DIR is configured for you.
- Only supports evaluating the agent under test through OpenAI-compatible API services.
```

## Usage

Set the `DASHSCOPE_API_KEY` environment variable. This example uses `qwen-plus` for both the agent under test (`model`) and the simulated user (`extra_params.user_model`). Each task can span multiple turns, and both roles may incur API charges.

`limit=5` applies to each domain separately. With 4 domains selected, the example evaluates up to 20 tasks. To try a single task, set `subset_list` to `['airline']` and `limit=1`.

```python
import os
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    model='qwen-plus',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    eval_type='openai_api',

    datasets=['tau3_bench'],
    dataset_args={
        'tau3_bench': {
            'subset_list': ['airline', 'retail', 'telecom', 'banking_knowledge'],
            'extra_params': {
                'user_model': 'qwen-plus',
                'api_key': os.environ['DASHSCOPE_API_KEY'],
                'api_base': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
                'generation_config': {
                    'temperature': 0.7,
                },
                'max_steps': 100,
                # banking_knowledge only; other domains ignore these:
                'retrieval_config': 'bm25',
                'retrieval_config_kwargs': {},
            }
        }
    },

    eval_batch_size=5,
    limit=5,
    generation_config={'temperature': 0.6},
)

run_task(task_cfg)
```

## Maximum Steps

`max_steps` limits the number of Tau2 agent/simulation steps for each task and is forwarded to `tau2.run.run_task(max_steps=...)`. It defaults to `100` for all domains. Increasing it can improve completion opportunities for longer tasks, but also increases evaluation time and model-call cost.

## Retrieval Configs (banking_knowledge)

The `retrieval_config` extra param controls how the agent accesses the 698-document knowledge base. It is forwarded verbatim to `tau2.run.run_task(retrieval_config=...)`.

| Config | Tools given to agent | Extra requirements |
|--------|----------------------|--------------------|
| `no_knowledge` | none | none (offline) |
| `full_kb` | none (whole KB stuffed into prompt) | none |
| `golden_retrieval` | none (gold-labeled docs in prompt) | none |
| `grep_only` | `grep` | none |
| `bm25` *(default)* | `KB_search` (BM25 sparse retrieval) | `rank-bm25` (in `[knowledge]` extra) |
| `openai_embeddings` | `KB_search` (dense, OpenAI) | `OPENAI_API_KEY` |
| `qwen_embeddings` | `KB_search` (dense, OpenRouter/Qwen) | `OPENROUTER_API_KEY` |
| `*_reranker` | adds LLM reranker | also `OPENAI_API_KEY` |
| `*_grep` | adds `grep` tool | inherits base config |
| `terminal_use` / `terminal_use_write` | sandboxed `shell` | npm `@anthropic-ai/sandbox-runtime` + ripgrep (and on Linux: bwrap, socat) |
| `alltools` / `alltools-qwen` | BM25 + dense + shell | combination of above |

See the upstream README for the full matrix: https://github.com/sierra-research/tau2-bench/blob/v1.0.0/src/tau2/knowledge/README.md

## Tips

- If using gpt-4.1 as the user simulator, set:
  - `extra_params.user_model='gpt-4.1-2025-04-14'`
  - `extra_params.api_base='https://api.openai.com/v1'`
  - `extra_params.api_key=<OPENAI_API_KEY>`
- For airline/retail/telecom-only runs, drop `banking_knowledge` from `subset_list` to avoid pulling in retrieval dependencies.

## Evaluation Process

1. Task initialization with domain tools and policies
2. User simulation generates natural requests
3. Agent under test produces tool-augmented responses
4. Multi-turn loop until completion or failure
5. EvalScope uses the reward from the task environment to score the attempt.

## Metric Description

**Pass^1** estimates the probability of completing a task in one attempt. An attempt can span multiple turns. With one attempt per task, Pass^1 is the fraction of scored tasks that succeeded.

With `repeats=3`, EvalScope calculates the success rate for each task and averages those rates across tasks. For example, if the first attempt fails and the next two succeed, that task contributes 2/3 to Pass^1.

**Pass^k** estimates the probability that all k attempts at the same task succeed. In the example above, Pass^3 is 0. Pass@k measures the probability of at least one success in k attempts. For the same example, Pass@3 is 1.

# BFCL-v4

## Introduction

BFCL-v4 tests whether a model selects the right functions and arguments and uses search and memory across turns. Start with one Python function call to check that your endpoint returns valid tool calls.

[Web Search blog](https://gorilla.cs.berkeley.edu/blogs/15_bfcl_v4_web_search.html) · [Memory blog](https://gorilla.cs.berkeley.edu/blogs/16_bfcl_v4_memory.html)

## Installing Dependencies

```bash
pip install 'evalscope[bfcl]'
```

Evaluation version `v1.2` uses `bfcl-eval==2026.3.23`. Use a fresh output directory when upgrading from an earlier evaluation version. When installing from a source checkout, run `pip install -e '.[bfcl]'` to pick up the updated dependency. On a shared machine, set `BFCL_PROJECT_ROOT` to a directory writable only by your account for the upstream package's file locks.

## Usage

Set `DASHSCOPE_API_KEY` for the DashScope example below. For a local model, start an OpenAI-compatible API service and replace the model name, URL and key. This one-question run needs neither SerpAPI nor an embedding model.

```python
import os
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    model='qwen3.8-flash',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    datasets=['bfcl_v4'],
    dataset_args={
        'bfcl_v4': {
            'subset_list': ['simple_python'],
            'extra_params': {'is_fc_model': True, 'underscore_to_dot': True},
        }
    },
    generation_config={'temperature': 0, 'timeout': 60, 'extra_body': {'enable_thinking': False}},
    eval_batch_size=1,
    limit=1,
)
run_task(task_cfg=task_cfg)
```

Check the accuracy for `simple_python`. A score of 1 means this call passed. For a score of 0, check the error details in `outputs/<timestamp>/reviews/`. Keep `underscore_to_dot=True` if the service rejects dots in function names. Use `is_fc_model=False` for text-only models that need a prompt to generate calls.

### Choosing more subsets

The limit applies to each subset. To try basic and parallel calls, use `subset_list=['simple_python', 'parallel']`. The following list covers all 22 subsets.


```text
SUBSET_LIST = [
    # Non-Live Function Calling
    'simple_python',
    'simple_java',
    'simple_javascript',
    'multiple',
    'parallel',
    'parallel_multiple',
    # Live Function Calling
    'live_simple',
    'live_multiple',
    'live_parallel',
    'live_parallel_multiple',
    # Relevance
    'irrelevance',
    'live_irrelevance',
    'live_relevance', # not counted in final score
    # Multi Turn
    'multi_turn_base',
    'multi_turn_miss_func',
    'multi_turn_miss_param',
    'multi_turn_long_context',
    # Web Search
    'web_search_base',
    'web_search_no_snippet',
    # Memory
    'memory_kv',
    'memory_vector',
    'memory_rec_sum'
]
```

![bfcl_v4](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/third_party/bfcl_v4.jpg)

Remove `subset_list` and `limit` for a full evaluation. Check these requirements before starting.

- Web Search tasks require a valid `SERPAPI_API_KEY` with available [SerpAPI](https://serpapi.com/dashboard) credits. To evaluate without a key, explicitly omit `web_search_base` and `web_search_no_snippet` from `subset_list`. Both subsets are included by default, and score zero without a key.
- Memory tasks first populate the memory for the scenarios required by the selected samples. If a snapshot is empty, look for failed memory-write calls and check that the endpoint returns structured tool calls in FC mode.
- `memory_vector` downloads its embedding model from Hugging Face Hub on first use.

`Overall Score = (Agentic × 40%) + (Multi-Turn × 30%) + (Live × 10%) + (Non-Live × 10%) + (Hallucination × 10%)`

`live_relevance` is excluded from the final score. Report subset names and sample counts for partial runs and keep them separate from full scores. To resume the same evaluation version, set `use_cache` to the previous output directory.

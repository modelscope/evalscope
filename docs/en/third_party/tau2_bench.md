# τ²-bench

## Introduction

[τ²-bench](https://github.com/sierra-research/tau2-bench/tree/v0.2.0) adds telecom troubleshooting to the airline and retail tasks in [τ-bench](tau_bench.md). The agent must identify the customer's needs over multiple turns and use tools to complete the task under the domain's rules.

This guide uses `tau2` v0.2.0. To evaluate knowledge retrieval in banking, follow the [τ³-bench guide](tau3_bench.md) and install `tau2` v1.0.0 in a separate Python environment to avoid replacing v0.2.0.

Supported Evaluation Domains:
- airline: Airline customer service
- retail: Retail customer service
- telecom: Telecom customer service (newly added, including network/plan/billing/troubleshooting, etc.)

## Installation

```bash
pip install evalscope
# Install tau2-bench
pip install "git+https://github.com/sierra-research/tau2-bench@v0.2.0"
```

```{important}
- The dataset is automatically pulled from ModelScope by evalscope (Dataset ID: evalscope/tau2-bench-data), and TAU2_DATA_DIR is automatically configured.
- Only supports evaluating the tested model through API services (it is recommended to expose local models as services using frameworks like vLLM first).
```

## Usage

Set the `DASHSCOPE_API_KEY` environment variable. This example uses `qwen-plus` for both the agent under test (`model`) and the simulated user (`extra_params.user_model`). Each task can span multiple turns, and both roles may incur API charges.

`limit=5` applies to each domain separately. With 3 domains selected, the example evaluates up to 15 tasks. To try a single task, set `subset_list` to `['airline']` and `limit=1`.

```python
import os
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    # Agent Model under test
    model='qwen-plus',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    eval_type='openai_api',  # Evaluate using OpenAI-compatible service

    datasets=['tau2_bench'],
    dataset_args={
        'tau2_bench': {
            'subset_list': ['airline', 'retail', 'telecom'],  # Supports three domains
            'extra_params': {
                # User Model for simulating user behavior and driving conversation environment
                'user_model': 'qwen-plus',
                'api_key': os.environ['DASHSCOPE_API_KEY'],
                'api_base': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
                'generation_config': {
                    'temperature': 0.7,
                }
            }
        }
    },

    eval_batch_size=5,  # Evaluation concurrency size
    limit=5,
    generation_config={
        'temperature': 0.6,
    },
)

run_task(task_cfg)
```

Tips:
- If using gpt-4.1-2025-04-14 as the user simulation model, please configure:
  - `extra_params.user_model='gpt-4.1-2025-04-14'`
  - `extra_params.api_base='https://api.openai.com/v1'`
  - `extra_params.api_key=os.environ['OPENAI_API_KEY']`

## Evaluation Process

1) Task Initialization: Provide the agent with domain API tools and policy guidelines
2) User Simulation: User model generates natural requests according to scenarios
3) Agent Response: Tested model generates responses based on tools and policies
4) Multi-turn Interaction: Continuous conversation until task completion or failure
5) Result Evaluation: The task environment returns a reward for the outcome

## Evaluation Dimensions

- Whether user goals are achieved (task completion rate)
- Whether necessary API tools are correctly invoked
- Whether business policies and constraints are followed

## Domain Characteristics

- Airline
  - Tools: Flight query, rebooking, seating, refund/change, etc.
  - Typical Tasks: Rebooking, seat upgrade, baggage issue handling
- Retail
  - Tools: Product/order/inventory/payment, etc.
  - Typical Tasks: Product recommendation, order tracking, return/exchange handling
- Telecom (Newly Added)
  - Tools: Network diagnosis, plan changes, service suspension/restoration, trouble tickets, etc.
  - Typical Tasks: Network connectivity issues, billing disputes, plan upgrades and troubleshooting

## Example Results

Suppose every task runs once and receives a score. The success counts below are illustrative.

| Subset | Scored tasks (Num) | Successful tasks | Pass^1 |
| --- | ---: | ---: | ---: |
| airline | 5 | 2 | 40% |
| retail | 5 | 3 | 60% |
| telecom | 5 | 4 | 80% |
| OVERALL | 15 | 9 | 60% |

## Metric Description

**Pass^1** estimates the probability of completing a task in one attempt. An attempt can span multiple turns. With one attempt per task, Pass^1 is the fraction of scored tasks that succeeded.

With `repeats=3`, EvalScope calculates the success rate for each task and averages those rates across tasks. For example, if the first attempt fails and the next two succeed, that task contributes 2/3 to Pass^1.

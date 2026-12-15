# τ-bench

## Introduction

[τ-bench](https://github.com/sierra-research/tau-bench) tests whether an agent can complete a customer service request while following business rules. For example, to change a flight, the agent may need to clarify the request, look up flights and update the reservation. A second model plays the customer and responds to the agent over multiple turns.

Supported evaluation domains:
- `airline`: Airline customer service scenarios
- `retail`: Retail customer service scenarios

## Dependency Installation

Before running the evaluation, install the following dependencies:

```bash
pip install evalscope  # Install evalscope
pip install git+https://github.com/sierra-research/tau-bench  # Install tau-bench
```

## Usage

The agent needs an OpenAI-compatible API. To evaluate a local model, serve it first with a tool such as vLLM.

Set the `DASHSCOPE_API_KEY` environment variable. This example uses `qwen-plus` for both the agent under test (`model`) and the simulated user (`extra_params.user_model`). Each task can span multiple turns, and both roles may incur API charges.

`limit=5` applies to each domain separately. With 2 domains selected, the example evaluates up to 10 tasks. To try a single task, set `subset_list` to `['airline']` and `limit=1`.

```python
import os
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    model='qwen-plus',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    eval_type='openai_api',  # Use API model service
    datasets=['tau_bench'],
    dataset_args={
        'tau_bench': {
            'subset_list': ['airline', 'retail'],  # Select evaluation domains
            'extra_params': {
                'user_model': 'qwen-plus',  # User simulation model
                'api_key': os.environ['DASHSCOPE_API_KEY'],
                'api_base': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
                'generation_config': {
                    'temperature': 0.7,
                    'max_tokens': 1024
                }
            }
        }
    },
    eval_batch_size=5,
    limit=5,
    generation_config={
        'temperature': 0.6,
        'max_tokens': 4096,
    },
)

run_task(task_cfg=task_cfg)
```

## Evaluation Methodology

### Dialogue Process

The evaluation process of τ-bench includes the following key steps:

1. **Task Initialization**: The system provides the agent with domain-specific API toolsets and strategic guidance.
2. **User Simulation**: The user simulator generates natural user requests based on predefined scenarios.
3. **Agent Response**: The tested agent model generates responses based on tools and strategies.
4. **Multi-turn Interaction**: The user and agent engage in multi-turn dialogues until the task is completed or fails.
5. **Result Evaluation**: The task environment returns a reward for the outcome.

### Evaluation Dimensions

- Whether the agent successfully completes the core task of the user request.
- Whether the necessary API tools are used correctly.

### Domain Characteristics

#### Airline Scenario
- **API Tools**: Flight inquiry, booking modification, seat selection, ticket changes, etc.
- **Strategy Requirements**: Fee transparency, customer prioritization, adherence to safety regulations.
- **Typical Tasks**: Flight rescheduling, seat upgrades, baggage issue handling.

#### Retail Scenario
- **API Tools**: Product inquiry, order management, inventory check, payment processing, etc.
- **Strategy Requirements**: Price accuracy, real-time inventory, customer satisfaction.
- **Typical Tasks**: Product recommendations, order tracking, return and exchange processing.

## Result Analysis

### Output Example

Suppose every task runs once and receives a score. The success counts below are illustrative.

| Subset | Scored tasks (Num) | Successful tasks | Pass^1 |
| --- | ---: | ---: | ---: |
| airline | 5 | 2 | 40% |
| retail | 5 | 3 | 60% |
| OVERALL | 10 | 5 | 50% |

### Performance Analysis Metrics

**Pass^1** estimates the probability of completing a task in one attempt. An attempt can span multiple turns. With one attempt per task, Pass^1 is the fraction of scored tasks that succeeded.

With `repeats=3`, EvalScope calculates the success rate for each task and averages those rates across tasks. For example, if the first attempt fails and the next two succeed, that task contributes 2/3 to Pass^1.

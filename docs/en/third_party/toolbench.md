# ToolBench

## Description

What if the model chooses the weather tool but sends the wrong city? `ToolBench-Static`, the static version of [ToolBench](https://arxiv.org/pdf/2307.16789), tests the next step given a conversation and available tools. It compares the proposed action or answer with a reference step without contacting live tool services.

The in-domain and out-of-domain splits reflect which tools appeared in the original training split. They do not establish which tools your model saw during training.

For more details, please refer to: [Small LLMs Are Weak Tool Learners: A Multi-LLM Agent](https://arxiv.org/abs/2401.07324)

## Dataset

Dataset [link](https://modelscope.cn/datasets/AI-ModelScope/ToolBench-Static/summary)

- Dataset Statistics:
  - In-domain count: 1588
  - Out-of-domain count: 781

## Usage

Install `evalscope` and a version of PyTorch compatible with your device. The example loads Qwen weights locally, so allow space for the model download. A limit of five per split gives up to ten examples in total.

```python
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    model='Qwen/Qwen3-1.7B',
    datasets=['tool_bench'],
    limit=5,
    eval_batch_size=5,
    generation_config={
        'max_tokens': 1000,  # Maximum number of tokens to generate, set to a large value to avoid truncation
        'temperature': 0.7,      # Sampling temperature (recommended value by qwen)
        'top_p': 0.8,            # Top-p sampling (recommended value by qwen)
        'top_k': 20,             # Top-k sampling (recommended value by qwen)
        'extra_body': {'enable_thinking': False},
    }
)

run_task(task_cfg=task_cfg)
```

## Results and Metrics

Compare `F1` across the two splits in `outputs/<timestamp>/reports/`, then use `Act.EM` and `HalluRate` to understand errors. Suppose the reference is `weather(city="Shanghai")` and the model predicts `weather(city="Beijing")`. The tool name matches, so `Act.EM` is 1. The only argument has the right key and the wrong value, giving `F1` of 0.5.

| Metric | Interpretation |
| --- | --- |
| F1 | Argument match on tool-call steps. A wrong tool name scores zero. Exact key and value matches receive full credit. |
| Act.EM | Exact match of the tool name on call steps. |
| HalluRate | Fraction of steps that use a tool name outside the available list. Lower is better. |
| Plan.EM | Whether the model correctly chose to call a tool, give an answer, or give up. |
| Rouge-L | Text overlap on steps where the reference gives a final answer. |

Check `Num` for each metric. Different metrics apply to different steps, so an empty count does not establish model failure.

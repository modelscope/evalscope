# ToolBench

## 描述

如果模型选对了查天气的工具，却把城市填错了，该看哪个指标？[ToolBench](https://arxiv.org/pdf/2307.16789) 的静态版本 `ToolBench-Static` 用对话历史和可用工具列表考察模型的下一步决策。它把模型生成的调用或回答与参考步骤比较，无需连接真实工具服务。

数据集按工具在原始训练划分中是否出现分为域内和域外两组。这个划分无法说明你的模型训练时是否见过这些工具。

有关更多详细信息，请参阅：[Small LLMs Are Weak Tool Learners: A Multi-LLM Agent](https://arxiv.org/abs/2401.07324)

## 数据集

数据集[链接](https://modelscope.cn/datasets/AI-ModelScope/ToolBench-Static/summary)

- 数据集统计信息：
  - 域内数量：1588
  - 域外数量：781

## 使用方法

示例会在本机加载 Qwen 权重。请先安装与设备匹配的 PyTorch 和 `evalscope`，并预留模型下载空间。`limit=5` 作用于每个子集，两个子集合计最多 10 条。

```python
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    model='Qwen/Qwen3-1.7B',
    datasets=['tool_bench'],
    limit=5,
    eval_batch_size=5,
    generation_config={
        'max_tokens': 1000,  # 最大生成token数，建议设置为较大值避免输出截断
        'temperature': 0.7,  # 采样温度 (qwen 报告推荐值)
        'top_p': 0.8,  # top-p采样 (qwen 报告推荐值)
        'top_k': 20,  # top-k采样 (qwen 报告推荐值)
        'extra_body': {'enable_thinking': False},
    }
)

run_task(task_cfg=task_cfg)
```

## 结果和指标

在 `outputs/<timestamp>/reports/` 下分别查看两个子集的 `F1`，再用 `Act.EM` 和 `HalluRate` 定位原因。假设参考调用是 `weather(city="上海")`，模型给出 `weather(city="北京")`。工具名正确，`Act.EM` 为 1。唯一参数的键正确、值错误，`F1` 为 0.5。

| 指标 | 如何解读 |
| --- | --- |
| F1 | 调用步骤的参数匹配程度。工具名错误得 0，参数键值都正确得满分。 |
| Act.EM | 调用步骤的工具名是否完全一致。 |
| HalluRate | 使用列表外工具名的比例，越低越好。 |
| Plan.EM | 是否选对下一步动作，即调用工具、给出答案或放弃。 |
| Rouge-L | 在应给出最终答案的步骤，衡量回答与参考文本的重合程度。 |

各指标适用的步骤不同。请一起查看 `Num`，没有适用样本时不能据此判断模型失败。

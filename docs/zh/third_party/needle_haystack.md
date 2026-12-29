# 大海捞针测试

## 描述

一条信息出现在长文开头和结尾时，模型都能找到吗？大海捞针测试在不同长度和位置插入目标信息，比较模型找回这些信息的表现。

参考方法 [LLMTest_NeedleInAHaystack](https://github.com/gkamradt/LLMTest_NeedleInAHaystack)

## 数据集

数据集[链接](https://modelscope.cn/datasets/evalscope/Needle-in-a-Haystack-Corpus/summary)，数据包含中文和英文两种语言的文本：
- **中文文本**：来自《西游记》
- **英文文本**：来自保罗·格雷厄姆的文章

## 使用方法

### 单针任务

运行 `pip install 'evalscope[needle_haystack]'`，设置 `DASHSCOPE_API_KEY`。本例用 `qwen3.8-flash` 分别回答问题和评判答案。首次运行会下载语料与分词器。`tokenizer_path` 用于计算语料长度，若与服务端分词器不同，实际输入 token 数可能有差异。

用一段英文材料，分别在 目标长度为 1,000 和 2,000 token 的上下文中，尝试从 25% 和 75% 的位置找回同一条信息。共 4 个样本，每个样本需要模型作答和裁判评分。

```python
import os
from evalscope import TaskConfig, run_task

api_url = 'https://dashscope.aliyuncs.com/compatible-mode/v1'
api_key = os.environ['DASHSCOPE_API_KEY']
task_cfg = TaskConfig(
    model='qwen3.8-flash',
    api_url=api_url,
    api_key=api_key,
    datasets=['needle_haystack'],
    dataset_args={
        'needle_haystack': {
            'subset_list': ['english'],
            'extra_params': {
                'retrieval_question': 'What is the best thing to do in San Francisco?',
                'needles': [
                    ' The best thing to do in San Francisco is eat a sandwich in Dolores Park. ',
                ],
                'context_lengths_min': 1000,
                'context_lengths_max': 2000,
                'context_lengths_num_intervals': 2,
                'document_depth_percent_min': 25,
                'document_depth_percent_max': 75,
                'document_depth_percent_intervals': 2,
                'tokenizer_path': 'Qwen/Qwen3-0.6B',
                'show_score': True,
            },
        },
    },
    generation_config={'max_tokens': 512},
    eval_batch_size=1,
    judge={'models': {
        'model_id': 'qwen3.8-flash',
        'api_url': api_url,
        'api_key': api_key,
    }},
)
run_task(task_cfg)
```

在 `outputs/<timestamp>/reports/qwen3.8-flash/` 下查找 `needle_haystack_heatmap_english.png`。横轴是上下文长度，纵轴是插入深度。裁判给出 1 到 10 分，图中显示分数除以 10 后的值。比较同一行可以看出上下文变长后得分如何变化。

以下两张图来自更大范围的中英文测试。要扩大范围，可将 `subset_list` 改为 `['chinese', 'english']`，再调整长度和深度上下限。两种语言、20 种长度、10 个深度会生成 400 个样本。请为问题、提示词和回答预留上下文空间。

![中文大海捞针测试在不同上下文长度和插入深度下的得分](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/guides/20261225-578f5df9/needle-haystack/heatmap-chinese.webp)
*中文测试*

![英文大海捞针测试在不同上下文长度和插入深度下的得分](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/guides/20261225-578f5df9/needle-haystack/heatmap-english.webp)
*英文测试*

### 多针任务

将多个事实分别插入同一段材料，提问时要求找全所有信息。以下示例仍生成 4 个样本，每题需要找出三种配料。

```python
import os
from evalscope import TaskConfig, run_task

api_url = 'https://dashscope.aliyuncs.com/compatible-mode/v1'
api_key = os.environ['DASHSCOPE_API_KEY']
task_cfg = TaskConfig(
    model='qwen3.8-flash',
    api_url=api_url,
    api_key=api_key,
    datasets=['needle_haystack'],
    dataset_args={
        'needle_haystack': {
            'subset_list': ['english'],
            'extra_params': {
                'retrieval_question': 'What are the three secret ingredients for the pizza?',
                'needles': [
                    ' Figs are one of the secret ingredients for the pizza. ',
                    ' Prosciutto is one of the secret ingredients for the pizza. ',
                    ' Goat cheese is one of the secret ingredients for the pizza. ',
                ],
                'context_lengths_min': 1000,
                'context_lengths_max': 2000,
                'context_lengths_num_intervals': 2,
                'document_depth_percent_min': 25,
                'document_depth_percent_max': 75,
                'document_depth_percent_intervals': 2,
                'tokenizer_path': 'Qwen/Qwen3-0.6B',
                'show_score': True,
            },
        },
    },
    generation_config={'max_tokens': 512},
    eval_batch_size=1,
    judge={'models': {
        'model_id': 'qwen3.8-flash',
        'api_url': api_url,
        'api_key': api_key,
    }},
)
run_task(task_cfg)
```

打开 `reviews/` 查看低分样本，核对答案是否遗漏了某种配料。

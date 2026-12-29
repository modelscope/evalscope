# Needle in a Haystack

## Description

Can a model retrieve a fact as reliably from the beginning of a long document as from its end? This test inserts facts at different depths and compares retrieval across document lengths.

Method [LLMTest_NeedleInAHaystack](https://github.com/gkamradt/LLMTest_NeedleInAHaystack)

## Dataset

Dataset [link](https://modelscope.cn/datasets/evalscope/Needle-in-a-Haystack-Corpus/summary), contains texts in both Chinese and English:
- **Chinese Text**: Extracted from "Journey to the West"
- **English Text**: Extracted from articles by Paul Graham

## Usage

### Single Needle Task

Run `pip install 'evalscope[needle_haystack]'` and set `DASHSCOPE_API_KEY`. The example uses `qwen3.8-flash` for both answering and judging. The first run downloads the corpus and tokenizer. `tokenizer_path` determines the context lengths, which may differ from the service’s token counts.

Try retrieving a fact from an English document at two target lengths (1,000 and 2,000 tokens) and two depths (25% and 75%). The four samples each require a model response and a judge score.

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

Look for `needle_haystack_heatmap_english.png` under `outputs/<timestamp>/reports/qwen3.8-flash/`. Columns show context lengths and rows show insertion depths. Each cell shows the judge rating from 1 to 10 divided by 10. Read across a row to see how scores change with length.

The charts below illustrate a larger bilingual run. Set `subset_list` to `['chinese', 'english']` and adjust the length and depth ranges to expand the test. Two languages, 20 lengths and 10 depths produce 400 samples. Leave room for the prompt, question and answer in the model’s context window.

![Chinese retrieval scores by context length and insertion depth](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/guides/20261225-578f5df9/needle-haystack/heatmap-chinese.webp)
*Chinese Test*

![English retrieval scores by context length and insertion depth](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/guides/20261225-578f5df9/needle-haystack/heatmap-english.webp)
*English Test*

### Multi-Needle Task

Insert several facts into each document and ask for all of them in one question. This example still generates four samples, each requiring three ingredients.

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

Inspect low-scoring cases in `reviews/` to see which ingredients the model missed.

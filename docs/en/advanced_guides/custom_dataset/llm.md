# Large Language Model

Choose a format based on what the model needs to produce. Use [`general_mcq`](#multiple-choice-question-format-mcq) to score fixed choices, [`general_qa`](#question-answering-format-qa) for free-form answers with references or a judge, and [`general_fc`](#function-calling-format-fc) to check tool selection and argument structure.

Paths are relative to the working directory of your Python script. The MCQ and QA examples download a local model. Before using a hosted model or judge, set `DASHSCOPE_API_KEY`, check model availability and fees, and confirm that the service may receive your data.

To evaluate decision probabilities for Choice, Noul or Score tasks, use the separate [decision-model dataset format](decision.md).

## Multiple-Choice Question Format (MCQ)
List the choices for each question and use the letter of the correct choice for scoring.

### Data Preparation

Prepare files in multiple-choice question format, supporting both CSV and JSONL formats. The directory structure is as follows:

**CSV Format**

```text
custom_eval/text/mcq/
├── example_dev.csv   # (Optional) File name composed of `{subset_name}_dev.csv`, used for few-shot evaluation
└── example_val.csv   # File name composed of `{subset_name}_val.csv`, used for actual evaluation data
```

CSV files should be in the following format:

```text
id,question,A,B,C,D,answer
1,"Generally speaking, the amino acids that make up animal proteins are ____",4 types,22 types,20 types,19 types,C
2,"Among the substances present in the blood, which one is not a metabolic end product?____",Urea,Uric acid,Pyruvic acid,Carbon dioxide,C
```

**JSONL Format**

```text
custom_eval/text/mcq/
├── example_dev.jsonl # (Optional) File name composed of `{subset_name}_dev.jsonl`, used for few-shot evaluation
└── example_val.jsonl # File name composed of `{subset_name}_val.jsonl`, used for actual evaluation data
```

JSONL files should be in the following format:

```json
{"id": "1", "question": "Generally speaking, the amino acids that make up animal proteins are ____", "A": "4 types", "B": "22 types", "C": "20 types", "D": "19 types", "answer": "C"}
{"id": "2", "question": "Among the substances present in the blood, which one is not a metabolic end product?____", "A": "Urea", "B": "Uric acid", "C": "Pyruvic acid", "D": "Carbon dioxide", "answer": "C"}
```

Where:
- `id` is the serial number (optional field)
- `question` is the query
- `A`, `B`, `C`, `D`, etc., are the options, supporting up to 10 choices
- `answer` is the correct option

### Configuration Task

Choose CSV or JSONL. The default Chinese template derives the letters from 2 to 10 consecutive option columns. For a custom prompt, uncomment `prompt_template` below. Keep `{question}` and `{choices}`. The optional `{letters}` lists the available letters.

```python
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    model='Qwen/Qwen2-0.5B-Instruct',
    datasets=['general_mcq'],  # Data format: for multiple-choice questions, use 'general_mcq'
    dataset_args={
        'general_mcq': {
            # 'prompt_template': '{question}\n{choices}\nReply with ANSWER: followed by one of {letters}.',
            "local_path": "custom_eval/text/mcq",  # Path to your custom dataset
            "subset_list": [
                "example"  # Name of the evaluation dataset (the subset_name above)
            ]
        }
    },
)
run_task(task_cfg=task_cfg)
```

For the two rows above, check that `example` has `Num=2`. Selecting C twice gives 100% accuracy. One correct answer gives 50%. If the score differs from expectations, inspect the extracted letters under `reviews/` in the run directory.

### Multiple Correct Answers

When a question has more than one correct option, enable multiple-answer mode via `extra_params`. In this mode the `answer` field **must be a list of letters** (JSONL format only).

**Data format**

```text
custom_eval/text/mcq/
├── example_multi_dev.jsonl  # (Optional) Few-shot samples, answer is also a list
└── example_multi_val.jsonl  # Evaluation data
```

Example record:

```json
{"id": "1", "category": "Biology", "question": "Which of the following are mammals?", "A": "Whale", "B": "Snake", "C": "Bat", "D": "Shark", "answer": ["A", "C"]}
```

**extra_params**

| Param | Type | Default | Description |
|---|---|---|---|
| `multiple_correct` | bool | `False` | When `True`, switches to `CHINESE_MULTIPLE_ANSWER_TEMPLATE` and requires `answer` to be a list of letters |
| `use_cot` | bool | `False` | When `True`, uses the CoT variant (`*_COT`). Can be combined with `multiple_correct` |

**Configuration example**

```python
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    model='Qwen/Qwen2-0.5B-Instruct',
    datasets=['general_mcq'],
    dataset_args={
        'general_mcq': {
            'local_path': 'custom_eval/text/mcq',
            'subset_list': ['example_multi'],
            'extra_params': {
                'multiple_correct': True,
                # 'use_cot': True,  # Optional: enable CoT template
            }
        }
    },
)
run_task(task_cfg=task_cfg)
```

```{note}
When `multiple_correct=True`, a `ValueError` is raised at data-loading time if the `answer` field is not a list (e.g., a string like `"AC"`), to make the format mismatch easy to diagnose.
```

## Question-Answering Format (QA)

This framework accommodates two formats for question-and-answer tasks: those with reference answers and those without.

1. **Reference Answer** Q&A: Suitable for questions with clear correct answers, with default evaluation metrics being `ROUGE` and `BLEU`. It can also be configured with an LLM judge for semantic correctness assessment.
2. **Reference-free Answer** Q&A: Suitable for questions without definitive correct answers, such as open-ended questions. Configure a judge to rate the answer. Text overlap has no useful interpretation without a reference.

Here's how to use it:

### Data Preparation

Prepare a JSONL file in the Q&A format, for example, a directory containing a file:

```text
custom_eval/text/qa/
└── example.jsonl
```

This JSONL file contains one sample per line and supports the following three structures:

```json
{"system": "You are a geographer", "query": "What is the capital of China?", "response": "The capital of China is Beijing"}
{"query": "What is the highest mountain in the world?", "response": "It is Mount Everest"}
{"messages": [{"role": "system", "content": "You are a geographer"}, {"role": "user", "content": "What is the largest hot desert in the world?"}], "response": "It is the Sahara Desert"}
```

Field descriptions and required fields:
- Format 1 (system + query [+ response])
  - query: Required
  - response: Required when evaluating with reference answers; can be omitted or left empty when evaluating without reference answers
  - system: Optional
- Format 2 (query [+ response])
  - query: Required
  - response: Required when evaluating with reference answers; can be omitted or left empty when evaluating without reference answers
- Format 3 (messages [+ response])
  - messages: Required, array elements are {"role": "system"|"user"|"assistant", "content": "<text>"}; the last entry is recommended to be a user question
  - response: Required when evaluating with reference answers; can be omitted or left empty when evaluating without reference answers


### Reference Answer Q&A

Below is how to configure the evaluation of reference answer Q&A tasks using the `Qwen2.5` model on `example.jsonl`.

**Method 1: Evaluation based on `ROUGE` and `BLEU`**

**English BLEU prerequisite.** Install the NLTK tokenizer data in the Python environment used for evaluation, then check that English tokenization works before running the evaluation:

```bash
python -m nltk.downloader punkt_tab
python -c "from nltk import word_tokenize; print(word_tokenize('The sky is blue.'))"
```

If the check raises a `LookupError`, ensure the resource is accessible to the evaluation process (set `NLTK_DATA` if using a custom data directory). Missing tokenizer data can cause even an exact match to receive zero for BLEU-1 through BLEU-4. These zeros count toward the scored sample count (`Num`); check `sample_score.score.metadata.metric_errors.BLEU` in individual reviews under `reviews/` for the lookup error to distinguish them from genuine zero scores.

Simply run the following code:
```python
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    model='Qwen/Qwen2.5-0.5B-Instruct',
    datasets=['general_qa'],  # Data format, fixed as 'general_qa' for Q&A tasks
    dataset_args={
        'general_qa': {
            "local_path": "custom_eval/text/qa",  # Custom dataset path
            "subset_list": [
                # Evaluation dataset name, the * in *.jsonl above, multiple subsets can be configured
                "example"
            ]
        }
    },
)

run_task(task_cfg=task_cfg)
```

All three examples have references. BLEU and ROUGE measure text overlap, so paraphrases can score poorly. Start with ROUGE-L recall and inspect individual answers under `reviews/`. To judge semantic correctness, use the following example.

**Method 2: Evaluation based on LLM**

LLM-based evaluation can conveniently assess the correctness of model outputs (or other dimensions of metrics, requiring custom prompt settings). Below is an example using the preset `pattern` JSON contract to determine correctness.

For a complete explanation of judge parameters, please refer to [documentation](../../get_started/parameters.md#judge-parameters).

```{note}
The judge's entire final reply must be one JSON object, without prose, reasoning blocks, or Markdown fences.
Put any explanation inside a declared JSON field. Invalid judge observations are **excluded** rather than
automatically scored 0, so `Num` may be lower than the sample count; an explicitly defined rule fallback remains
available. A custom `prompt_template` should state the grading criteria only; the reply format is appended automatically.
```

For judge APIs that support [JSON mode](https://help.aliyun.com/zh/model-studio/qwen-structured-output),
you can request valid JSON through the judge model's generation settings:

```python
judge = {
    'strategy': 'llm',
    'models': [{
        'model_id': 'YOUR_JUDGE_MODEL',
        # Keep the judge's API URL, credentials, and other generation settings here.
        'generation_config': {
            'extra_body': {'response_format': {'type': 'json_object'}},
        },
    }],
}
```

Set this on `judge.models`, rather than on the evaluated model. This option depends on the API provider and is
not enabled automatically. EvalScope still validates the schema and excludes invalid replies; valid JSON alone
does not establish that the judge's assessment is correct.

```python
import os
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    model='Qwen/Qwen2.5-0.5B-Instruct',
    datasets=[
        'general_qa',
    ],
    dataset_args={
        'general_qa': {
            'local_path': 'custom_eval/text/qa',
            'subset_list': [
                'example'
            ],
        }
    },
    judge={
        'strategy': 'llm',
        'models': {
            'model_id': 'qwen3.8-flash',
            'api_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
            'api_key': os.getenv('DASHSCOPE_API_KEY'),
            'generation_config': {'temperature': 0.0, 'max_tokens': 4096},
        },
        'contract': {'score_type': 'pattern'},
    },
    # eval concurrency number
    eval_batch_size=5,
)

run_task(task_cfg=task_cfg)
```

Check the count and accuracy. If `Num` is below 3, inspect judge responses under `reviews/`.

### Reference-free Answer Q&A

Save the following record separately as `custom_eval/text/qa/open.jsonl`, omitting `response`. A `numeric` judge rates the answer from 0 to 1. A higher score means the judge considers the answer more helpful for the task.

```json
{"query":"Explain friction to a primary school student using an everyday example."}
```

For a complete explanation of judge parameters, please refer to [documentation](../../get_started/parameters.md#judge-parameters).
```python
import os
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    model='Qwen/Qwen2.5-0.5B-Instruct',
    datasets=[
        'general_qa',
    ],
    dataset_args={
        'general_qa': {
            'local_path': 'custom_eval/text/qa',
            'subset_list': [
                'open'
            ],
        }
    },
    judge={
        'strategy': 'llm',
        'models': {
            'model_id': 'qwen3.8-flash',
            'api_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
            'api_key': os.getenv('DASHSCOPE_API_KEY'),
            'generation_config': {'temperature': 0.0, 'max_tokens': 4096},
        },
        'contract': {'score_type': 'numeric'},
    },
    # eval concurrency number
    eval_batch_size=5,
)

run_task(task_cfg=task_cfg)
```

Review the judge’s reasoning under `reviews/`. This is a rating for one answer. It does not measure the fraction of questions answered correctly.

## Function Calling Format (FC)

Applicable to evaluation scenarios that require function call decision-making and parameter structure validation. Supports:
- Preset dataset: evalscope/GeneralFunctionCall-Test
- Custom dataset: Pass in JSONL files via local path

The data is synthesized from official MoonshotAI [public samples](https://github.com/MoonshotAI/K2-Vendor-Verifier), including labels for "whether tool should be triggered" (K2-Thinking model as label source), facilitating experiment reproduction and automated regression testing.

### Data Format

Data is provided in JSONL format, with one sample per line, containing conversation context, tool definitions, and labels indicating whether tools should be triggered.

The expanded record below illustrates the structure. Method 2 provides three ready-to-use JSONL lines.
```json
{
    "messages": [
        {
            "role": "system",
            "content": "You are an assistant"
        },
        {
            "role": "user",
            "content": "Please add 2 and 3"
        }
    ],
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "add",
                "description": "Add two numbers together",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "a": {
                            "type": "number",
                            "description": "The first number"
                        },
                        "b": {
                            "type": "number",
                            "description": "The second number"
                        }
                    },
                    "required": [
                        "a",
                        "b"
                    ],
                    "additionalProperties": false
                }
            }
        }
    ],
    "should_call_tool": true
}
```

Field descriptions:
- messages: Evaluation input context (OpenAI-style role/content)
- tools: Available function list (OpenAI tool definition, `type=function, function={name, parameters(JSON Schema)}`)
- should_call_tool: Label indicating whether tool should be triggered (derived from official K2-thinking model results where `finish_reason == "tool_calls"`)

```{note}
- During evaluation, if the model returns `finish_reason == "tool_calls"`, it is considered as "model predicts tool call".
- Parameter validity is validated using JSON Schema (name must match, parameters must be parseable as JSON and satisfy the schema).
```

### Usage

```{note}
**Using model API services** is recommended for function calling evaluation, and ensure the model supports function calling. Local model inference does not currently support function calling.
```

Method 1: Using preset dataset ([evalscope/GeneralFunctionCall-Test](https://modelscope.cn/datasets/evalscope/GeneralFunctionCall-Test))

```python
import os
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    model='qwen3.8-flash',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.getenv('DASHSCOPE_API_KEY'),
    eval_type='openai_api',
    limit=3,
    datasets=['general_fc'],  # Function calling format is fixed as 'general_fc'
    # To explicitly specify, add dataset_args={"general_fc": {"dataset_id": "evalscope/GeneralFunctionCall-Test"}}
)
run_task(task_cfg=task_cfg)
```

Method 2: Using custom local dataset

Example directory structure:
```text
custom_eval/text/fc/
└── example.jsonl  # One sample per line, structure as described above
```

Simple example (example.jsonl, 3 lines):
```json
{"messages":[{"role":"system","content":"You are an assistant"},{"role":"user","content":"Please add 2 and 3"}],"tools":[{"type":"function","function":{"name":"add","description":"Add two numbers together","parameters":{"type":"object","properties":{"a":{"type":"number","description":"The first number"},"b":{"type":"number","description":"The second number"}},"required":["a","b"],"additionalProperties":false}}}],"should_call_tool":true}
{"messages":[{"role":"system","content":"You are an assistant"},{"role":"user","content":"The weather is nice today, let's chat"}],"tools":[{"type":"function","function":{"name":"add","description":"Add two numbers together","parameters":{"type":"object","properties":{"a":{"type":"number","description":"The first number"},"b":{"type":"number","description":"The second number"}},"required":["a","b"],"additionalProperties":false}}}],"should_call_tool":false}
{"messages":[{"role":"system","content":"You are an assistant"},{"role":"user","content":"Convert 37 degrees Celsius to Fahrenheit"}],"tools":[{"type":"function","function":{"name":"convert_temperature","description":"Convert Celsius to Fahrenheit","parameters":{"type":"object","properties":{"celsius":{"type":"number","description":"Temperature value in Celsius"}},"required":["celsius"],"additionalProperties":false}}}],"should_call_tool":true}
```


Execution example:
```python
import os
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    model='qwen3.8-flash',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.getenv('DASHSCOPE_API_KEY'),
    eval_type='openai_api',
    limit=3,
    datasets=['general_fc'],
    dataset_args={
        'general_fc': {
            "local_path": "custom_eval/text/fc",  # Custom dataset root directory
            "subset_list": ["example"]       # Corresponds to example.jsonl
        }
    },
)
run_task(task_cfg=task_cfg)
```

### Evaluation Metrics

general_fc outputs the following metrics:
- `count_finish_reason_tool_call`: Number of samples where model predicts tool call (`finish_reason == "tool_calls"`)
- `count_successful_tool_call`: Among samples attempting tool calls, number of samples with matching tool name and parameters passing JSON Schema validation
- `schema_accuracy`: Among samples attempting tool calls, proportion of parameters passing validation
- `tool_call_f1`: Binary classification F1 based on label `should_call_tool` and whether model calls tool

The local file contains three cases. The first and third require a tool call. If both calls have valid names and argument structures and the second case makes no call, `schema_accuracy` and `tool_call_f1` are both 1. Schema checks alone cannot establish that the values are correct or the tool ran.

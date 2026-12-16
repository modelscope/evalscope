# 👍 Contribute Benchmark

To evaluate your own questions with standard scoring, try [custom datasets](custom_dataset/index.md). Register a new benchmark when you need task-specific data conversion, answer extraction or scoring.

Use one question in two formats to check a short-answer adapter and a multiple-choice adapter against fixed responses. Install EvalScope and follow steps 1–4 in order. The example runs locally without model downloads or data uploads. For an existing implementation, go to [document generation](#5-benchmark-evaluation-document-generation).

## 1. Preparing Benchmark Evaluation Dataset

Create `demo_data/default_test.jsonl` in your working directory and save the following line. The subset is `default` and the evaluation split is `test`. The short-answer task uses `answer` and the multiple-choice task uses `letter`.

```json
{"question":"What is 2 + 2?","answer":"4","options":["3","4","5"],"letter":"B"}
```

## 2. Creating File Structure

Create `demo_eval.py` next to `demo_data` and put the next three Python blocks into it in order. The local examples use `demo_sum_text` and `demo_sum_choice`. Choose unused names for your own benchmarks to avoid conflicts with built-in names such as `gsm8k`.

## 3. Writing Evaluation Logic

### General Text Reasoning

Use `record_to_sample` to put the question in `input` and the reference in `target`. Ask the model to return just a number. The `load_from_disk` method selects EvalScope’s local loader for JSONL files.

```python
from typing import Any

from evalscope import TaskConfig, run_task
from evalscope.api.benchmark import BenchmarkMeta, DefaultDataAdapter, MultiChoiceAdapter
from evalscope.api.dataset import DatasetDict, Sample
from evalscope.api.model import ModelOutput
from evalscope.api.registry import register_benchmark


DESCRIPTION = """## Overview

Check addition with a fixed answer format.

## Task Description

- **Task Type**: {task}
- **Input**: {question}
- **Output**: {answer}
- **Domain**: Arithmetic

## Key Features

One local question with a known answer.

## Evaluation Notes

Accuracy compares the extracted answer with the reference.
"""


@register_benchmark(BenchmarkMeta(
    name='demo_sum_text',
    pretty_name='Addition (text)',
    description=DESCRIPTION.format(task='Short answer', question='A sum', answer='A number'),
    dataset_id='demo_data',
    evaluation_version='v1.0',
    eval_split='test',
    metric_list=['accuracy'],
    prompt_template='{question} Reply with the number only.',
))
class SumTextAdapter(DefaultDataAdapter):
    def load_from_disk(self, **kwargs: Any) -> tuple[DatasetDict, DatasetDict | None]:
        return super().load_from_disk(use_local_loader=True)

    def record_to_sample(self, record: dict[str, Any]) -> Sample:
        return Sample(input=record['question'], target=record['answer'])
```

### Multiple Choice

`MultiChoiceAdapter` labels the choices in order and extracts the letter from the response. The number `4` is the second choice, so use `B` as the reference.

```python
@register_benchmark(BenchmarkMeta(
    name='demo_sum_choice',
    pretty_name='Addition (choice)',
    description=DESCRIPTION.format(task='Multiple choice', question='A sum with options', answer='A letter'),
    dataset_id='demo_data',
    evaluation_version='v1.0',
    eval_split='test',
    metric_list=['accuracy'],
    prompt_template='{question}\n{choices}\nReply with ANSWER: followed by one of {letters}.',
))
class SumChoiceAdapter(MultiChoiceAdapter):
    def load_from_disk(self, **kwargs: Any) -> tuple[DatasetDict, DatasetDict | None]:
        return super().load_from_disk(use_local_loader=True)

    def record_to_sample(self, record: dict[str, Any]) -> Sample:
        return Sample(input=record['question'], choices=record['options'], target=record['letter'])
```

### Key Differences Explanation

The short-answer task compares the number with `answer`. The multiple-choice task compares the extracted letter with `letter`. For answers that include reasoning, see [GSM8K answer extraction](https://github.com/modelscope/evalscope/blob/main/evalscope/benchmarks/gsm8k/gsm8k_adapter.py). For subject subsets or few-shot examples, see [MMLU-Pro](https://github.com/modelscope/evalscope/blob/main/evalscope/benchmarks/mmlu_pro/mmlu_pro_adapter.py).

## 4. Running Evaluation

Append the following block. Each run has a fixed reply and output directory. Running the script again overwrites the example results.

```python
for name, reply in [('demo_sum_text', '4'), ('demo_sum_choice', 'ANSWER: B')]:
    run_task(TaskConfig(
        model=name,
        eval_type='mock_llm',
        model_args={'custom_outputs': [ModelOutput.from_content(model=name, content=reply)]},
        datasets=[name],
        work_dir=f'outputs/{name}',
        no_timestamp=True,
    ))
```

```bash
python demo_eval.py
```

Expect `Num=1` and `Accuracy=100%` for each task. Change the second reply to `ANSWER: A` and run again. Only the multiple-choice score should drop to zero. Inspect the extracted answer in `outputs/demo_sum_choice/reviews/`. These fixed replies check data mapping and scoring. For a real evaluation, replace the model settings and remove the fixed replies.

## 5. Benchmark Evaluation Document Generation

To contribute, follow the [contribution guide](https://github.com/modelscope/evalscope/blob/main/CONTRIBUTING.md) to set up a source checkout. Put the adapter in `evalscope/benchmarks/<name>/<name>_adapter.py` and move the example run into a separate test. A public benchmark needs an accessible dataset. See the [upload guide](https://www.modelscope.cn/docs/datasets/create).

Declare the initial `evaluation_version` explicitly in `BenchmarkMeta`. Write `description` in English Markdown with the sections `## Overview`, `## Task Description`, `## Key Features` and `## Evaluation Notes` in that order. The command below refreshes the index, downloads the selected dataset for statistics, calls the translation service and generates pages. Configure the translation credentials and check download and API costs before replacing `your_benchmark` with the registered name.

```bash
pip install -e '.[docs]'
make docs-pipeline BENCHMARK=your_benchmark FORCE=1
```

Inspect the generated metadata and both language versions. With current metadata, `make docs-generate` renders the pages again. Avoid editing generated files directly.

## 6. Submitting PR

Test correct and incorrect responses. Run the relevant tests and repository submission checks, review the full diff and submit the PR personally.

## Basic Concepts

### Adapter Types

Use `DefaultDataAdapter` for free-form answers and `MultiChoiceAdapter` for fixed choices. See the [adapter source](https://github.com/modelscope/evalscope/tree/main/evalscope/api/benchmark/adapters) for additional types and hooks.

### DataAdapter Architecture and Call Flow

Loading converts each record to a `Sample`. After inference, the adapter extracts answers, scores each item and aggregates the results. When debugging, compare the raw replies in `predictions/` with the scores in `reviews/` before examining the summaries in `reports/`.

### Core Data Structures

#### 1. Sample Object

Input, reference, choices and sample metadata.

#### 2. TaskState Object

The sample, messages and output for one inference.

#### 3. ModelOutput Object

Candidate replies from the model.

#### 4. Score Object

Metric values and extracted answer for one item.

#### 5. SampleScore Object

Links the score to a sample ID.

#### 6. AggScore Object

Aggregate value, aggregation method and number of valid samples.

#### 7. DatasetDict Object

Maps subset names to datasets.

### Core Methods of DataAdapter

Based on the above call flow, here are the key methods that need to be implemented by the user or can be optionally overridden:

#### Methods That Must Be Implemented

1. **`record_to_sample(record: Dict[str, Any]) -> Sample`**
   - **Purpose**: Convert raw data records into standard Sample objects
   - **Input**: Raw record dictionary from the dataset
   - **Output**: Standardized Sample object
   - **Example**:
   ```python
   def record_to_sample(self, record: Dict[str, Any]) -> Sample:
       return Sample(
           input=record['question'],
           target=record['answer'],
           metadata={'reasoning': record.get('explanation', '')}
       )
   ```

#### Methods That Can Be Optionally Implemented

2. **`sample_to_fewshot(sample: Sample) -> str`**
   - **Purpose**: Convert sample into a few-shot example string
   - **Input**: Sample object
   - **Output**: Formatted few-shot example text
   - **Call Timing**: When constructing few-shot prompts

3. **`extract_answer(prediction: str, task_state: TaskState) -> str`**
   - **Purpose**: Extract the final answer from the model's raw output
   - **Input**: Model prediction text and task state
   - **Output**: Extracted answer string
   - **Call Timing**: Before calculating metrics for answer cleaning

4. **`format_prompt_template(sample: Sample) -> str`**
   - **Purpose**: Format the basic prompt template
   - **Input**: Sample object
   - **Output**: Formatted prompt text
   - **Default Implementation**: Uses `prompt_template.format(question=sample.input)`

5. **`format_fewshot_template(fewshot: str, sample: Sample) -> str`**
   - **Purpose**: Format the prompt template containing few-shot examples
   - **Input**: Few-shot example string and Sample object
   - **Output**: Complete few-shot prompt
   - **Default Implementation**: Uses `few_shot_prompt_template.format()`

6. **`sample_filter(sample: Sample) -> bool`**
   - **Purpose**: Filter dataset samples
   - **Input**: Sample object
   - **Output**: Whether to retain the sample
   - **Default Implementation**: Returns True (retains all samples)

### Hook Method System

DataAdapter provides a hook method system, supporting custom logic insertion at key points:

#### Inference Phase Hooks
- **`_on_inference_start(model, sample)`**: Before inference starts
- **`_on_inference(model, sample)`**: Execute inference
- **`_on_inference_end(model, sample, model_output, output_dir)`**: After inference ends

#### Report Generation Hooks
- **`_on_generate_report(scores, model_name)`**: Generate report
- **`_on_generate_report_end(report, output_dir)`**: After report generation

### Adding an LLM-Judged Benchmark

Users enable judging with the typed `judge` configuration described in [Judge Parameters](../get_started/parameters.md#judge-parameters):

```python
from evalscope import TaskConfig

TaskConfig(
    model='MODEL_UNDER_TEST',
    datasets=['your_benchmark'],
    judge={
        'strategy': 'llm',
        'models': {'model_id': 'JUDGE_MODEL', 'api_url': 'OPENAI_COMPATIBLE_URL', 'api_key': 'API_KEY'},
    },
)
```

For an adapter author, judge I/O belongs to `evalscope.api.judge`; do not call `self.llm_judge.judge()` or parse a model reply in the adapter.

1. Declare `scoring_policy`: use `JUDGE_ONLY` when rule scoring is not meaningful, `JUDGE_DEFAULT` when rules remain available but `auto` should judge, and `RULE_DEFAULT` when `auto` should keep rule scoring.
2. Implement the single adapter entry point, `judge_definition(context)`. For an ordinary one-verdict task, return `JudgeDefinition.labels(...)` or `JudgeDefinition.numeric(...)` with a Pydantic verdict schema. These helpers append the JSON output instruction and keep the prompt, schema, and metric mapping together.
3. For a rubric, multiple claims, or staged task, define a Pydantic verdict schema and `OutputContract`, then return `JudgeDefinition.workflow(cases=..., request=..., reduce=...)`. Pass `expand=...`, `fallback=...`, or `finalize=...` only when the workflow needs them. The callbacks can be nested in `judge_definition()` or private adapter helpers, but they must be owned by the returned definition rather than exposed as adapter hooks. Append `case.output_contract.instruction()` in a custom request unless the official fixed JSON instruction exactly matches that schema. Use `CaseVerdict.metadata` rather than encoding state into `case_id`.
4. When a deterministic rule settles a sample without a model call, return `JudgeDefinition.skip(score, reason='...')`. `reason` is required and is persisted as `Score.metadata['judge_skip_reason']` with `Score.metadata['judge_skipped'] = True`; the web review panel labels this as rule-based scoring rather than an LLM verdict.
5. Add a scripted-judge test covering a valid JSON verdict, malformed/prose output, and a transport error. Invalid judge replies are excluded from the metric; they are not converted to a zero score and are not automatically retried by the executor.

The executor owns request dispatch, position swaps, repeats, multi-judge quorum, aggregation, and review diagnostics. The model transport owns its own retry policy through `generation_config`.

### Metric Semantics and the Primary Metric

Reports do not guess what a metric means. How a metric is displayed — its name, its optimization
direction, its unit, its scale and its precision — comes from a central catalog at
`evalscope/metrics/semantics/catalog.py`, and each benchmark states which of its metrics carries
the conclusion.

**Most new benchmarks need no catalog change at all.** Reusing an existing canonical metric name
(`accuracy`, `f1`, `exact_match`, `pass_rate`, ...) means the semantics are already declared:

```python
metric_list=['accuracy'],
```

Two cases are worth a line from you:

1. **Your benchmark reports several metrics or several variants of one metric.** Declare exactly
   which emitted identity is primary. A selector may constrain the aggregation and any structured
   dimensions such as `k`, `scope`, or `threshold`:

   ```python
   from evalscope.api.metric.semantics import MetricSelector

   metric_list=['precision', 'recall', 'f1', 'accuracy'],
   primary_metric=MetricSelector(name='f1', aggregation='mean'),
   ```

   A single non-diagnostic identity is implicitly primary. If several non-diagnostic identities
   are emitted, omitting the selector makes report generation fail instead of guessing from list
   order. A selector must match exactly one emitted identity, and its name must be declared in
   `metric_list`.

2. **Your benchmark introduces a new canonical metric name.** Add one line to `METRIC_DEFINITIONS`,
   referencing the baseline that describes it:

   ```python
   # evalscope/metrics/semantics/catalog.py
   METRIC_DEFINITIONS['my_new_score'] = MetricEntry(baseline='quality.accuracy.ratio')
   ```

Keep the naming layers separate:

- `metric_list`, `Score.value`, and custom `AggScore.metric_name` use canonical names such as
  `accuracy`. A small set of legacy aliases is normalized for compatibility, but new adapters
  should not introduce more aliases.
- `AggScore` stores `metric_name`, `aggregation`, and `dimensions` separately. Do not encode
  `mean`, `pass@k`, thresholds, or scopes into the metric name.
- The catalog is keyed by the canonical metric name. Aggregation-specific meaning belongs in
  `AGGREGATION_SEMANTICS`; benchmark-specific name collisions belong in
  `BENCHMARK_METRIC_OVERRIDES`.
- `Score.main_score_name` selects one value in a sample, `BenchmarkMeta.primary_metric` declares the
  report-level primary identity, and `Report.primary_metric_identity` persists that identity.

After changing `primary_metric`, refresh its generated metadata cache with
`make docs-update BENCHMARK="<name>" FORCE=1`; do not edit `_meta/*.json` by hand.

An undeclared metric degrades to a diagnostic, which displays the stored value without claiming a
direction or unit and logs the catalog entry to add. Dynamic variants do not require catalog
enumeration: values such as `k`, question type, threshold, and token range belong in structured
dimensions and share the canonical metric's semantics.

# Copyright (c) Alibaba, Inc. and its affiliates.

from typing import Any, Dict, Optional

from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.dataset import Sample
from evalscope.api.metric.semantics import MetricSelector
from evalscope.api.registry import register_benchmark
from evalscope.constants import Tags

from .utils import NORMALIZATION_PARAM, PAPER_URL, IndicGenBenchQAAdapter

ENGLISH = 'english'
INDIC = 'indic'

# English and the 12 Indic languages of XQuAD-IN. Passage, question and answer are all in the subset's language.
SUBSET_LIST = ['en', 'as', 'bn', 'gu', 'hi', 'kn', 'ml', 'mr', 'or', 'pa', 'ta', 'te', 'ur']

# Table 15 of the paper; the one-shot example uses the same format, followed by its answer.
PROMPT_TEMPLATE = '{context}\n\nQ: {question}\nA:'


@register_benchmark(
    BenchmarkMeta(
        name='xquad_in',
        evaluation_version='v1.0',
        pretty_name='XQuAD-IN',
        tags=[Tags.MULTI_LINGUAL, Tags.READING_COMPREHENSION],
        description="""
## Overview

XQuAD-IN evaluates reading comprehension in English and 12 Indic languages, on professional translations of XQuAD.

## Task Description

- **Task Type**: Multilingual Question Answering
- **Input**: A passage and a question in the subset's language
- **Output**: A short answer in the same language
- **Domain**: Wikipedia passages

## Key Features

- 15,470 test questions across 13 language subsets, 1,190 for each language.
- Uses the paper's prompt and one example from the same language's `train` split by default.

## Evaluation Notes

- Scores the first non-empty line using SQuAD-style Token-F1, taking the best match over the reference answers.
- Answers are normalized as in SQuAD v1.1: lowercase, no ASCII punctuation, no English articles. The paper leaves the
  normalization open, so this is EvalScope's reproducible default.
- SQuAD v1.1 keeps script-specific marks, so `दिल्ली` does not match a reference `दिल्ली।` that ends in a danda. Set
  `normalization` to `mlqa` in `extra_params` to remove all Unicode punctuation instead. Those scores are not
  comparable with the paper.
- The `indic` category's `macro_score` gives equal weight to its 12 languages. English is reported separately.
- Licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
""",
        paper_url=PAPER_URL,
        dataset_id='google/IndicGenBench_xquad_in',
        hf_dataset_id='google/IndicGenBench_xquad_in',
        metric_list=['f1'],
        primary_metric=MetricSelector(name='f1', aggregation='mean'),
        subset_list=SUBSET_LIST,
        few_shot_num=1,
        train_split='train',
        eval_split='test',
        prompt_template=PROMPT_TEMPLATE,
        extra_params=NORMALIZATION_PARAM,
    )
)
class XQuADINAdapter(IndicGenBenchQAAdapter):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.category_map = {subset: ENGLISH if subset == 'en' else INDIC for subset in SUBSET_LIST}

    def subset_file(self, subset: str, split: str) -> str:
        if subset not in SUBSET_LIST:
            raise ValueError(f'Unknown XQuAD-IN subset `{subset}`. Expected one of: {", ".join(SUBSET_LIST)}.')
        return f'xquad_{subset}_{split}.json'

    def check_record(self, subset: str, record: Dict[str, Any]) -> Optional[str]:
        if record['lang'] != subset:
            return f'holds a `{record["lang"]}` row, expected `{subset}`.'
        if not record['question'].strip() or not any(answer['text'].strip() for answer in record['answers']):
            return 'holds a row with an empty question or answer.'
        return None

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        question = record['question'].strip()
        return Sample(
            input=question,
            target=[answer['text'].strip() for answer in record['answers'] if answer['text'].strip()],
            metadata={
                'context': record['context'].strip(),
                'question': question,
                'answer_language': record['lang'],
                'id': record['id'],
            },
        )

    def format_prompt_template(self, sample: Sample) -> str:
        return self.prompt_template.format(context=sample.metadata['context'], question=sample.metadata['question'])

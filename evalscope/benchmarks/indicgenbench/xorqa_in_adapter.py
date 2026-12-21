# Copyright (c) Alibaba, Inc. and its affiliates.

from typing import Any, Dict, List, Optional, Tuple, Union

from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.dataset import Sample
from evalscope.api.metric.semantics import MetricSelector
from evalscope.api.registry import register_benchmark
from evalscope.constants import Tags

from .utils import LANGUAGES, NORMALIZATION_PARAM, PAPER_URL, IndicGenBenchQAAdapter, language_name

# The paper reports answers in the question's language (XorQA-IN-Xx) and in English (XorQA-IN-En) separately.
TARGET_LANGUAGE_ANSWERS = 'xorqa_in_xx'
ENGLISH_ANSWERS = 'xorqa_in_en'
ENGLISH = 'english'

# The question languages of XorQA-IN: those of IndicGenBench without Nepali.
QUESTION_LANGUAGES = [lang for lang in LANGUAGES if lang != 'ne']

# `hi`: Hindi questions answered in Hindi. `hi-en`: the same questions answered in English. `en`: English questions.
SUBSET_LIST = QUESTION_LANGUAGES + [f'{lang}-en' for lang in QUESTION_LANGUAGES] + ['en']

# Table 15 of the paper; the one-shot example uses the same format, followed by its answer.
PROMPT_TEMPLATE = (
    'Generate an answer in {language} for the question based on the given passage:\n\n{context}\n\nQ: {question}\nA:'
)


def subset_languages(subset: str) -> Tuple[str, str]:
    """Return the (question, answer) language codes of a subset such as `hi`, `hi-en` or `en`."""
    if subset not in SUBSET_LIST:
        raise ValueError(f'Unknown XorQA-IN subset `{subset}`. Expected one of: {", ".join(SUBSET_LIST)}.')
    question, _, answer = subset.partition('-')
    return question, answer or question


def subset_group(subset: str) -> str:
    """The category a subset is averaged in, so that the two answer languages are never mixed."""
    question, answer = subset_languages(subset)
    if question == 'en':
        return ENGLISH
    return ENGLISH_ANSWERS if answer == 'en' else TARGET_LANGUAGE_ANSWERS


@register_benchmark(
    BenchmarkMeta(
        name='xorqa_in',
        evaluation_version='v1.0',
        pretty_name='XorQA-IN',
        tags=[Tags.MULTI_LINGUAL, Tags.READING_COMPREHENSION],
        description="""
## Overview

XorQA-IN evaluates question answering over English passages, with questions in 28 languages from India and nearby
regions.

## Task Description

- **Task Type**: Cross-lingual Question Answering
- **Input**: A passage in English and a question in the subset's language
- **Output**: A short answer in the question's language (`hi`) or in English (`hi-en`)
- **Domain**: Wikipedia passages

## Key Features

- 57 subsets: 28 with answers in the question's language, 28 with English answers to the same questions, and `en` with
  English questions. Each has 520 to 539 test questions.
- Uses the paper's prompt and one example from the same language's `train` split by default.

## Evaluation Notes

- Scores the first non-empty line using SQuAD-style Token-F1, taking the best match over the reference answers.
- Answers are normalized as in SQuAD v1.1: lowercase, no ASCII punctuation, no English articles. The paper leaves the
  normalization open, so this is EvalScope's reproducible default.
- SQuAD v1.1 keeps script-specific marks, so `दिल्ली` does not match a reference `दिल्ली।` that ends in a danda. Over
  half of the Haryanvi, Garhwali and Malvi references do. Set `normalization` to `mlqa` in `extra_params` to remove all
  Unicode punctuation instead. Those scores are not comparable with the paper.
- `xorqa_in_xx` (answers in the question's language), `xorqa_in_en` (English answers) and `english` are separate
  categories, each scored against its own references. `macro_score` gives equal weight to each language.
- The released Malvi `test` file has one empty question, which is skipped.
- Licensed under [MIT](https://opensource.org/license/mit/).
""",
        paper_url=PAPER_URL,
        dataset_id='google/IndicGenBench_xorqa_in',
        hf_dataset_id='google/IndicGenBench_xorqa_in',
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
class XorQAINAdapter(IndicGenBenchQAAdapter):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.category_map = {subset: subset_group(subset) for subset in SUBSET_LIST}

    def subset_file(self, subset: str, split: str) -> str:
        # `hi` and `hi-en` read the same file and differ in the answers they use.
        return f'xorqa_{subset_languages(subset)[0]}_{split}.json'

    def check_record(self, subset: str, record: Dict[str, Any]) -> Optional[str]:
        language = subset_languages(subset)[0]
        if record['lang'] != language:
            return f'holds a `{record["lang"]}` row, expected `{language}`.'
        return None

    def record_to_sample(self, record: Dict[str, Any]) -> Union[Sample, List[Sample]]:
        _, answer_language = subset_languages(self.current_subset_name)
        references = record['answers' if answer_language == 'en' else 'translated_answers']
        answers = [answer['text'].strip() for answer in references if answer['text'].strip()]
        question = record['question'].strip()
        if not question or not answers:
            # A few released rows are empty and cannot be scored; an empty list skips them.
            return []
        return Sample(
            input=question,
            target=answers,
            metadata={
                'context': record['context'].strip(),
                'question': question,
                'question_language': record['lang'],
                'answer_language': answer_language,
                'title': record['title'],
            },
        )

    def format_prompt_template(self, sample: Sample) -> str:
        return self.prompt_template.format(
            language=language_name(sample.metadata['answer_language']),
            context=sample.metadata['context'],
            question=sample.metadata['question'],
        )

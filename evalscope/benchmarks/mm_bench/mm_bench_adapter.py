from collections import Counter, defaultdict
from collections.abc import Iterable
from functools import partial
from statistics import fmean
from typing import Any, Dict, List

from evalscope.api.benchmark import BenchmarkMeta, MultiChoiceAdapter
from evalscope.api.benchmark.adapters.vision_language_adapter import ImageChoiceAdapter
from evalscope.api.dataset import DataLoader, Dataset, Sample
from evalscope.api.messages import ChatMessageUser, Content, ContentImage, ContentText
from evalscope.api.metric import AggScore, MetricSelector, SampleScore
from evalscope.api.registry import register_benchmark
from evalscope.constants import Tags
from evalscope.utils.io_utils import bytes_to_base64
from evalscope.utils.logger import get_logger
from evalscope.utils.multi_choices import MultipleChoiceTemplate, prompt

logger = get_logger()

MULT_CHOICE_PROMPT = MultipleChoiceTemplate.SINGLE_ANSWER_COT
_CIRCULAR_EVAL = MetricSelector(name='accuracy', aggregation='mean', dimensions={'scope': 'circular_eval'})

_CIRCULAR_NOTES = """\
- CircularEval checks each question against the rotations in the source split before applying `limit`.
  A group is complete when every published rotation has a score, and correct when all are correct.
- The primary score averages accuracy equally across attempts with complete groups.
  When their group counts differ, the report omits the pooled correct count.
- Row accuracy is reported separately. Coverage is the fraction of selected question-attempt pairs
  with complete groups. Its denominator includes pairs with no successful reviews.
- CircularEval cannot be combined with `shuffle_choices=True`. Bayes@N reports row posteriors only."""


def _valid_choices(choices: List[str]) -> List[str]:
    return [choice for choice in choices if choice.strip() and choice != 'nan']


def _rotation_key(index: Any) -> tuple[int, int]:
    try:
        rotation, question = divmod(int(str(index)), 1_000_000)
    except ValueError as exc:
        raise ValueError(f'CircularEval requires an integer index, got {index!r}.') from exc
    return question, rotation


def _expected_rotations(rows: Iterable[dict]) -> dict[int, list[int]]:
    expected = {}
    for metadata in rows:
        question, _ = _rotation_key(metadata.get('index'))
        rotations = metadata.get('source_rotations')
        if rotations is None:
            # Standalone scores from outside load_subset can only certify a full choice cycle.
            count = metadata.get('num_choices')
            rotations = list(range(count)) if count in (2, 3, 4) else []
        if expected.setdefault(question, rotations) != rotations:
            expected[question] = []
    return expected


class _CircularEvalAdapter(ImageChoiceAdapter, MultiChoiceAdapter):
    aggregate_empty_scores = True

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if not isinstance(self.shuffle_choices, bool):
            raise ValueError(f'{self.pretty_name} shuffle_choices must be a boolean. Set the seed separately.')
        if self.shuffle_choices and self.aggregation != 'bayes_at_n':
            raise ValueError(f'{self.pretty_name} CircularEval cannot be combined with shuffle_choices=True.')

    @property
    def primary_metric(self) -> MetricSelector | None:
        """Use the row-level posterior for Bayes@N runs with the default selector."""
        selector = super().primary_metric
        if self.aggregation == 'bayes_at_n' and selector == _CIRCULAR_EVAL:
            return MetricSelector(name='accuracy', aggregation='bayes_at_n')
        return selector

    def load_subset(self, subset: str, data_loader: type[DataLoader]) -> Dataset:
        """Record each question's published rotations before the loader applies the sample limit."""
        if self.aggregation == 'bayes_at_n':
            return super().load_subset(subset, data_loader)

        rotations: dict[int, set[int]] = defaultdict(set)

        def collect_rotations(records: Iterable[dict]) -> None:
            from datasets import Dataset as HFDataset

            # Read just the Arrow column on the hub path, avoiding a second pass over image bytes.
            indices = records['index'] if isinstance(records, HFDataset) else (row.get('index') for row in records)
            for index in indices:
                question, rotation = _rotation_key(index)
                rotations[question].add(rotation)

        dataset = super().load_subset(subset, partial(data_loader, on_source=collect_rotations))
        for sample in dataset:
            question, _ = _rotation_key(sample.metadata['index'])
            sample.metadata['source_rotations'] = sorted(rotations[question])
        return dataset

    def aggregate_subset(self, subset: str, sample_scores: List[SampleScore]) -> List[AggScore]:
        """Include planned questions even when none of their reviews produced scores."""
        if self.aggregation == 'bayes_at_n' or self.test_dataset is None:
            return super().aggregate_subset(subset, sample_scores)
        return self.aggregate_scores(sample_scores, dataset=self.test_dataset[subset])

    def aggregate_scores(self, sample_scores: List[SampleScore], *, dataset: Dataset | None = None) -> List[AggScore]:
        """Report row posteriors for Bayes@N. Otherwise, average attempts with complete rotation groups equally."""
        row_scores = super().aggregate_scores(sample_scores)
        if self.aggregation == 'bayes_at_n':
            return row_scores

        planned = (
            (sample.metadata for sample in dataset)
            if dataset is not None
            else (score.sample_metadata or {} for score in sample_scores)
        )
        expected = _expected_rotations(planned)
        groups = defaultdict(list)
        for sample in sample_scores:
            try:
                question, rotation = _rotation_key((sample.sample_metadata or {}).get('index'))
            except ValueError:
                # An unreadable review cannot complete its planned group.
                continue
            attempt = sample.generation_index if sample.generation_index is not None else 0
            accuracy = sample.score.value.get('accuracy', sample.score.value.get('acc'))
            groups[question, attempt].append((rotation, accuracy))

        complete_by_attempt: Counter[int] = Counter()
        correct_by_attempt: Counter[int] = Counter()
        for (question, attempt), rows in groups.items():
            required = expected.get(question, [])
            if attempt not in range(self.repeats) or len(required) < 2:
                continue
            # A duplicate cannot replace a missing rotation.
            if sorted(rotation for rotation, _ in rows) != required:
                continue
            if any(value is None for _, value in rows):
                continue
            complete_by_attempt[attempt] += 1
            correct_by_attempt[attempt] += all(value == 1 for _, value in rows)

        complete = complete_by_attempt.total()
        total = len(expected) * self.repeats
        coverage = AggScore(
            metric_name='coverage_score',
            aggregation='mean',
            dimensions=_CIRCULAR_EVAL.dimensions,
            score=complete / total if total else 0.0,
            num=total,
            metadata={'complete_groups': complete, 'incomplete_groups': total - complete},
        )
        if not complete:
            # An unmatched primary selector leaves the report score unavailable.
            return [*row_scores, coverage]
        circular = AggScore(
            metric_name='accuracy',
            aggregation='mean',
            dimensions=_CIRCULAR_EVAL.dimensions,
            score=fmean(correct_by_attempt[attempt] / count for attempt, count in complete_by_attempt.items()),
            num=complete,
            # A pooled count represents the mean only when attempts have equal denominators.
            num_correct=correct_by_attempt.total() if len(set(complete_by_attempt.values())) == 1 else None,
        )
        return [circular, *row_scores, coverage]


@register_benchmark(
    BenchmarkMeta(
        name='cc_bench',
        pretty_name='CCBench',
        tags=[Tags.MULTI_MODAL, Tags.KNOWLEDGE, Tags.MULTIPLE_CHOICE],
        description=f"""
## Overview

CCBench (Chinese Culture Bench) is an extension of MMBench specifically designed to evaluate multimodal models' understanding of Chinese traditional culture. It covers various aspects of Chinese cultural heritage through visual question answering.

## Task Description

- **Task Type**: Visual Multiple-Choice Q&A (Chinese Culture)
- **Input**: Image with question about Chinese culture
- **Output**: Single correct answer letter (A, B, C, or D)
- **Language**: Primarily Chinese content

## Key Features

- Questions about Chinese traditional culture
- Categories: Calligraphy, Painting, Cultural Relics, Food & Clothes
- Historical Figures, Scenery & Building, Sketch Reasoning, Traditional Shows
- Tests cultural knowledge combined with visual understanding
- Extension of the MMBench evaluation framework

## Evaluation Notes

- Default configuration uses **0-shot** evaluation
- Uses Chain-of-Thought (CoT) prompting
- Evaluates on test split
{_CIRCULAR_NOTES}
- Requires both visual perception and cultural knowledge
""",
        dataset_id='lmms-lab/MMBench',
        hf_dataset_id='lmms-lab/MMBench',
        subset_list=['cc'],
        metric_list=['acc'],
        primary_metric=_CIRCULAR_EVAL,
        eval_split='test',
        prompt_template=MULT_CHOICE_PROMPT,
        evaluation_version='v1.3',
    )
)
class CCBenchAdapter(_CircularEvalAdapter):
    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        answers_list: List[str] = [record.get('A', ''), record.get('B', ''), record.get('C', ''), record.get('D', '')]
        input_text = prompt(question=record['question'], choices=answers_list, template=self.prompt_template)
        content_list: List[Content] = [ContentText(text=input_text)]
        image = record.get('image')
        if image:
            image_base64 = bytes_to_base64(image['bytes'], format='jpeg', add_header=True)
            content_list.append(ContentImage(image=image_base64))
        label_answer = record.get('answer')
        return Sample(
            input=[ChatMessageUser(content=content_list)],
            choices=answers_list,
            target=label_answer,
            metadata={
                'question': record['question'],
                'index': record.get('index'),
                'num_choices': len(_valid_choices(answers_list)),
                'category': record.get('category'),
                'source': record.get('source'),
            },
        )


@register_benchmark(
    BenchmarkMeta(
        name='mm_bench',
        pretty_name='MMBench',
        tags=[Tags.MULTI_MODAL, Tags.KNOWLEDGE, Tags.QA],
        description=f"""
## Overview

MMBench is a systematically designed benchmark for evaluating vision-language models across 20 fine-grained ability dimensions. It uses a novel CircularEval strategy and provides both English and Chinese versions for cross-lingual evaluation.

## Task Description

- **Task Type**: Visual Multiple-Choice Q&A
- **Input**: Image with question and 2-4 answer options
- **Output**: Single correct answer letter (A, B, C, or D)
- **Languages**: English (en) and Chinese (cn) subsets

## Key Features

- 20 fine-grained ability dimensions defined
- Systematic evaluation pipeline with CircularEval strategy
- Bilingual support (English and Chinese)
- Questions include hints for context
- Tests perception, reasoning, and knowledge abilities

## Evaluation Notes

- Default configuration uses **0-shot** evaluation
- Uses Chain-of-Thought (CoT) prompting
- Evaluates on dev split
- Two subsets: `cn` (Chinese) and `en` (English)
- Results include category-level breakdown
- Some four-choice questions have only three published rotations. All three count as a complete group.
{_CIRCULAR_NOTES}
""",
        dataset_id='lmms-lab/MMBench',
        hf_dataset_id='lmms-lab/MMBench',
        subset_list=['cn', 'en'],
        metric_list=['acc'],
        primary_metric=_CIRCULAR_EVAL,
        eval_split='dev',
        prompt_template=MULT_CHOICE_PROMPT,
        evaluation_version='v1.4',
    )
)
class MMBenchAdapter(_CircularEvalAdapter):
    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        answers_list: List[str] = [record.get('A', ''), record.get('B', ''), record.get('C', ''), record.get('D', '')]
        answers_list = _valid_choices(answers_list)
        # The dataset stores a missing hint as the string 'nan'; keep only real hints, formatted as in VLMEvalKit.
        hint = record.get('hint')
        question = record['question']
        if hint and hint != 'nan':
            question = f'Hint: {hint}\nQuestion: {question}'
        input_text = prompt(question=question, choices=answers_list, template=self.prompt_template)
        content_list: List[Content] = [ContentText(text=input_text)]
        image = record.get('image')
        if image:
            image_base64 = bytes_to_base64(image['bytes'], format='jpeg', add_header=True)
            content_list.append(ContentImage(image=image_base64))
        label_answer = record.get('answer')
        return Sample(
            input=[ChatMessageUser(content=content_list)],
            choices=answers_list,
            target=label_answer,
            metadata={
                'question': question,
                'index': record.get('index'),
                'num_choices': len(answers_list),
                'category': record.get('category'),
                'source': record.get('source'),
                'L2-category': record.get('L2-category'),
                'comment': record.get('comment'),
                'split': record.get('split'),
            },
        )

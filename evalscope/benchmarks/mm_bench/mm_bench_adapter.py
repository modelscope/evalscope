from collections import Counter, defaultdict
from statistics import fmean
from typing import Any, Dict, List

from evalscope.api.benchmark import BenchmarkMeta, MultiChoiceAdapter
from evalscope.api.benchmark.adapters.vision_language_adapter import ImageChoiceAdapter
from evalscope.api.dataset import Sample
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


def _valid_choices(choices: List[str]) -> List[str]:
    return [choice for choice in choices if choice.strip() and choice != 'nan']


class _CircularEvalAdapter(ImageChoiceAdapter, MultiChoiceAdapter):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if not isinstance(self.shuffle_choices, bool):
            raise ValueError(f'{self.pretty_name} shuffle_choices must be a boolean. Set the seed separately.')
        if self.shuffle_choices:
            raise ValueError(f'{self.pretty_name} CircularEval cannot be combined with shuffle_choices=True.')

    @property
    def primary_metric(self) -> MetricSelector | None:
        """Use the row-level posterior for Bayes@N runs with the default selector."""
        selector = super().primary_metric
        if self.aggregation == 'bayes_at_n' and selector == _CIRCULAR_EVAL:
            return MetricSelector(name='accuracy', aggregation='bayes_at_n')
        return selector

    def aggregate_scores(self, sample_scores: List[SampleScore]) -> List[AggScore]:
        """Report row posteriors for Bayes@N. Otherwise, average attempts with complete rotation groups equally."""
        row_scores = super().aggregate_scores(sample_scores)
        if self.aggregation == 'bayes_at_n':
            return row_scores

        groups = defaultdict(list)
        for sample in sample_scores:
            metadata = sample.sample_metadata or {}
            try:
                rotation, question = divmod(int(metadata['index']), 1_000_000)
            except (KeyError, TypeError, ValueError):
                continue
            attempt = sample.generation_index if sample.generation_index is not None else 0
            accuracy = sample.score.value.get('accuracy', sample.score.value.get('acc'))
            groups[question, attempt].append((rotation, metadata.get('num_choices'), accuracy))

        complete_by_attempt: Counter[int] = Counter()
        correct_by_attempt: Counter[int] = Counter()
        for (_, attempt), rows in groups.items():
            size = len(rows)
            if size not in (2, 3, 4) or any(count != size or value is None for _, count, value in rows):
                continue
            # A duplicate rotation cannot fill a gap left by a limit or a failed review.
            if {rotation for rotation, _, _ in rows} != set(range(size)):
                continue
            complete_by_attempt[attempt] += 1
            correct_by_attempt[attempt] += all(value == 1 for _, _, value in rows)

        complete = complete_by_attempt.total()
        total = len(groups)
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
            num_correct=correct_by_attempt.total(),
        )
        return [circular, *row_scores, coverage]


@register_benchmark(
    BenchmarkMeta(
        name='cc_bench',
        pretty_name='CCBench',
        tags=[Tags.MULTI_MODAL, Tags.KNOWLEDGE, Tags.MULTIPLE_CHOICE],
        description="""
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
- CircularEval scores only complete rotation groups. A group is correct only if every rotation is answered correctly.
  The primary score averages accuracy equally across attempts with complete groups.
- Row accuracy and coverage (the fraction of groups that are complete) are also reported.
- CircularEval cannot be combined with `shuffle_choices=True` because reshuffling can break the choice rotations.
- Requires both visual perception and cultural knowledge
""",
        dataset_id='lmms-lab/MMBench',
        hf_dataset_id='lmms-lab/MMBench',
        subset_list=['cc'],
        metric_list=['acc'],
        primary_metric=_CIRCULAR_EVAL,
        eval_split='test',
        prompt_template=MULT_CHOICE_PROMPT,
        evaluation_version='v1.2',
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
        description="""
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
""",
        dataset_id='lmms-lab/MMBench',
        hf_dataset_id='lmms-lab/MMBench',
        subset_list=['cn', 'en'],
        metric_list=['acc'],
        primary_metric=_CIRCULAR_EVAL,
        eval_split='dev',
        prompt_template=MULT_CHOICE_PROMPT,
        evaluation_version='v1.3',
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

import re
from typing import Any, Dict, List, Literal

import numpy as np
from pydantic import BaseModel

from evalscope.api.benchmark import BenchmarkMeta, DefaultDataAdapter
from evalscope.api.dataset import DataLoader, Dataset, Sample
from evalscope.api.judge import (
    CaseVerdict,
    JudgeCase,
    JudgeContext,
    JudgeDefinition,
    JudgeRequest,
    OutputContract,
    ReducedVerdict,
)
from evalscope.api.messages import ChatMessage, ChatMessageSystem, ChatMessageUser, Content, ContentImage, ContentText
from evalscope.api.metric import AggScore, MetricSelector, SampleScore, Score
from evalscope.api.registry import register_benchmark
from evalscope.constants import ScoringPolicy, Tags
from evalscope.report import Report, ReportGenerator, ReportKey
from evalscope.utils.logger import get_logger

# flake8: noqa

logger = get_logger()


# The judge returns the C/I verdict and its explanation in one JSON object.
class Grade(BaseModel):
    reasoning: str = ''
    verdict: Literal['C', 'I']


GRADE_CONTRACT = OutputContract(schema_model=Grade)

CALIBRATION_METRIC = 'rms_calibration_error'
_BIN_SIZE = 100
_CALIBRATION_ROWS = 'hle_calibration_rows'
_SOURCE_INDEX = 'hle_source_index'


class HLEMeta(BenchmarkMeta):
    def _metric_names(self) -> list[str]:
        # Calibration is a report metric derived from judged accuracy, not a per-answer scorer.
        return [*super()._metric_names(), CALIBRATION_METRIC]


def _calibration_error(rows: list[tuple[int, int, float, float]]) -> float:
    """Return the rounded ratio reported by CAIS HLE's dump_metrics (beta=100, p=2)."""
    # Restore input order before NumPy's argsort: confidence ties can straddle a bin boundary.
    rows.sort(key=lambda row: row[:2])
    confidence = np.array([row[2] for row in rows]) / 100
    correct = np.array([row[3] for row in rows])
    order = np.argsort(confidence)
    count = len(rows)
    squared_error = 0.0
    # The reference omits the final bin, including any remainder, but weights by the full count.
    # https://github.com/centerforaisafety/hle/blob/22ed3074b1e7b134bcbc09028d0ba320839b0655/hle_eval/run_judge_results.py#L97-L126
    for bin_index in range(count // _BIN_SIZE - 1):
        start = bin_index * _BIN_SIZE
        indices = order[start : start + _BIN_SIZE]
        gap = confidence[indices].mean() - correct[indices].mean()
        squared_error += (_BIN_SIZE / count) * np.square(gap)
    return float(round(np.sqrt(squared_error), 2))


SUBSET_LIST = [
    'Biology/Medicine',
    'Chemistry',
    'Computer Science/AI',
    'Engineering',
    'Humanities/Social Science',
    'Math',
    'Physics',
    'Other',
]

ANSWER_TYPE_EXACT_MATCH = 'exactMatch'
ANSWER_TYPE_MULTIPLE_CHOICE = 'multipleChoice'

# System prompt constants
SYSTEM_EXACT_ANSWER = 'Your response should be in the following format:\nExplanation: {your explanation for your final answer}\nExact Answer: {your succinct, final answer}\nConfidence: {your confidence score between 0% and 100% for your answer}'

SYSTEM_MC = 'Your response should be in the following format:\nExplanation: {your explanation for your answer choice}\nAnswer: {your chosen answer}\nConfidence: {your confidence score between 0% and 100% for your answer}'

JUDGE_PROMPT = """Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

[correct_answer]: {correct_answer}

Your judgment must focus only on if there are meaningful differences between [correct_answer] and the [response]. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers match. Explain why the [response] is correct or incorrect based on [correct_answer] in one or two sentences in the JSON reasoning field. Set the JSON verdict field to C for a correct answer or I for an incorrect answer.
"""


@register_benchmark(
    HLEMeta(
        name='hle',
        pretty_name="Humanity's-Last-Exam",
        tags=[Tags.KNOWLEDGE, Tags.QA],
        description="""
## Overview

Humanity's Last Exam (HLE) is a comprehensive language model benchmark consisting of 2,500 questions across a broad range of subjects. Created jointly by the Center for AI Safety and Scale AI, it represents one of the most challenging academic benchmarks available.

## Task Description

- **Task Type**: Expert-Level Question Answering
- **Input**: Question with optional image (14% multimodal)
- **Output**: Answer with explanation and confidence score
- **Domains**: Mathematics (41%), Physics (9%), Biology/Medicine (11%), Computer Science/AI (10%), Humanities (9%), Engineering (4%), Chemistry (7%), Other (9%)

## Key Features

- 2,500 expert-level questions across multiple disciplines
- 14% of questions require multimodal understanding
- 24% multiple-choice, 76% short-answer exact-match
- Questions from various academic and professional domains
- Includes confidence scoring in response format

## Evaluation Notes

- Default evaluation uses the **test** split
- Primary metric: **Accuracy** with LLM judge
- Response format includes: Explanation, Answer, and Confidence (0-100%)
- **Note**: Set `extra_params["include_multi_modal"]` to `False` for text-only models
- Uses a single JSON object with a C/I verdict and reasoning for LLM judge scoring
""",  # noqa: E501
        dataset_id='cais/hle',
        subset_list=SUBSET_LIST,
        metric_list=['acc'],
        primary_metric='acc',
        evaluation_version='v1.1',
        eval_split='test',
        prompt_template='{question}',
        extra_params={
            'include_multi_modal': {
                'type': 'bool',
                'description': 'Include multi-modal (image) questions during evaluation.',
                'value': True,
            }
        },
    )
)
class HLEAdapter(DefaultDataAdapter):
    scoring_policy = ScoringPolicy.JUDGE_ONLY

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.reformat_subset = True
        self.include_multi_modal = self.extra_params.get('include_multi_modal', True)

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        answer_type = record['answer_type']
        system_prompt = SYSTEM_EXACT_ANSWER if answer_type == ANSWER_TYPE_EXACT_MATCH else SYSTEM_MC
        text_content = ContentText(text=record['question'])

        content: List[Content] = [text_content]
        if record['image']:
            image_content = ContentImage(image=record['image'])
            content.append(image_content)

        messages: List[ChatMessage] = [
            ChatMessageSystem(content=system_prompt),
            ChatMessageUser(content=content),
        ]
        return Sample(
            input=messages,
            subset_key=record['category'],
            metadata={
                'uid': record['id'],
                'author_name': record['author_name'],
                'rationale': record['rationale'],
                'raw_subject': record['raw_subject'],
                'category': record['category'],
                'has_image': bool(record['image']),
            },
            target=record['answer'],
        )

    def sample_filter(self, sample):
        if not self.include_multi_modal:
            if sample.metadata is not None and sample.metadata['has_image']:
                return False
        return True

    def load_subset(self, subset: str, data_loader: type[DataLoader]) -> Dataset:
        dataset = super().load_subset(subset, data_loader)
        if isinstance(self.benchmark_meta, HLEMeta):
            # Grouping by subject reindexes each subset, and inference can finish out of order.
            for index, sample in enumerate(dataset):
                sample.metadata[_SOURCE_INDEX] = index
        return dataset

    def aggregate_scores(self, sample_scores: list[SampleScore]) -> list[AggScore]:
        aggregates = super().aggregate_scores(sample_scores)
        if not isinstance(self.benchmark_meta, HLEMeta) or not aggregates:
            return aggregates
        rows = []
        for index, sample in enumerate(sample_scores):
            score = sample.score
            correct = score.value.get('acc', score.value.get('accuracy'))
            if not score.status.is_usable or correct not in (0, 1):
                continue
            confidence = (score.metadata or {}).get('confidence')
            if confidence is None:
                confidence = self._confidence_from_text(score.prediction or '')
            if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 100:
                continue
            fallback = sample.sample_id if isinstance(sample.sample_id, int) else index
            source_index = (sample.sample_metadata or {}).get(_SOURCE_INDEX, fallback)
            rows.append((source_index, sample.generation_index or 0, confidence, correct))
        # Carry the observations once, even when the configured aggregation emits several metrics.
        first = aggregates[0]
        first.metadata = {**(first.metadata or {}), _CALIBRATION_ROWS: rows}
        return aggregates

    def _on_generate_report(self, scores: dict[str, list[AggScore]], model_name: str) -> Report:
        if not isinstance(self.benchmark_meta, HLEMeta):
            return super()._on_generate_report(scores, model_name)
        report_scores = {}
        rows = []
        for subset, aggregates in scores.items():
            report_scores[subset] = list(aggregates)
            if aggregates and _CALIBRATION_ROWS in (aggregates[0].metadata or {}):
                metadata = dict(aggregates[0].metadata)
                rows.extend(metadata.pop(_CALIBRATION_ROWS))
                report_scores[subset][0] = aggregates[0].model_copy(update={'metadata': metadata or None})

        if len(rows) >= _BIN_SIZE:
            calibration = AggScore(
                metric_name=CALIBRATION_METRIC, aggregation='official', score=_calibration_error(rows), num=len(rows)
            )
            # A single selected subject is already the complete cohort.
            subset = next(iter(scores)) if len(scores) == 1 else ReportKey.overall_score
            report_scores.setdefault(subset, []).append(calibration)
        else:
            logger.info(f'HLE calibration error requires at least {_BIN_SIZE} usable judgments (found {len(rows)}).')

        selector = self.primary_metric
        if selector == MetricSelector(name='accuracy'):
            if self.aggregation.startswith('mean_and_'):
                selector = MetricSelector(name='accuracy', aggregation='mean')
            elif self.aggregation == 'bayes_at_n':
                selector = MetricSelector(name='accuracy', aggregation='bayes_at_n')
        return ReportGenerator.generate_report(report_scores, model_name, self, primary_metric=selector)

    def judge_definition(self, context: JudgeContext) -> JudgeDefinition:

        def request(case, placement, completed_cases, judge_context) -> JudgeRequest:
            prompt = (
                JUDGE_PROMPT.format(
                    question=judge_context.task_state.input_text,
                    response=judge_context.filtered_prediction,
                    correct_answer=judge_context.reference,
                )
                + case.output_contract.instruction()
            )
            return JudgeRequest(messages=[ChatMessageUser(content=prompt)])

        def reduce(case_verdicts, judge_context) -> ReducedVerdict:
            return ReducedVerdict(value={'acc': 1.0 if case_verdicts[0].value.verdict == 'C' else 0.0})

        def finalize(score, review, judge_context) -> Score:
            score.metadata['confidence'] = self._confidence_from_text(judge_context.original_prediction)
            return score

        return JudgeDefinition.workflow(
            cases=[JudgeCase(case_id='grade', output_contract=GRADE_CONTRACT)],
            request=request,
            reduce=reduce,
            main_score_name='acc',
            finalize=finalize,
        )

    @staticmethod
    def _confidence_from_text(completion: str) -> int:
        """HLE uses 100 when the evaluated model omits its confidence."""
        match = re.search(r'confidence:\s*(\d+)', completion, re.IGNORECASE)
        return int(match.group(1)) if match else 100

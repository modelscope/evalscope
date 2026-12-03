# Copyright (c) Alibaba, Inc. and its affiliates.
"""Alignment and text rendering from OneIG-Bench."""

from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal, Sequence

from pydantic import BaseModel

from evalscope.api.benchmark import BenchmarkMeta, Text2ImageAdapter
from evalscope.api.judge import (
    CaseVerdict,
    JudgeCase,
    JudgeContext,
    JudgeDefinition,
    JudgeRequest,
    JudgeReview,
    OutputContract,
    Placement,
    ReducedVerdict,
)
from evalscope.api.messages import ChatMessageUser, ContentImage, ContentText
from evalscope.api.metric import AggScore, MetricSelector, SampleScore, Score
from evalscope.api.registry import register_benchmark
from evalscope.constants import FileConstants, ScoreStatus, ScoringPolicy, Tags

from .oneig_scoring import text_counts, text_score

_ALIGNMENT = 'oneig_alignment_score'
_TEXT = 'oneig_text_score'
_TEXT_COUNTS = 'oneig_text_counts'


class _Answer(BaseModel):
    answer: Literal['Yes', 'No']


class _Transcript(BaseModel):
    text: str


_ANSWER = OutputContract(schema_model=_Answer, allow_json_fences=True)
_TRANSCRIPT = OutputContract(schema_model=_Transcript, allow_json_fences=True)
_OCR_PROMPT = (
    'Transcribe all visible text in reading order, without repeats. Return an empty string if there is no text.'
)


@register_benchmark(
    BenchmarkMeta(
        name='oneig_bench',
        pretty_name='OneIG-Bench',
        paper_url='https://arxiv.org/abs/2506.07977',
        dataset_id='evalscope/OneIG-Bench',
        dataset_revision='bfc156067cc25d313ab191918438644599f035de',
        description="""
## Overview

OneIG-Bench measures prompt alignment and text rendering in generated images.

## Task Description

- **Task Type**: Text-to-image generation
- **Input**: An English or Chinese prompt
- **Output**: A generated image
- **Domain**: Anime, portraits, objects, and rendered text

## Key Features

- 695 Alignment and 200 Text prompts per language. Other OneIG dimensions and multilingual cultural prompts are outside this integration.

## Evaluation Notes

- Configure a vision judge with `--judge`. The official judge is Qwen2.5-VL-7B; results depend on the judge.
- Alignment checks parent answers before crediting dependent questions, then averages the image scores.
- Text combines edit distance, exact matches, and word or character accuracy separately for English and Chinese.
""",
        tags=[Tags.TEXT_TO_IMAGE],
        subset_list=['en_alignment', 'en_text', 'zh_alignment', 'zh_text'],
        metric_list=[_ALIGNMENT, _TEXT],
        primary_metric=MetricSelector(name=_ALIGNMENT, aggregation='mean', dimensions={'scope': 'overall'}),
        few_shot_num=0,
        train_split=None,
        eval_split='test',
        evaluation_version='v1.0',
    )
)
class OneIGBenchAdapter(Text2ImageAdapter):
    """Score the two OneIG-Bench dimensions through the standard vision judge."""

    scoring_policy = ScoringPolicy.JUDGE_ONLY
    doc_eval_type = 'text2image'
    _suppress_doc_sample_example = True

    def judge_definition(self, context: JudgeContext) -> JudgeDefinition:
        """Ask about alignment or transcribe the generated image, according to the sample."""
        metadata = context.task_state.metadata or {}
        image_path = metadata.get(FileConstants.IMAGE_PATH, '')
        questions = metadata.get('questions') or []
        reference = metadata.get('reference_text')
        if not Path(image_path).is_file() or not (questions or reference):
            reason = 'OneIG-Bench requires a generated image and a scoring reference.'
            return JudgeDefinition.skip(Score(status=ScoreStatus.EXCLUDED, explanation=reason), reason=reason)

        if questions:
            cases = [JudgeCase(case_id=str(q['id']), output_contract=_ANSWER, metadata=q) for q in questions]
        else:
            cases = [JudgeCase(case_id='ocr', output_contract=_TRANSCRIPT, metadata={'text': _OCR_PROMPT})]

        def request(
            case: JudgeCase, placement: Placement, completed: Sequence[CaseVerdict], context: JudgeContext
        ) -> JudgeRequest:
            prompt = case.metadata['text'] + case.output_contract.instruction()
            return JudgeRequest(
                messages=[ChatMessageUser(content=[ContentImage(image=image_path), ContentText(text=prompt)])]
            )

        def reduce(verdicts: Sequence[CaseVerdict], context: JudgeContext) -> ReducedVerdict:
            if questions:
                answers = {v.metadata['id']: v.value.answer == 'Yes' for v in verdicts}
                # The official evaluator checks each parent's raw answer, even when that parent's own score was zeroed.
                correct = sum(answers[q['id']] and all(answers[parent] for parent in q['parents']) for q in questions)
                return ReducedVerdict(value={_ALIGNMENT: correct / len(questions)})
            return ReducedVerdict(value=text_counts(reference, verdicts[0].value.text))

        def finalize(score: Score, review: JudgeReview, context: JudgeContext) -> Score:
            score.prediction = score.extracted_prediction = image_path
            if not questions and score.value:
                score.metadata[_TEXT_COUNTS] = score.value
                score.value = {_TEXT: text_score(score.value, 1, metadata['language'])}
            return score

        return JudgeDefinition.workflow(
            cases=cases,
            request=request,
            reduce=reduce,
            main_score_name=_ALIGNMENT if questions else _TEXT,
            finalize=finalize,
        )

    def aggregate_scores(self, sample_scores: list[SampleScore]) -> list[AggScore]:
        """Keep Alignment's image mean and calculate Text scores from pooled counts."""
        aggregates = super().aggregate_scores([sample for sample in sample_scores if _ALIGNMENT in sample.score.value])
        by_language: dict[str, list[SampleScore]] = defaultdict(list)
        for sample in sample_scores:
            if _TEXT in sample.score.value:
                by_language[sample.sample_metadata['language']].append(sample)

        for language, samples in by_language.items():
            counts = Counter()
            for sample in samples:
                counts.update(sample.score.metadata[_TEXT_COUNTS])
            aggregates.append(
                AggScore(
                    metric_name=_TEXT,
                    aggregation='mean',
                    dimensions={'language': language},
                    score=text_score(counts, len(samples), language),
                    num=len(samples),
                    ids=[sample.sample_id for sample in samples],
                )
            )
        return aggregates

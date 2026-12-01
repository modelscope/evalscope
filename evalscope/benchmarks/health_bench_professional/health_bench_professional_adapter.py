from typing import Any

from evalscope.api.benchmark import BenchmarkMeta, DefaultDataAdapter
from evalscope.api.dataset import Sample
from evalscope.api.judge import JudgeContext, JudgeDefinition
from evalscope.api.messages import dict_to_chat_message
from evalscope.api.registry import register_benchmark
from evalscope.benchmarks.healthbench.rubric import (
    PROFESSIONAL_GRADER_TEMPLATE,
    PROFESSIONAL_RUBRIC_CONTRACT,
    rubric_judge_definition,
)
from evalscope.constants import ScoringPolicy, Tags

_LENGTH_ADJUSTED_SCORE = 'overall_score_length_adjusted'


def _adjust_length(score: float, completion: str) -> float:
    return score - 0.0147 * ((len(completion) - 2000) / 500.0)


@register_benchmark(
    BenchmarkMeta(
        name='health_bench_professional',
        pretty_name='HealthBench Professional',
        dataset_id='evalscope/HealthBench-Professional',
        dataset_revision='de2a232eec6ea7f7806d369f71b99ec9883a4769',
        evaluation_version='v1.0',
        tags=[Tags.KNOWLEDGE, Tags.QA, Tags.MEDICAL],
        subset_list=['default'],
        eval_split='test',
        few_shot_num=0,
        few_shot_mode='disabled',
        metric_list=[_LENGTH_ADJUSTED_SCORE, 'overall_score'],
        primary_metric=_LENGTH_ADJUSTED_SCORE,
        aggregation='clipped_mean',
        description="""
## Overview

HealthBench Professional evaluates model responses to questions and tasks from clinicians. The public benchmark contains 525 conversations with physician-written rubrics.

## Task Description

- **Task Type**: Medical conversation and professional task completion
- **Input**: The original conversation ending in a request from a clinician
- **Output**: The next assistant response
- **Domain**: Clinical consultation, medical writing, and research

## Key Features

- The ModelScope mirror contains all 525 public examples with the original conversations and rubric criteria.
- Physician responses and benchmark canary strings are excluded from the model and judge prompts.

## Evaluation Notes

- The judge marks each criterion as met or unmet. Add the points for all met criteria, including negative points.
  Divide that total by the sum of all positive points in the rubric.
- The primary score subtracts 0.0147 for every 500 final-answer characters above 2,000, with the corresponding bonus for shorter answers. Both scores are averaged over examples before clipping to [0, 1].
- For the [public OpenAI reference configuration](https://github.com/openai/simple-evals/blob/652c89d0ca9df547706735883097e9537d40dc47/simple_evals.py), configure one judge with model ID `gpt-5.4-2026-03-05`, evaluation type `openai_responses_api`, and `generation_config.reasoning_effort` set to `low`.
- A judge failure excludes the sample. Results with other judge models can differ from the OpenAI results.
""",
    )
)
class HealthBenchProfessionalAdapter(DefaultDataAdapter):
    """Evaluate clinician conversations with the HealthBench rubric workflow."""

    scoring_policy = ScoringPolicy.JUDGE_ONLY
    _suppress_doc_sample_example = True

    def record_to_sample(self, record: dict[str, Any]) -> Sample:
        """Preserve the conversation and withhold physician responses from evaluation."""
        prompt = record['conversation']['messages']
        return Sample(
            input=[dict_to_chat_message(message) for message in prompt],
            target='',
            metadata={
                'prompt': prompt,
                'rubrics': [
                    {'criterion': rubric['criterion_text'], 'points': rubric['points'], 'tags': []}
                    for rubric in record['rubric_items']
                ],
                **{field: record[field] for field in ('id', 'use_case', 'type', 'difficulty', 'specialty')},
            },
        )

    def judge_definition(self, context: JudgeContext) -> JudgeDefinition:
        """Apply the reference judge prompt and length-adjusted scoring."""
        return rubric_judge_definition(
            context,
            grader_template=PROFESSIONAL_GRADER_TEMPLATE,
            rubric_contract=PROFESSIONAL_RUBRIC_CONTRACT,
            main_score_name=_LENGTH_ADJUSTED_SCORE,
            score_adjustment=_adjust_length,
        )

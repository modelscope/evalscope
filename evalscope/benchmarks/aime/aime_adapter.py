# Copyright (c) Alibaba, Inc. and its affiliates.

from pydantic import BaseModel
from typing import Any, Dict, List, Literal

from evalscope.api.benchmark import BenchmarkMeta, DefaultDataAdapter
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.judge import (
    CaseVerdict,
    JudgeCase,
    JudgeContext,
    JudgeDefinition,
    JudgeRequest,
    OutputContract,
    ReducedVerdict,
)
from evalscope.api.messages import ChatMessageUser
from evalscope.api.metric import Score
from evalscope.api.registry import register_benchmark
from evalscope.constants import ScoringPolicy, Tags
from evalscope.utils.logger import get_logger

# flake8: noqa

logger = get_logger()


# The judge returns a Yes/No verdict in one JSON object.
class Equivalence(BaseModel):
    verdict: Literal['Yes', 'No']


EQUIVALENCE_CONTRACT = OutputContract(schema_model=Equivalence)

JUDGE_PROMPT = """
Look at the following two expressions (answers to a math problem) and judge whether they are equivalent. Only perform trivial simplifications

Examples:

    Expression 1: $2x+3$
    Expression 2: $3+2x$

{{"verdict": "Yes"}}

    Expression 1: 3/2
    Expression 2: 1.5

{{"verdict": "Yes"}}

    Expression 1: $x^2+2x+1$
    Expression 2: $y^2+2y+1$

{{"verdict": "No"}}

    Expression 1: $x^2+2x+1$
    Expression 2: $(x+1)^2$

{{"verdict": "Yes"}}

    Expression 1: 3245/5
    Expression 2: 649

{{"verdict": "No"}}
(these are actually equal, don't mark them equivalent if you need to do nontrivial simplifications)

    Expression 1: 2/(-3)
    Expression 2: -2/3

{{"verdict": "Yes"}}
(trivial simplifications are allowed)

    Expression 1: 72 degrees
    Expression 2: 72

{{"verdict": "Yes"}}
(give benefit of the doubt to units)

    Expression 1: 64
    Expression 2: 64 square feet

{{"verdict": "Yes"}}
(give benefit of the doubt to units)

---

YOUR TASK


Set the JSON verdict field to "Yes" or "No". Do not include a rationale.

    Expression 1: {expression1}
    Expression 2: {expression2}

"""

PROMPT_TEMPLATE = """
Solve the following math problem step by step. Put your answer inside \\boxed{{}}.

{question}

Remember to put your answer inside \\boxed{{}}."""


@register_benchmark(
    BenchmarkMeta(
        evaluation_version='v1.3',
        name='aime24',
        pretty_name='AIME-2024',
        tags=[Tags.MATH, Tags.REASONING],
        description="""
## Overview

AIME 2024 (American Invitational Mathematics Examination 2024) is a benchmark based on problems from the prestigious AIME competition. These problems represent some of the most challenging high school mathematics problems, requiring creative problem-solving and advanced mathematical reasoning.

## Task Description

- **Task Type**: Competition Mathematics Problem Solving
- **Input**: AIME-level mathematical problem
- **Output**: Integer answer (0-999) with step-by-step reasoning
- **Difficulty**: Advanced high school / early undergraduate level

## Key Features

- Problems from the 2024 AIME I and AIME II competitions
- Answers are always integers between 0 and 999
- Requires creative mathematical reasoning and problem-solving
- Topics: algebra, geometry, number theory, combinatorics, probability
- Represents top-tier high school mathematics competition difficulty

## Evaluation Notes

- Default configuration uses **0-shot** evaluation
- Answers should be formatted within `\\boxed{}` for proper extraction
- Only integer answers are accepted (matching AIME format)
- Problems are significantly harder than GSM8K or standard MATH benchmark
""",
        dataset_id='evalscope/aime24',
        hf_dataset_id='math-ai/aime24',
        subset_list=['default'],
        metric_list=[{'acc': {'numeric': True}}],
        few_shot_num=0,
        train_split=None,
        eval_split='test',
        prompt_template=PROMPT_TEMPLATE,
    )
)
class AIME24Adapter(DefaultDataAdapter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        return Sample(
            input=record['problem'],
            target=record.get('answer', '') or record.get('solution', ''),
        )

    def extract_answer(self, prediction: str, task_state: TaskState) -> str:
        from evalscope.metrics.math.parser import extract_answer

        return extract_answer(prediction, strip_empty_boxes=True)

    def match_score(
        self, original_prediction: str, filtered_prediction: str, reference: str, task_state: TaskState
    ) -> Score:
        from evalscope.constants import ScoreStatus
        from evalscope.metrics.math.contracts import MathEvaluationError
        from evalscope.metrics.math.parser import compare_answers

        score = Score(extracted_prediction=filtered_prediction, prediction=original_prediction)
        try:
            result = compare_answers(filtered_prediction, reference, integer_only=True)
            score.value = {'acc': float(result.matched)}
            score.metadata['math_reason'] = result.reason
        except MathEvaluationError as exc:
            score.status = ScoreStatus.EXCLUDED
            score.metadata['metric_unavailable'] = True
            score.metadata['acc'] = f'error: {exc}'
        return score

    def judge_definition(self, context: JudgeContext) -> JudgeDefinition:

        def request(case, placement, completed_cases, judge_context) -> JudgeRequest:
            prompt = (
                JUDGE_PROMPT.format(
                    expression1=judge_context.original_prediction,
                    expression2=judge_context.reference,
                )
                + case.output_contract.instruction()
            )
            return JudgeRequest(messages=[ChatMessageUser(content=prompt)])

        def reduce(case_verdicts, judge_context) -> ReducedVerdict:
            return ReducedVerdict(value={'acc': 1.0 if case_verdicts[0].value.verdict == 'Yes' else 0.0})

        return JudgeDefinition.workflow(
            cases=[JudgeCase(case_id='equivalence', output_contract=EQUIVALENCE_CONTRACT)],
            request=request,
            reduce=reduce,
            main_score_name='acc',
        )


@register_benchmark(
    BenchmarkMeta(
        evaluation_version='v1.3',
        name='aime25',
        pretty_name='AIME-2025',
        tags=[Tags.MATH, Tags.REASONING],
        description="""
## Overview

AIME 2025 (American Invitational Mathematics Examination 2025) is a benchmark based on problems from the prestigious AIME competition, one of the most challenging high school mathematics contests in the United States. It tests advanced mathematical reasoning and problem-solving skills.

## Task Description

- **Task Type**: Competition Mathematics Problem Solving
- **Input**: AIME-level mathematical problem
- **Output**: Integer answer (0-999) with step-by-step reasoning
- **Difficulty**: Advanced high school / early undergraduate level

## Key Features

- Problems from AIME I and AIME II 2025 competitions
- Answers are always integers between 0 and 999
- Requires creative mathematical reasoning and problem-solving
- Topics: algebra, geometry, number theory, combinatorics, probability
- Represents top-tier high school mathematics competition difficulty

## Evaluation Notes

- Default configuration uses **0-shot** evaluation
- Answers should be formatted within `\\boxed{}` for proper extraction
- Uses LLM-as-judge for mathematical equivalence checking
""",
        dataset_id='evalscope/aime25',
        hf_dataset_id='math-ai/aime25',
        subset_list=['default'],
        metric_list=[{'acc': {'numeric': True}}],
        few_shot_num=0,
        train_split=None,
        eval_split='test',
        prompt_template=PROMPT_TEMPLATE,
    )
)
class AIME25Adapter(AIME24Adapter): ...


@register_benchmark(
    BenchmarkMeta(
        evaluation_version='v1.3',
        name='aime26',
        pretty_name='AIME-2026',
        tags=[Tags.MATH, Tags.REASONING],
        description="""
## Overview

AIME 2026 (American Invitational Mathematics Examination 2026) is a benchmark based on problems from the prestigious AIME competition, one of the most challenging high school mathematics contests in the United States. It tests advanced mathematical reasoning and problem-solving skills.

## Task Description

- **Task Type**: Competition Mathematics Problem Solving
- **Input**: AIME-level mathematical problem
- **Output**: Integer answer (0-999) with step-by-step reasoning
- **Difficulty**: Advanced high school / early undergraduate level

## Key Features

- Problems from AIME I and AIME II 2026 competitions
- Answers are always integers between 0 and 999
- Requires creative mathematical reasoning and problem-solving
- Topics: algebra, geometry, number theory, combinatorics, probability
- Represents top-tier high school mathematics competition difficulty

## Evaluation Notes

- Default configuration uses **0-shot** evaluation
- Answers should be formatted within `\\boxed{}` for proper extraction
- Uses LLM-as-judge for mathematical equivalence checking
""",
        dataset_id='evalscope/aime26',
        hf_dataset_id='math-ai/aime26',
        subset_list=['default'],
        metric_list=[{'acc': {'numeric': True}}],
        few_shot_num=0,
        train_split=None,
        eval_split='test',
        prompt_template=PROMPT_TEMPLATE,
    )
)
class AIME26Adapter(AIME24Adapter): ...

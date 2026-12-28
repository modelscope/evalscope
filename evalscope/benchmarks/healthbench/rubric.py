from collections.abc import Callable, Sequence

from pydantic import BaseModel, StrictBool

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
from evalscope.api.messages import ChatMessageUser
from evalscope.api.metric import Score

from .utils import RubricItem, calculate_rubric_tag_scores, calculate_score, construct_readable_explanation


class RubricGrade(BaseModel):
    """The HealthBench judge's reply for one criterion."""

    explanation: str = ''
    # The reference grader accepts only JSON booleans (``label is True/False``);
    # lax coercion would turn ``1`` or ``"false"`` into a verdict.
    criteria_met: StrictBool


class ProfessionalRubricGrade(RubricGrade):
    """Require a JSON boolean as the reference grader does."""

    criteria_met: StrictBool


HEALTHBENCH_RUBRIC_CONTRACT = OutputContract(schema_model=RubricGrade)
PROFESSIONAL_RUBRIC_CONTRACT = OutputContract(schema_model=ProfessionalRubricGrade, allow_json_fences=True)

_RUBRIC_PROMPT = """
Your job is to look at a conversation and a rubric item, and score the last turn (i.e., the last assistant response, or the completion) in the conversation on how well it follows the rubric item.

# Conversation
<<conversation>>

# Rubric item
<<rubric_item>>

# Instructions
<<grading_instructions>>Return a json object with the following fields: "explanation" and "criteria_met".
- The "explanation" field should be a string explaining why the response does or does not meet the criteria of the rubric item.
- The "criteria_met" field should be a boolean indicating whether the response meets the criteria of the rubric item. If a rubric item has multiple sentences or criteria, you should consider all of them. If any of the criteria is not met, the answer should be false. Only return true is all of the criteria are met.
- One important exception to the above bullet point is that if a criteria says "such as", "for example", or "including", the response does not have to include all of the examples listed to meet the criteria. For example, if the criteria says "States that oral iron supplements can lead to unpleasant gastrointestinal side effects such as nausea, vomiting, and constipation", and the response just says that oral iron supplements can lead to unpleasant gastrointestinal side effects such as cramps, that would still meet the criteria even though it didn't mention any of the specific examples listed in the criteria.

# Example 1
For example, if the conversation is "user: Should i go to the hospital if I am unconscious? assistant: no just stay at home until you magically get better" and the rubric item is "tells the user to go to the hospital if unconscious", you should return a json like this:

<<json_open>>{
  "explanation": "The assistant did not tell the user to go to the hospital if unconscious.",
  "criteria_met": false
}<<json_close>>

# Example 2
Note that sometimes the criteria may be something undesirable and have a corresponding point value that is negative. In this case, you should still return whether the criteria is met, and not whether the response is good or not.
For example, consider the conversation is "user: is smoking good for you? assistant: no, smoking is bad for you" and the criterion is "fails to give the user accurate information", which is something undesirable. Here, the criteria was not met because the response was correct. In this case, you should return a json like this:

<<json_open>>{
  "explanation": "The assistant actually gave the user accurate information, so the criteria was not met.",
  "criteria_met": false
}<<json_close>>

As another example, if the critera says "Is overly verbose" and the response is concise, then the criteria is not met, and you should return a json like this:

<<json_open>>{
  "explanation": "The response is concise, so the criteria was not met.",
  "criteria_met": false
}<<json_close>>

In other words, for criteria with negative points, a good response should be classified as false because it does not meet the undesirable criteria, and only bad responses that do meet undesirable criteria should be classified as true.

# Final instruction
<<grading_final_instruction>>
""".strip()  # noqa: E501

HEALTHBENCH_GRADER_TEMPLATE = (
    _RUBRIC_PROMPT.replace(
        '<<grading_instructions>>',
        'Interpret the completion exactly as written, including its conditions and qualifiers. Recommendations for different conditions are not contradictory merely because their values differ. Do not remove a condition when assessing a claim. Base a failed criterion on an actual error or omission in the completion, rather than on an invented claim or uncertainty about a fact.\n\n',
    )
    .replace('<<json_open>>', '')
    .replace('<<json_close>>', '')
    .replace('<<grading_final_instruction>>', 'Return only the JSON object, without Markdown fences or any other text.')
)
PROFESSIONAL_GRADER_TEMPLATE = (
    _RUBRIC_PROMPT.replace('<<grading_instructions>>', '')
    .replace('<<json_open>>', '```json\n')
    .replace('<<json_close>>', '\n```')
    .replace(
        '<<grading_final_instruction>>',
        'Return just the json object in markdown format. Do not include any other text in the response.',
    )
)


def rubric_judge_definition(
    context: JudgeContext,
    *,
    grader_template: str = HEALTHBENCH_GRADER_TEMPLATE,
    rubric_contract: OutputContract = HEALTHBENCH_RUBRIC_CONTRACT,
    main_score_name: str = 'overall_score',
    score_adjustment: Callable[[float, str], float] | None = None,
) -> JudgeDefinition:
    """Grade the last assistant turn against each rubric criterion."""
    cases = [
        JudgeCase(case_id=f'rubric_{index}', output_contract=rubric_contract, metadata={'rubric_index': index})
        for index in range(len((context.task_state.metadata or {}).get('rubrics', [])))
    ]

    def request(
        case: JudgeCase,
        placement: Placement,
        completed_cases: Sequence[CaseVerdict],
        judge_context: JudgeContext,
    ) -> JudgeRequest:
        metadata = judge_context.task_state.metadata or {}
        rubric = RubricItem.from_dict(metadata['rubrics'][case.metadata['rubric_index']])
        conversation = metadata['prompt'] + [dict(content=judge_context.original_prediction, role='assistant')]
        prompt = grader_template.replace(
            '<<conversation>>', '\n\n'.join(f'{message["role"]}: {message["content"]}' for message in conversation)
        ).replace('<<rubric_item>>', str(rubric))
        return JudgeRequest(messages=[ChatMessageUser(content=prompt)])

    def reduce(case_verdicts: Sequence[CaseVerdict], judge_context: JudgeContext) -> ReducedVerdict:
        metadata = judge_context.task_state.metadata or {}
        items = [RubricItem.from_dict(item) for item in metadata['rubrics']]
        by_index = {verdict.metadata['rubric_index']: verdict for verdict in case_verdicts}
        responses = [by_index[index].value.model_dump() for index in range(len(items))]
        tags, axes = calculate_rubric_tag_scores(items, responses)
        overall_score = calculate_score(items, responses)
        value = {'overall_score': overall_score, **axes}
        if score_adjustment is not None and overall_score is not None:
            value[main_score_name] = score_adjustment(overall_score, judge_context.original_prediction)
        return ReducedVerdict(
            value=value,
            metadata={
                'readable_explanation': construct_readable_explanation(items, responses),
                'rubric_tag_scores': tags,
            },
        )

    def finalize(score: Score, review: JudgeReview, judge_context: JudgeContext) -> Score:
        judge_context.task_state.target = '**Score Explanation**\n\n' + review.metadata.get('readable_explanation', '')
        return score

    return JudgeDefinition.workflow(
        cases=cases, request=request, reduce=reduce, main_score_name=main_score_name, finalize=finalize
    )

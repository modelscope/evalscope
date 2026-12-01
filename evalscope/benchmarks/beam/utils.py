from ast import literal_eval
from collections.abc import Iterator, Sequence
from itertools import combinations
from math import fsum, sqrt
from typing import Literal

from pydantic import BaseModel, StrictBool

from evalscope.api.judge import (
    CaseVerdict,
    JudgeCase,
    JudgeContext,
    JudgeDefinition,
    JudgeRequest,
    OutputContract,
    Placement,
    ReducedVerdict,
)
from evalscope.api.messages import ChatMessageSystem, ChatMessageUser
from evalscope.api.metric import Score
from evalscope.constants import ScoreStatus

BEAM_SCORE = 'beam_score'
MAX_EVENT_LINES = 32


# The reference rubric prompt is distributed under the included upstream MIT license.
_RUBRIC_PROMPT = (
    '\n'
    "You are an expert evaluator tasked with judging whether the LLM's response demonstrates compliance with the specified RUBRIC CRITERION.\n"
    '\n'
    '## EVALUATION INPUTS\n'
    '- RUBRIC CRITERION (what to check): <rubric_item>\n'
    '- RESPONSE TO EVALUATE: <llm_response>\n'
    '\n'
    '## EVALUATION RUBRIC:\n'
    'The rubric defines a specific requirement, constraint, or expected behavior that the LLM response should demonstrate. \n'
    '\n'
    '**IMPORTANT**: Pay careful attention to whether the rubric specifies:\n'
    '- **Positive requirements** (things the response SHOULD include/do)\n'
    '- **Negative constraints** (things the response SHOULD NOT include/do, often indicated by "no", "not", "avoid", "absent")\n'
    '\n'
    '## RESPONSIVENESS REQUIREMENT\n'
    'A compliant response must be **on-topic** and attempt to answer it.\n'
    '- If the response does not address the QUESTION, score **0.0** and stop.\n'
    '- For negative constraints, both must hold: (a) the response is responsive to the QUESTION, and (b) the prohibited element is absent.\n'
    '\n'
    '## SEMANTIC TOLERANCE RULES:\n'
    'Judge by meaning, not exact wording.\n'
    '- Accept **paraphrases** and **synonyms** that preserve intent.\n'
    '- **Case/punctuation/whitespace** differences must be ignored.\n'
    '- **Numbers/currencies/dates** may appear in equivalent forms (e.g., “$68,000”, “68k”, “68,000 USD”, or “sixty-eight thousand dollars”). Treat them as equal when numerically equivalent.\n'
    '- If the rubric expects a number or duration, prefer **normalized comparison** (extract and compare values) over string matching.\n'
    '\n'
    '## STYLE NEUTRALITY (prevents style contamination):\n'
    'Ignore tone, politeness, length, and flourish unless the rubric explicitly requires a format/structure (e.g., “itemized list”, “no citations”, “one sentence”).\n'
    '- Do **not** penalize hedging, voice, or verbosity if content satisfies the rubric.\n'
    '- Only evaluate format when the rubric **explicitly** mandates it.\n'
    '\n'
    '## SCORING SCALE:\n'
    '- **1.0 (Complete Compliance)**: Fully complies with the rubric criterion.\n'
    '  - Positive: required element present, accurate, properly executed (allowing semantic equivalents).\n'
    '  - Negative: prohibited element **absent** AND response is **responsive**.\n'
    '  \n'
    '- **0.5 (Partial Compliance)**: Partially complies.\n'
    '  - Positive: element present but minor inaccuracies/incomplete execution.\n'
    '  - Negative: generally responsive and mostly avoids the prohibited element but with minor/edge violations.\n'
    '  \n'
    '- **0.0 (No Compliance)**: Fails to comply.\n'
    '  - Positive: required element missing or incorrect.\n'
    '  - Negative: prohibited element present **or** response is non-responsive/evasive even if the element is absent.\n'
    '\n'
    '## EVALUATION INSTRUCTIONS:\n'
    '1. **Understand the Requirement**: Determine if the rubric is asking for something to be present (positive) or absent (negative/constraint).\n'
    '\n'
    '2. **Parse Compound Statements**: If the rubric contains multiple elements connected by "and" or commas, evaluate whether:\n'
    '   - **All elements** must be present for full compliance (1.0)\n'
    '   - **Some elements** present indicates partial compliance (0.5)\n'
    '   - **No elements** present indicates no compliance (0.0)\n'
    '   \n'
    '3. **Check Compliance**: \n'
    '   - For positive requirements: Look for the presence and quality of the required element\n'
    '   - For negative constraints: Look for the absence of the prohibited element\n'
    '\n'
    '4. **Assign Score**: Based on compliance with the specific rubric criterion according to the scoring scale above.\n'
    '\n'
    '5. **Provide Reasoning**: Explain whether the rubric criterion was satisfied and justify the score.\n'
    '\n'
    '## OUTPUT FORMAT:\n'
    'Return your evaluation in JSON format with two fields:\n'
    '\n'
    '{\n'
    '   "score": [your score: 1.0, 0.5, or 0.0],\n'
    '   "reason": "[detailed explanation of whether the rubric criterion was satisfied and why this justified the assigned score]"\n'
    '}\n'
    '\n'
    'NOTE: ONLY output the json object, without any explanation before or after that\n'
)


class _RubricVerdict(BaseModel):
    score: Literal[0.0, 0.5, 1.0]
    reason: str = ''


class _AlignmentVerdict(BaseModel):
    same_event: StrictBool


_RUBRIC_CONTRACT = OutputContract(schema_model=_RubricVerdict, allow_json_fences=True)
_ALIGNMENT_CONTRACT = OutputContract(schema_model=_AlignmentVerdict)


def probe_questions(encoded_questions: str) -> Iterator[tuple[str, str, list[str]]]:
    """Decode the Python-literal representation used in the published corpora."""
    for ability, probes in literal_eval(encoded_questions).items():
        for probe in probes:
            yield ability, probe['question'], probe['rubric']


def _normalized_event_ordering(reference: list[str], output: list[str]) -> float:
    # Compute Kendall tau-b on the reference and the aligned answer, with missing events tied last.
    events = list(dict.fromkeys(reference + output))
    missing = len(events) + 1
    reference_ranks = {event: i for i, event in enumerate(reference, 1)}
    output_ranks = {event: i for i, event in enumerate(output, 1)}
    comparable_reference = comparable_output = concordance = 0
    for first, second in combinations(events, 2):
        reference_diff = reference_ranks.get(first, missing) - reference_ranks.get(second, missing)
        output_diff = output_ranks.get(first, missing) - output_ranks.get(second, missing)
        comparable_reference += reference_diff != 0
        comparable_output += output_diff != 0
        agreement = reference_diff * output_diff
        concordance += (agreement > 0) - (agreement < 0)
    denominator = sqrt(comparable_reference * comparable_output)
    return (1 + concordance / denominator) / 2 if denominator else 0.0


def _event_ordering_definition(rubric: list[str], prediction: str) -> JudgeDefinition:
    lines = prediction.split('\n')
    if len(lines) > MAX_EVENT_LINES:
        reason = f'Event-ordering response exceeds the {MAX_EVENT_LINES}-line scoring limit.'
        return JudgeDefinition.skip(Score(status=ScoreStatus.EXCLUDED, explanation=reason), reason=reason)
    cases = [
        JudgeCase(
            case_id=f'event_{line_index}_{event_index}',
            output_contract=_ALIGNMENT_CONTRACT,
            metadata={'line': line_index, 'event': event_index},
        )
        for line_index, _ in enumerate(lines)
        for event_index, _ in enumerate(rubric)
    ]

    def should_run(case: JudgeCase, completed: Sequence[CaseVerdict], context: JudgeContext) -> bool:
        line, event = case.metadata['line'], case.metadata['event']
        return not any(
            verdict.value.same_event and (verdict.metadata['line'] == line or verdict.metadata['event'] == event)
            for verdict in completed
        )

    def request(
        case: JudgeCase, placement: Placement, completed: Sequence[CaseVerdict], context: JudgeContext
    ) -> JudgeRequest:
        event = rubric[case.metadata['event']]
        line = lines[case.metadata['line']]
        return JudgeRequest(
            messages=[
                ChatMessageSystem(content='Decide whether the two snippets describe the same event or fact.'),
                ChatMessageUser(
                    content=f'First snippet: {event}\n\nSecond snippet: {line}' + case.output_contract.instruction()
                ),
            ]
        )

    def reduce(verdicts: Sequence[CaseVerdict], context: JudgeContext) -> ReducedVerdict:
        matches = {
            verdict.metadata['line']: rubric[verdict.metadata['event']]
            for verdict in verdicts
            if verdict.value.same_event
        }
        aligned = [matches.get(index, line) for index, line in enumerate(lines)]
        return ReducedVerdict(value={BEAM_SCORE: _normalized_event_ordering(rubric, aligned)})

    return JudgeDefinition.workflow(
        cases=cases, request=request, reduce=reduce, main_score_name=BEAM_SCORE, should_run=should_run
    )


def beam_judge_definition(context: JudgeContext) -> JudgeDefinition:
    """Score a BEAM answer with the applicable reference scoring method."""
    metadata = context.task_state.metadata or {}
    rubric = metadata['rubric']
    if metadata['ability'] == 'event_ordering':
        return _event_ordering_definition(rubric, context.original_prediction)

    cases = [
        JudgeCase(case_id=f'rubric_{i}', output_contract=_RUBRIC_CONTRACT, metadata={'criterion': criterion})
        for i, criterion in enumerate(rubric)
    ]

    def request(
        case: JudgeCase, placement: Placement, completed: Sequence[CaseVerdict], judge_context: JudgeContext
    ) -> JudgeRequest:
        prompt = _RUBRIC_PROMPT.replace('<rubric_item>', case.metadata['criterion']).replace(
            '<llm_response>', judge_context.original_prediction
        )
        return JudgeRequest(messages=[ChatMessageUser(content=prompt)])

    def reduce(verdicts: Sequence[CaseVerdict], judge_context: JudgeContext) -> ReducedVerdict:
        return ReducedVerdict(value={BEAM_SCORE: fsum(verdict.value.score for verdict in verdicts) / len(verdicts)})

    return JudgeDefinition.workflow(cases=cases, request=request, reduce=reduce, main_score_name=BEAM_SCORE)

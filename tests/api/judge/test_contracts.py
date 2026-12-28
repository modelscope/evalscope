"""The judge output contract: accept one complete JSON object without recovering fragments."""
import json
from decimal import Decimal
from typing import Any, Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field

from evalscope.api.judge import OutputContract


class Grade(BaseModel):
    reasoning: str = ''
    verdict: Literal['A', 'B', 'C']


class Rating(BaseModel):
    reasoning: str = ''
    verdict: float = Field(ge=0.0, le=10.0)


class UnboundedRating(BaseModel):
    verdict: float


class MultiField(BaseModel):
    extracted_final_answer: str = ''
    reasoning: str = ''
    correct: Literal['yes', 'no']
    confidence: int = Field(default=100, ge=0, le=100)


GRADE = OutputContract(schema_model=Grade)
RATING = OutputContract(schema_model=Rating)
UNBOUNDED_RATING = OutputContract(schema_model=UnboundedRating)
MULTI = OutputContract(schema_model=MultiField)


# ---------------------------------------------------------------------------
# Accepted envelopes
# ---------------------------------------------------------------------------


def test_accepts_a_bare_json_object():
    result = GRADE.parse('{"reasoning": "matches", "verdict": "A"}')

    assert result.ok
    assert result.value.verdict == 'A'


def test_accepts_surrounding_whitespace():
    assert GRADE.parse('\n  {"verdict": "B"}  \n').value.verdict == 'B'


@pytest.mark.parametrize('reply', [
    '```json\n{"verdict": "A"}\n```',
    '```\n{"verdict": "A"}\n```',
    'Here is my grade:\n{"verdict": "A"}',
    '{"verdict": "A"}\nThis answer is correct.',
    '<think>The answers match.</think>\n{"verdict": "A"}',
    'The answers match.</think>\n{"verdict": "A"}',
    'The reference is \\frac{1}{2}.\n{"verdict": "A"}',
    'The screen is 5" wide.\n{"verdict": "A"}',
])
def test_rejects_wrapped_json(reply: str) -> None:
    assert not GRADE.parse(reply).ok


def test_omitted_optional_field_takes_its_default():
    assert GRADE.parse('{"verdict": "A"}').value.reasoning == ''


def test_accepts_additional_keys_when_required_keys_exist():
    result = GRADE.parse('{"verdict": "A", "provider_trace": "kept for audit"}')

    assert result.ok
    assert result.value.verdict == 'A'


def test_instruction_describes_nested_objects_without_requesting_a_string() -> None:
    class NestedVerdict(BaseModel):
        details: Grade
        scores: dict[str, float]

    contract = OutputContract(schema_model=NestedVerdict)

    assert '"details": an object' in contract.instruction()
    assert '"scores": an object' in contract.instruction()
    assert contract.parse('{"details": {"verdict": "A"}, "scores": {"acc": 1.0}}').ok


def test_instruction_describes_an_optional_number_without_requesting_a_string() -> None:
    class OptionalPoints(BaseModel):
        max_points: float | None = None

    contract = OutputContract(schema_model=OptionalPoints)

    assert '"max_points": a number or null' in contract.instruction()
    assert contract.parse('{"max_points": 10}').value.max_points == 10
    assert contract.parse('{"max_points": null}').value.max_points is None


# ---------------------------------------------------------------------------
# Rejected: no readable payload
# ---------------------------------------------------------------------------


def test_rejects_an_empty_response():
    result = GRADE.parse('')

    assert not result.ok
    assert 'empty' in result.error


def test_rejects_prose_containing_the_verdict_letter():
    """``re.search(r'(A|B|C)')`` used to read the A out of "Answer"."""
    result = GRADE.parse('The Answer is correct, so grade A applies.')

    assert not result.ok
    assert 'not valid JSON' in result.error


def test_rejects_a_bare_verdict_token():
    assert not GRADE.parse('A').ok


def test_rejects_truncated_json():
    result = GRADE.parse('{"verdict": "A"')

    assert not result.ok
    assert 'not valid JSON' in result.error


def test_rejects_malformed_json_that_looks_like_an_object():
    result = GRADE.parse("{'verdict': 'A'}")

    assert not result.ok
    assert 'not valid JSON' in result.error


def test_rejects_a_json_array():
    result = GRADE.parse('["A", "B"]')

    assert not result.ok


# ---------------------------------------------------------------------------
# Rejected: ambiguous payload
# ---------------------------------------------------------------------------


def test_rejects_two_fenced_objects_that_disagree():
    """Taking the first or last one would be a coin flip."""
    result = GRADE.parse('```json\n{"verdict": "A"}\n```\nOn reflection:\n```json\n{"verdict": "B"}\n```')

    assert not result.ok
    assert 'not valid JSON' in result.error


def test_rejects_two_fenced_objects_even_when_they_agree():
    result = GRADE.parse('```json\n{"verdict": "A"}\n```\n```json\n{"verdict": "A"}\n```')

    assert not result.ok


# ---------------------------------------------------------------------------
# Rejected: schema violations
# ---------------------------------------------------------------------------


def test_rejects_a_missing_required_field():
    result = GRADE.parse('{"reasoning": "looks right"}')

    assert not result.ok
    assert 'Grade' in result.error


def test_rejects_a_value_outside_the_allowed_set():
    result = GRADE.parse('{"verdict": "maybe"}')

    assert not result.ok


def test_rejects_a_verdict_of_the_wrong_type():
    assert not GRADE.parse('{"verdict": 1}').ok


def test_rejects_a_rating_above_the_scale():
    result = RATING.parse('{"verdict": 42}')

    assert not result.ok
    assert 'Rating' in result.error


def test_rejects_a_rating_below_the_scale():
    assert not RATING.parse('{"verdict": -1}').ok


def test_rejects_a_non_numeric_rating():
    assert not RATING.parse('{"verdict": "high"}').ok


def test_accepts_a_decimal_rating():
    assert RATING.parse('{"verdict": 7.5}').value.verdict == 7.5


def test_accepts_a_numeric_string_rating():
    """Pydantic coerces "8" to 8.0; the bound still applies."""
    assert RATING.parse('{"verdict": "8"}').value.verdict == 8.0


@pytest.mark.parametrize('reply', [
    '{"verdict": 1e309}',
    '{"verdict": -1e309}',
    '{"verdict": "Infinity"}',
    '{"verdict": "-Infinity"}',
])
def test_rejects_non_finite_unbounded_ratings(reply: str) -> None:
    result = UNBOUNDED_RATING.parse(reply)

    assert not result.ok
    assert 'finite' in result.error


def test_rejects_non_finite_numbers_in_nested_containers() -> None:
    class Containers(BaseModel):
        scores: set[float] = Field(default_factory=set)
        labels: dict[float, str] = Field(default_factory=dict)

    contract = OutputContract(schema_model=Containers)

    assert not contract.parse('{"scores":["Infinity"]}').ok
    assert not contract.parse('{"labels":{"Infinity":"invalid"}}').ok


def test_rejects_non_finite_decimal_ratings() -> None:
    class DecimalRating(BaseModel):
        verdict: Decimal

    assert not OutputContract(schema_model=DecimalRating).parse('{"verdict":"Infinity"}').ok


# ---------------------------------------------------------------------------
# Prompt-side instruction
# ---------------------------------------------------------------------------


def test_instruction_lists_the_allowed_verdicts():
    instruction = GRADE.instruction()

    assert '"A" or "B" or "C"' in instruction
    assert '"reasoning"' in instruction
    assert 'single JSON object' in instruction
    assert 'additional keys are allowed' in instruction


def test_instruction_respects_schemas_that_forbid_extra_fields() -> None:
    class StrictGrade(Grade):
        model_config = ConfigDict(extra='forbid')

    contract = OutputContract(schema_model=StrictGrade)
    assert '(no additional keys are allowed)' in contract.instruction()
    assert not contract.parse('{"verdict":"A","unexpected":true}').ok
    assert contract.parse('{"verdict":"A"}').ok


def test_instruction_states_the_numeric_bounds():
    instruction = RATING.instruction()

    # Both bounds, not either: a judge told only the floor will happily return 42.
    assert 'a number >= 0.0 and <= 10.0' in instruction


def test_instruction_renders_literals_as_json_values() -> None:
    class LiteralValues(BaseModel):
        number: Literal[0, 1]
        flag: Literal[True, False]
        text: Literal['A', 'B']

    instruction = OutputContract(schema_model=LiteralValues).instruction()

    assert 'exactly one of 0 or 1' in instruction
    assert 'exactly one of true or false' in instruction
    assert 'exactly one of "A" or "B"' in instruction


def test_instruction_covers_every_field_of_a_multi_field_schema():
    instruction = MULTI.instruction()

    for name in MultiField.model_fields:
        assert f'"{name}"' in instruction


def test_instruction_does_not_impose_explanation_style():
    instruction = GRADE.instruction()

    assert 'final conclusions' not in instruction
    assert 'concise explanations' not in instruction


def test_a_reply_following_the_instruction_parses():
    """The instruction and the parser must not drift apart."""
    reply = '{"extracted_final_answer": "42", "reasoning": "matches", "correct": "yes", "confidence": 90}'

    assert MULTI.parse(reply).ok


@pytest.mark.parametrize('reply', [
    '{"verdict": "A"} {"verdict": "B"}',
    '{"verdict": "A"} {"verdict": "A"}',
    '{broken: {"verdict": "A"}}',
    '{"broken": {"verdict": "A"}',
    '{"verdict": "B",}\n{"verdict": "A"}',
    '[{"verdict": "A"}]',
    '{"wrapper": {"verdict": "A"}}',
    '"{\\"verdict\\": \\"A\\"}"',
    '{"verdict": "B", "verdict": "A"}',
    '{"trace": {"x": 1, "x": 2}, "verdict": "A"}',
    '{"verdict": "A", "trace": NaN}',
    '{"verdict": "A", "trace": Infinity}',
    '{"verdict": "A", "trace": -Infinity}',
])
def test_never_promotes_or_selects_a_verdict_fragment(reply: str) -> None:
    assert not GRADE.parse(reply).ok


def test_accepts_reasoning_and_nested_data_inside_the_json_object() -> None:
    reply = '{"reasoning": "Compare \\u007b1, 2\\u007d and \\"A\\".", "verdict": "B", "trace": {"step": 1}}'

    result = GRADE.parse(reply)

    assert result.ok
    assert result.value.verdict == 'B'


def test_accepts_braces_inside_a_string_field():
    result = GRADE.parse('{"reasoning": "the set {1, 2} matches", "verdict": "A"}')

    assert result.value.verdict == 'A'


def test_accepts_an_escaped_quote_inside_a_string_field():
    result = GRADE.parse('{"reasoning": "the answer is \\"42\\"", "verdict": "A"}')

    assert result.value.verdict == 'A'


def test_reasoning_with_math_quotes_and_newlines_must_be_json_escaped() -> None:
    reasoning = 'Compare "x" with ' + r'\boxed{902}' + '\nThe answers match.'

    result = GRADE.parse(json.dumps({'reasoning': reasoning, 'verdict': 'A'}))

    assert result.ok and result.value.reasoning == reasoning
    assert not GRADE.parse('{"reasoning": "' + reasoning + '", "verdict": "A"}').ok


def test_rejects_prose_holding_two_objects():
    assert not GRADE.parse('First {"verdict": "A"} then {"verdict": "B"}').ok


# ---------------------------------------------------------------------------
# HealthBench rubric verdicts: the reference grader accepts JSON booleans only
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('criteria_met', [True, False])
def test_healthbench_accepts_json_boolean_criteria_met(criteria_met: bool) -> None:
    from evalscope.benchmarks.healthbench.rubric import HEALTHBENCH_RUBRIC_CONTRACT

    result = HEALTHBENCH_RUBRIC_CONTRACT.parse(json.dumps({'criteria_met': criteria_met}))

    assert result.ok
    assert result.value.criteria_met is criteria_met


@pytest.mark.parametrize('criteria_met', [1, 0, 1.0, 'true', 'false', 'True', 'False'])
def test_healthbench_rejects_non_boolean_criteria_met(criteria_met: Any) -> None:
    from evalscope.benchmarks.healthbench.rubric import HEALTHBENCH_RUBRIC_CONTRACT

    result = HEALTHBENCH_RUBRIC_CONTRACT.parse(json.dumps({'criteria_met': criteria_met}))

    assert not result.ok
    assert 'criteria_met' in result.error


def test_healthbench_evaluation_version_bumped() -> None:
    from evalscope.api.registry import BENCHMARK_REGISTRY, get_benchmark
    from evalscope.config import TaskConfig

    adapter = get_benchmark('health_bench', TaskConfig(datasets=['health_bench']))
    assert adapter._benchmark_meta.evaluation_version == 'v1.3'
    assert BENCHMARK_REGISTRY['health_bench'].evaluation_version == 'v1.3'

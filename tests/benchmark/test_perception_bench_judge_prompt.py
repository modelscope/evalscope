"""Regression tests for PerceptionBench judge prompt substitution."""
from evalscope.benchmarks.perception_bench.utils import JUDGE_TEMPLATE, build_judge_prompt


def _section(prompt: str, name: str) -> str:
    return prompt.split(f'========== [{name}] ==========\n', 1)[1].split('========== [', 1)[0].strip()


def test_question_containing_reference_placeholder_is_preserved() -> None:
    prompt = build_judge_prompt(question='Explain {reference_answer}', prediction='A', reference='42')

    assert _section(prompt, 'Question') == 'Explain {reference_answer}'
    assert _section(prompt, 'Student Answer') == 'A'
    assert _section(prompt, 'Reference Answer') == '42'


def test_question_containing_assistant_placeholder_is_preserved() -> None:
    prompt = build_judge_prompt(question='Q {assistant_answer}', prediction='A', reference='42')

    assert _section(prompt, 'Question') == 'Q {assistant_answer}'
    assert _section(prompt, 'Student Answer') == 'A'
    assert _section(prompt, 'Reference Answer') == '42'


def test_reference_containing_assistant_placeholder_is_preserved() -> None:
    prompt = build_judge_prompt(question='Q', prediction='A', reference='42 {assistant_answer}')

    assert _section(prompt, 'Reference Answer') == '42 {assistant_answer}'
    assert _section(prompt, 'Student Answer') == 'A'


def test_plain_inputs_render_the_official_template() -> None:
    prompt = build_judge_prompt(question='  Q  ', prediction=' A ', reference=' 42 ')

    expected = (
        JUDGE_TEMPLATE.replace('{problem}', 'Q')
        .replace('{assistant_answer}', 'A')
        .replace('{reference_answer}', '42')
    )
    assert prompt == expected

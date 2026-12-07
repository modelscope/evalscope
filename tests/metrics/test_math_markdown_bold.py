"""A final answer the model wrote in markdown bold is read as the number it emphasizes."""

import pytest

from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.metrics.math.parser import _strip_markdown_bold, extract_answer

WORK = 'She sells 16 - 3 - 4 = 9 eggs a day at $2 each, so she makes 9 * 2 = 18 dollars.\n\n'

BOLD_ANSWERS = [
    '**Final Answer: 18**',
    '**ANSWER: 18**',
    'ANSWER: **18**',
    'The answer is **18**.',
    'She makes **$18** every day. The answer is **18**.',
    '**18**',
]


@pytest.mark.parametrize('answer', BOLD_ANSWERS)
def test_bold_answer_is_extracted_without_markers(answer: str) -> None:
    assert extract_answer(WORK + answer) == '18'


# (bold, the same text without bold). Bold next to CJK text must read exactly like the plain text.
CJK_BOLD_PAIRS = [
    ('答案是**18**', '答案是18'),
    ('**18**个', '18个'),
    ('所以她每天赚**18**美元。', '所以她每天赚18美元。'),
    ('答案是 **18**', '答案是 18'),
]


@pytest.mark.parametrize(('bold', 'plain'), CJK_BOLD_PAIRS)
def test_bold_next_to_cjk_text_is_unwrapped(bold: str, plain: str) -> None:
    assert _strip_markdown_bold(bold) == plain
    assert extract_answer(bold) == extract_answer(plain)


@pytest.mark.parametrize('answer', ['**18**个', '答案是 **18**'])
def test_bold_next_to_cjk_text_is_extracted(answer: str) -> None:
    assert extract_answer(answer) == '18'


@pytest.mark.parametrize('text', ['Answer: 2**3', r'The optimum is $x^*$'])
def test_power_and_star_notation_are_kept(text: str) -> None:
    assert '*' in extract_answer(text)


@pytest.mark.parametrize('text', ['Answer: 2**3', 'x**2 + y**2', 'a**b**c'])
def test_powers_are_not_unwrapped(text: str) -> None:
    assert _strip_markdown_bold(text) == text


def test_escaped_stars_are_not_unwrapped() -> None:
    assert _strip_markdown_bold(r'Answer: \**18\**') == r'Answer: \**18\**'
    assert extract_answer(r'Answer: \**18\**') != '18'


def score(benchmark: str, completion: str, gold: str) -> float:
    adapter = get_benchmark(benchmark, TaskConfig(datasets=[benchmark], judge={'strategy': 'rule'}))
    state = TaskState(
        model='offline',
        sample=Sample(input='question', target=gold),
        output=ModelOutput.from_content('offline', completion),
        completed=True,
    )
    return adapter.calculate_metrics(state).score.main_value


@pytest.mark.parametrize('benchmark', ['gsm8k', 'math_500', 'aime24'])
@pytest.mark.parametrize('answer', BOLD_ANSWERS)
def test_bold_answer_scores_as_correct(benchmark: str, answer: str) -> None:
    assert score(benchmark, WORK + answer, '18') == 1


@pytest.mark.parametrize('benchmark', ['cmath', 'mgsm'])
@pytest.mark.parametrize(('bold', 'plain'), CJK_BOLD_PAIRS)
def test_cjk_bold_answer_scores_like_plain_text(benchmark: str, bold: str, plain: str) -> None:
    assert score(benchmark, bold, '18') == score(benchmark, plain, '18')


@pytest.mark.parametrize('benchmark', ['cmath', 'mgsm'])
@pytest.mark.parametrize('answer', ['**18**个', '答案是 **18**'])
def test_cjk_bold_answer_scores_as_correct(benchmark: str, answer: str) -> None:
    assert score(benchmark, answer, '18') == 1


@pytest.mark.parametrize('benchmark', ['gsm8k', 'math_500', 'aime24'])
def test_bold_wrong_answer_still_scores_zero(benchmark: str) -> None:
    assert score(benchmark, WORK + '**Final Answer: 17**', '18') == 0

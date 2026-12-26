import pytest

from evalscope.benchmarks.officeqa.utils import extract_final_answer, score_answer


@pytest.mark.parametrize(
    ('reference', 'answer', 'expected'),
    [
        ('2,602', '2,602 or 9,999', 0.0),
        ('2,602', '1940: 9,999 or 2,602', 0.0),
        ('2,602', '2,602 and 2,602', 0.0),
        ('0', '1 or 0', 0.0),
        ('1977', '1977 or 1978', 0.0),
        ('1977', '1977', 1.0),
        ('2,602', '1940: 2,602', 1.0),
        ('2,602', '1940', 0.0),
        ('2,602', '2,620', 1.0),
        ('2,602', '2,630', 0.0),
        ('2,602 million', '2,602 billion', 0.0),
    ],
)
def test_single_number_requires_one_answer_value(reference: str, answer: str, expected: float) -> None:
    completion = f'Considered 3 alternatives. <FINAL_ANSWER>{answer}</FINAL_ANSWER>'
    assert score_answer(reference, extract_final_answer(completion)) == expected

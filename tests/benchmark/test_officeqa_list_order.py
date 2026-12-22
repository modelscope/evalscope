import pytest

from evalscope.benchmarks.officeqa.utils import extract_final_answer, score_answer


@pytest.mark.parametrize(
    ('answer', 'accuracy'),
    [
        ('[2.81, 0.030, 8.706]', 1.0),
        ('[2.82, 0.030, 8.706]', 1.0),
        ('[0.030, 8.706, 2.81]', 0.0),
        ('[2.81, 0.030, 8.706, 99]', 0.0),
        ('[2.81, 8.706]', 0.0),
    ],
)
def test_ordered_officeqa_answers(answer: str, accuracy: float) -> None:
    completion = f'<FINAL_ANSWER>{answer}</FINAL_ANSWER>'
    assert score_answer('[2.81, 0.030, 8.706]', extract_final_answer(completion)) == accuracy

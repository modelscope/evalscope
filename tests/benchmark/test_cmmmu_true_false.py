import pytest

from evalscope.benchmarks.cmmmu.utils import eval_cmmmu, get_TF_prediction


def _score(response: str, answer: str) -> bool:
    entry = {'type': '判断', 'answer': answer, 'parsed_pred': get_TF_prediction(response)}
    return eval_cmmmu(entry)


@pytest.mark.parametrize(
    'response',
    [
        '这个说法不正确。',
        '所以题目中的陈述不对。',
        '因此，答案是：不准确',
        '判断结果为错误。',
    ],
)
def test_negated_verdict_is_scored_as_false(response: str) -> None:
    assert _score(response, '错')
    assert not _score(response, '对')


@pytest.mark.parametrize(
    'response',
    [
        '这个说法正确。',
        '所以题目中的陈述是对的。',
        '因此，答案是：准确',
    ],
)
def test_affirmed_verdict_is_scored_as_true(response: str) -> None:
    assert _score(response, '对')
    assert not _score(response, '错')

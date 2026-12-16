import pytest

from evalscope import TaskConfig
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark


@pytest.mark.parametrize(('prediction', 'gold', 'em', 'f1'), [
    ('["Brady", "Palmer"]', [('Brady', 'Palmer')], 1, 1),
    ('["Palmer", "Brady"]', [('Brady', 'Palmer')], 1, 1),
    ('["Brady", "Other"]', [('Brady', 'Palmer')], 0, 0.5),
    ('["Brady", "Brady"]', [('Brady', 'Palmer')], 0, 0.5),
    ('["Paris, Texas", "Rome"]', [('Paris, Texas', 'Rome')], 1, 1),
    ('["β", "雪"]', [('another',), ('雪', 'β')], 1, 1),
    ('Paris, Texas', [('Paris, Texas',)], 1, 1),
    ('23', [('23',)], 1, 1),
    ('January 2 2020', [('January 2 2020',)], 1, 1),
    ('Brady, Palmer', [('Brady', 'Palmer')], 0, 0.33),
    ('["Brady", "Palmer"', [('Brady', 'Palmer')], 0, 0.33),
    ('["Brady", 7]', [('Brady', '7')], 0, 0.33),
    ('[' + '9' * 5000 + ']', [('Brady', 'Palmer')], 0, 0),
    ('[]', [('Brady', 'Palmer')], 0, 0),
])
def test_drop_scores_final_answer(prediction: str, gold: list[tuple], em: float, f1: float) -> None:
    adapter = get_benchmark('drop', TaskConfig(datasets=['drop']))
    completion = f'Answer: earlier guess\nAnswer: {prediction}'
    state = TaskState(model='mock', sample=Sample(input='question', target=str(gold)), completed=True,
                      output=ModelOutput.from_content('mock', completion))
    score = adapter.calculate_metrics(state).score
    assert score.value == {'em': em, 'f1': f1}
    assert score.extracted_prediction == prediction


@pytest.mark.parametrize(('answer_line', 'gold', 'expected'), [
    ('**Answer:** ["Brady", "Palmer"]', [('Brady', 'Palmer')], '["Brady", "Palmer"]'),
    ('**Answer: ["Brady", "Palmer"]**', [('Brady', 'Palmer')], '["Brady", "Palmer"]'),
    ('**Answer**: ["Brady", "Palmer"]', [('Brady', 'Palmer')], '["Brady", "Palmer"]'),
    ('**Answer**: 43', [('43',)], '43'),
    ('answer: 43', [('43',)], '43'),
])
def test_drop_reads_bold_answer_line(answer_line: str, gold: list[tuple], expected: str) -> None:
    adapter = get_benchmark('drop', TaskConfig(datasets=['drop']))
    completion = f'Brees threw 12, 30 and 1 yard touchdown passes.\n{answer_line}'
    state = TaskState(model='mock', sample=Sample(input='question', target=str(gold)), completed=True,
                      output=ModelOutput.from_content('mock', completion))
    score = adapter.calculate_metrics(state).score
    assert score.extracted_prediction == expected
    assert score.value == {'em': 1, 'f1': 1}


def test_drop_falls_back_to_prediction_without_answer_marker() -> None:
    adapter = get_benchmark('drop', TaskConfig(datasets=['drop']))
    state = TaskState(model='mock', sample=Sample(input='question', target=str([('43',)])), completed=True,
                      output=ModelOutput.from_content('mock', '43'))
    score = adapter.calculate_metrics(state).score
    assert score.extracted_prediction == '43'
    assert score.value == {'em': 1, 'f1': 1}


def test_drop_evaluation_version_bumped_for_extraction_change() -> None:
    adapter = get_benchmark('drop', TaskConfig(datasets=['drop']))
    assert adapter._benchmark_meta.evaluation_version == 'v1.2'


@pytest.mark.parametrize('last_line', ['Answer:', 'Answer: [ANSWER]'])
def test_drop_skips_empty_or_placeholder_final_answer_line(last_line: str) -> None:
    adapter = get_benchmark('drop', TaskConfig(datasets=['drop']))
    completion = f'Answer: ["Brady", "Palmer"]\n{last_line}'
    state = TaskState(model='mock', sample=Sample(input='question', target=str([('Brady', 'Palmer')])),
                      completed=True, output=ModelOutput.from_content('mock', completion))
    score = adapter.calculate_metrics(state).score
    assert score.extracted_prediction == '["Brady", "Palmer"]'
    assert score.value == {'em': 1, 'f1': 1}

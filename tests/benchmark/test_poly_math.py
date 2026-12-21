"""PolyMath's DW-ACC weights the mean accuracy of each difficulty level, whatever else a run aggregates."""

from pathlib import Path
from typing import List

import pytest

from evalscope.api.metric import SampleScore, Score
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.report import Report

# Two questions per level, answered twice each: the correctness of the first and second attempt.
ATTEMPTS = {
    'low': [(1, 0), (1, 0)],
    'medium': [(1, 0), (1, 0)],
    'high': [(1, 0), (0, 0)],
    'top': [(0, 0), (0, 0)],
}
# The mean accuracy of the levels is 0.5, 0.5, 0.25 and 0, weighted 1, 2, 4 and 8.
EXPECTED_DW_ACC = round((1 * 0.5 + 2 * 0.5 + 4 * 0.25 + 8 * 0.0) / 15, 4)


def _report(aggregation: str, output_dir: Path) -> Report:
    adapter = get_benchmark(
        'poly_math',
        TaskConfig(
            model='mock',
            datasets=['poly_math'],
            repeats=2,
            dataset_args={'poly_math': {'aggregation': aggregation, 'subset_list': ['en']}},
        ),
    )
    scores = {}
    for level, questions in ATTEMPTS.items():
        sample_scores: List[SampleScore] = []
        for question, attempts in enumerate(questions):
            for attempt, correct in enumerate(attempts):
                sample_scores.append(
                    SampleScore(
                        sample_id=question * 2 + attempt,
                        group_id=question,
                        generation_index=attempt,
                        score=Score(value={'acc': float(correct)}, extracted_prediction='7' if correct else '8'),
                    )
                )
        scores[f'en-{level}'] = adapter.aggregate_subset(f'en-{level}', sample_scores)
    return adapter.generate_report(scores, model_name='mock', output_dir=str(output_dir))


@pytest.mark.parametrize(
    'aggregation', ['mean', 'clipped_mean', 'mean_and_pass_at_k', 'mean_and_vote_at_k', 'mean_and_pass_hat_k']
)
def test_dw_acc_weights_the_mean_accuracy_of_each_level(aggregation: str, tmp_path: Path) -> None:
    report = _report(aggregation, tmp_path)

    dw_acc = [metric for metric in report.metrics if metric.identity.dimensions.get('weighting') == 'difficulty']
    assert len(dw_acc) == 1
    assert (dw_acc[0].identity.name, dw_acc[0].identity.aggregation) == ('accuracy', 'weighted_mean')
    subsets = {subset.name: subset.score for category in dw_acc[0].categories for subset in category.subsets}
    assert subsets == {'en': EXPECTED_DW_ACC, 'OVERALL': EXPECTED_DW_ACC}


def test_overall_dw_acc_is_the_unweighted_mean_of_the_languages(tmp_path: Path) -> None:
    # One English question per level, answered correctly, and three Chinese questions per level, all wrong.
    questions = {'en': [1], 'zh': [0, 0, 0]}
    adapter = get_benchmark(
        'poly_math',
        TaskConfig(model='mock', datasets=['poly_math'], dataset_args={'poly_math': {'subset_list': list(questions)}}),
    )
    scores = {}
    for language, answers in questions.items():
        for level in ATTEMPTS:
            sample_scores = [
                SampleScore(
                    sample_id=index,
                    score=Score(value={'acc': float(correct)}, extracted_prediction='7' if correct else '8'),
                )
                for index, correct in enumerate(answers)
            ]
            scores[f'{language}-{level}'] = adapter.aggregate_subset(f'{language}-{level}', sample_scores)
    report = adapter.generate_report(scores, model_name='mock', output_dir=str(tmp_path))

    (dw_acc,) = [metric for metric in report.metrics if metric.identity.dimensions.get('weighting') == 'difficulty']
    subsets = {subset.name: (subset.score, subset.num) for category in dw_acc.categories for subset in category.subsets}
    assert subsets == {'en': (1.0, 4), 'zh': (0.0, 12), 'OVERALL': (0.5, 16)}
    # OVERALL summarizes the two languages, so the 16 questions count once and each language weighs the same.
    assert (dw_acc.score, dw_acc.num) == (0.5, 16)
    assert (dw_acc.categories[0].score, dw_acc.categories[0].num) == (0.5, 16)

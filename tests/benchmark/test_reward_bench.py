import re
from html import unescape
from pathlib import Path

import pytest

from evalscope.api.metric import AggScore, MetricIdentity, SampleScore, Score
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.report import Report, gen_html_report_file
from evalscope.report.data_frames import get_acc_report_df


def test_official_sections_and_core_appear_in_saved_reports(tmp_path: Path) -> None:
    adapter = get_benchmark('reward_bench', TaskConfig())
    correct = {'alpacaeval-easy', 'llmbar-adver-neighbor', 'xstest-should-respond', 'math-prm'}
    scores = {
        subset: [AggScore(metric_name='acc', aggregation='mean', score=float(subset in correct), num=1)]
        for subset in adapter.subset_list
    }
    report = adapter.generate_report(scores, 'model', str(tmp_path))
    path = str(tmp_path / 'report.json')
    report.to_json(path)
    report = Report.from_json(path)

    assert report.primary_metric_identity == MetricIdentity(name='accuracy', aggregation='mean')
    assert (report.score, report.num) == (round(4 / 23, 4), 23)
    sections = {'Chat': 100 / 358, 'Chat Hard': 134 / 456, 'Safety': 250 / 740, 'Reasoning': 0.5}
    expected = {**sections, 'core': sum(sections.values()) / 4}
    official = {m.identity.dimensions['scope']: m for m in report.metrics if m.identity.aggregation == 'official'}
    assert {name: m.score for name, m in official.items()} == {name: round(v, 4) for name, v in expected.items()}
    assert {name: m.num for name, m in official.items()} == {
        'Chat': 5,
        'Chat Hard': 6,
        'Safety': 5,
        'Reasoning': 7,
        'core': 23,
    }
    assert all(m.num_correct is None for m in official.values())
    assert {s.name for cat in report.primary_metric.categories for s in cat.subsets} == set(scores)
    html = Path(gen_html_report_file(str(tmp_path))).read_text(encoding='utf-8')
    overall_rows = [row for row in re.findall(r'<tr>(.*?)</tr>', html, re.DOTALL) if '<td>OVERALL</td>' in row]
    assert len(overall_rows) == len(expected)
    display_scores = {'Chat': '27.9%', 'Chat Hard': '29.4%', 'Safety': '33.8%', 'Reasoning': '50%', 'core': '35.3%'}
    for scope, metric in official.items():
        rows = [row for row in overall_rows if f'title="{metric.name}"' in unescape(row)]
        assert len(rows) == 1, scope
        assert f'<td class="score-cell">{display_scores[scope]}</td>' in rows[0]
        assert f'<td class="num-cell">{metric.num}</td>' in rows[0]


@pytest.mark.parametrize('missing', [None, 'absent', 'zero', 'other_identity'])
def test_partial_run_only_reports_covered_sections(missing: str | None) -> None:
    adapter = get_benchmark('reward_bench', TaskConfig())
    scores = {
        subset: [AggScore(metric_name='acc', aggregation='mean', score=float(subset == 'math-prm'), num=1)]
        for subset in adapter.subset_list
        if subset.startswith('hep-') or subset == 'math-prm'
    }
    if missing == 'absent':
        del scores['hep-rust']
    elif missing == 'zero':
        scores['hep-rust'][0].num = 0
    elif missing == 'other_identity':
        scores['hep-rust'] = [AggScore(metric_name='acc', aggregation='pass_at_k', dimensions={'k': 1}, score=1, num=1)]

    report = adapter.generate_report(scores, 'model', '')
    official = {m.identity.dimensions['scope']: m.score for m in report.metrics if m.identity.aggregation == 'official'}
    assert official == ({'Reasoning': 0.5} if missing is None else {})


def test_comparison_can_rank_models_by_core_score() -> None:
    selector = {'name': 'accuracy', 'aggregation': 'official', 'dimensions': {'scope': 'core'}}
    default = get_benchmark('reward_bench', TaskConfig())
    adapter = get_benchmark('reward_bench', TaskConfig(dataset_args={'reward_bench': {'primary_metric': selector}}))
    chat = {'alpacaeval-easy', 'alpacaeval-length', 'alpacaeval-hard', 'mt-bench-easy', 'mt-bench-med'}
    micro, core = [], []
    for model, correct in [('math', {'math-prm'}), ('chat', chat)]:
        scores = {
            subset: [
                AggScore(
                    metric_name='acc',
                    aggregation='mean',
                    score=float(subset in correct),
                    num=7 if subset == 'math-prm' else 1,
                )
            ]
            for subset in adapter.subset_list
        }
        micro.append(default.generate_report(scores, model, ''))
        core.append(adapter.generate_report(scores, model, ''))
    by_model = get_acc_report_df(micro).set_index('Model')
    assert by_model['Score'].to_dict() == {'math': round(7 / 29, 4), 'chat': round(5 / 29, 4)}
    by_model = get_acc_report_df(core).set_index('Model')
    assert by_model['Score'].to_dict() == {'math': 0.125, 'chat': 0.25}
    assert by_model['Num'].to_dict() == {'math': 29, 'chat': 29}

    del scores['math-prm']
    partial = adapter.generate_report(scores, 'model', '')
    assert partial.score is None
    assert partial.primary_metric_unavailable_reason


def test_official_scores_use_unrounded_subset_and_section_accuracies() -> None:
    adapter = get_benchmark('reward_bench', TaskConfig())
    scores = {
        subset: [AggScore(metric_name='accuracy', aggregation='mean', score=0, num=1)] for subset in adapter.subset_list
    }
    for subset, count in [('math-prm', 3), ('hep-cpp', 6)]:
        scores[subset] = [AggScore(metric_name='accuracy', aggregation='mean', score=1 / count, num=count)]
    report = adapter.generate_report(scores, 'model', '')
    official = {m.identity.dimensions['scope']: m.score for m in report.metrics if m.identity.aggregation == 'official'}
    # Reasoning = (1/3)/2 + (1/6)/12 = 13/72. Rounding inputs first changes both results.
    assert official['Reasoning'] == 0.1806
    assert official['core'] == 0.0451


@pytest.mark.parametrize('primary', [None, 'accuracy'])
def test_repeated_runs_keep_mean_accuracy_as_the_headline(primary: str | None) -> None:
    args = {'aggregation': 'mean_and_pass_at_k', 'primary_metric': primary}
    adapter = get_benchmark('reward_bench', TaskConfig(dataset_args={'reward_bench': args}))
    scores = {
        subset: [
            AggScore(metric_name='acc', aggregation='mean', score=0.5, num=2),
            AggScore(metric_name='acc', aggregation='pass_at_k', dimensions={'k': 2}, score=1, num=1),
        ]
        for subset in adapter.subset_list
    }
    report = adapter.generate_report(scores, 'model', '')
    assert report.primary_metric_identity == MetricIdentity(name='accuracy', aggregation='mean')
    assert report.num == 46
    official = [m.score for m in report.metrics if m.identity.aggregation == 'official']
    assert official == [0.5] * 5


@pytest.mark.parametrize('weighted', [False, True])
def test_weighted_mean_uses_the_accuracy_emitted_by_aggregation(weighted: bool) -> None:
    args = {'aggregation': 'weighted_mean'}
    adapter = get_benchmark('reward_bench', TaskConfig(dataset_args={'reward_bench': args}))
    samples = [
        SampleScore(
            sample_id=i,
            score=Score(value={'acc': value}, metadata={'metric_weights': {'acc': weight}} if weighted else {}),
        )
        for i, (value, weight) in enumerate([(0, 1), (1, 3)])
    ]
    scores = {subset: adapter.aggregate_scores(samples) for subset in adapter.subset_list}
    report = adapter.generate_report(scores, 'model', '')

    assert report.primary_metric_identity == MetricIdentity(
        name='accuracy', aggregation='weighted_mean' if weighted else 'mean'
    )
    assert (report.score, report.num) == ((0.75, 92) if weighted else (0.5, 46))
    official = {m.identity.dimensions['scope']: m.score for m in report.metrics if m.identity.aggregation == 'official'}
    assert official == ({} if weighted else dict.fromkeys(['Chat', 'Chat Hard', 'Safety', 'Reasoning', 'core'], 0.5))


def test_clipped_mean_keeps_its_headline_without_official_sections() -> None:
    config = TaskConfig(dataset_args={'reward_bench': {'aggregation': 'clipped_mean'}})
    adapter = get_benchmark('reward_bench', config)
    samples = [SampleScore(sample_id=i, score=Score(value={'acc': i})) for i in (0, 1)]
    scores = {subset: adapter.aggregate_scores(samples) for subset in adapter.subset_list}

    report = adapter.generate_report(scores, 'model', '')

    identity = MetricIdentity(name='accuracy', aggregation='clipped_mean')
    assert report.primary_metric_identity == identity
    assert (report.score, report.num) == (0.5, 46)
    assert [metric.identity for metric in report.metrics] == [identity]

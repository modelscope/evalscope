"""Offline comparisons use versioned native reviews, including failed judge calls."""

import json
from argparse import ArgumentParser
from collections.abc import Callable
from pathlib import Path

import pytest

from evalscope.analysis import compare_replicates, compare_runs, validate_model_selection
from evalscope.api.evaluator.cache import ReviewResult
from evalscope.api.metric import JudgeSummary
from evalscope.cli.analyze import AnalyzeCMD
from evalscope.constants import ScoreStatus
from tests.analysis.helpers import review


def _row(index: int, question: str, passed: int | None, generation: int = 0) -> ReviewResult:
    record = review(index, passed or 0, generation=generation)
    record.messages[0].content = question
    if passed is None:
        record.sample_score.score.status = ScoreStatus.TRANSPORT_ERROR
    return record


@pytest.fixture
def saved(make_run: Callable) -> Callable:
    def write(name: str, rows: list[ReviewResult], *, repeats: int = 1, version: str = 'v1.0') -> Path:
        root = make_run(name, rows=rows, repeats=repeats)
        with (root / 'configs/task_config.yaml').open('a', encoding='utf-8') as f:
            f.write(
                'resolved_benchmarks:\n  demo: {name: demo, dataset_id: local}\n'
                'evaluation_identity:\n  benchmarks:\n'
                f'    demo: {{evaluation_version: {version}, shared_scoring_version: v1.3, fingerprint: {name}}}\n'
            )
        return root
    return write


def test_reordered_questions_preserve_both_locations_and_unknowns(saved: Callable) -> None:
    a = saved('a', [_row(0, 'A', 1), _row(1, 'B', 0), _row(2, 'C', None), _row(3, 'D', 0)])
    b = saved('b', [_row(7, 'B', 1), _row(8, 'C', 1), _row(9, 'A', 0), _row(10, 'E', 1)])
    report = compare_runs(a, b)
    assert (report.common, report.excluded) == (2, 3)
    assert report.baseline_score == report.candidate_score == 0.5
    assert report.delta == 0
    assert [(m.baseline_index, m.candidate_index) for m in report.fixed] == [(1, 7)]
    assert [(m.baseline_index, m.candidate_index) for m in report.regressed] == [(0, 9)]
    assert 'ANSWER:' not in report.model_dump_json()
    assert not (a / 'analysis').exists() and not (b / 'analysis').exists()


def test_ambiguous_or_changed_evidence_is_rejected(saved: Callable) -> None:
    a = saved('a', [_row(0, 'same', 1)])
    with pytest.raises(ValueError, match='duplicate question'):
        compare_runs(a, saved('dup', [_row(1, 'same', 0), _row(2, 'same', 1)]))
    changed = _row(0, 'same', 1)
    changed.target = ['B']
    with pytest.raises(ValueError, match='reference answer'):
        compare_runs(a, saved('changed', [changed]))
    with pytest.raises(ValueError, match='evaluation_version'):
        compare_runs(a, saved('old', [_row(0, 'same', 0)], version='v2.0'))
    with pytest.raises(ValueError, match='No common'):
        compare_runs(a, saved('unknown', [_row(0, 'same', None)]))
    other = saved('other', [_row(0, 'same', 1)])
    with (other / 'reviews/m/demo_default.jsonl').open('a') as f:
        f.write('{bad row}\n')
    with pytest.raises(ValueError, match='unreadable'):
        compare_runs(a, other)


def test_comparisons_check_observed_judges_but_allow_shared_judges(saved: Callable) -> None:
    def run(name: str, judge: str) -> Path:
        row = _row(1, 'question', 1)
        row.sample_score.score.judge_summary = JudgeSummary(judge_models=[judge], valid_observations=1)
        return saved(name, [_row(0, 'rule shortcut', 1), row])

    first = run('first', 'judge-a')
    assert compare_runs(first, run('same', 'judge-a')).common == 2
    with pytest.raises(ValueError, match='judge'):
        compare_runs(first, run('other', 'judge-b'))


def test_repeat_positions_are_not_compacted(saved: Callable) -> None:
    a = saved('a', [_row(0, 'A', 0, 0), _row(1, 'A', 1, 1)], repeats=2)
    b = saved('b', [_row(1, 'A', 0, 1), _row(0, 'A', None, 0)], repeats=2)
    result = compare_runs(a, b)
    assert (result.delta, result.common, result.excluded) == (-1, 1, 1)
    assert result.regressed[0].candidate_index == 1


def test_target_mix_can_reverse_the_observed_gain(saved: Callable) -> None:
    def split(name: str, first: int, second: int | None) -> Path:
        root = saved(name, [_row(0, 'a', first), _row(1, 'b', first), _row(2, 'c', second)])
        path = root / 'reviews/m/demo_default.jsonl'
        lines = path.read_text().splitlines(keepends=True)
        path.write_text(''.join(lines[:2]))
        path.with_name('demo_rare.jsonl').write_text(lines[2])
        return root

    a, b = split('a', 0, 1), split('b', 1, 0)
    assert compare_runs(a, b).delta == pytest.approx(1/3)
    weights = {'default': 1, 'rare': 3}
    result = compare_runs(a, b, subset_weights=weights)
    assert result.delta == -0.5
    assert len(result.fixed) == 2 and result.subsets['rare'].delta == -1
    with pytest.raises(ValueError, match='every subset'):
        compare_runs(a, b, subset_weights={'rare': 1})
    c = split('c', 1, None)
    assert compare_runs(a, c).subsets['rare'] is None
    with pytest.raises(ValueError, match='no common'):
        compare_runs(a, c, subset_weights=weights)


def test_same_denominator_across_seeds(saved: Callable) -> None:
    a = saved('a', [_row(0, 'a', 0), _row(1, 'b', 1)])
    b = saved('b', [_row(0, 'a', 1), _row(1, 'b', 0)])
    c = saved('c', [_row(0, 'a', 0), _row(1, 'b', None)])
    result = compare_replicates({'one': (a, b), 'two': (b, c), 'three': (a, c)})
    assert (result.wins, result.ties, result.losses) == (1, 1, 1)
    assert result.pairs['one'].common == 1
    assert result.pairs['one'].delta == 1
    assert result.mean_delta == 0
    with pytest.raises(ValueError, match='Duplicate pair'):
        compare_replicates({'one': (a, b), 'two': (a, b)})


def test_selection_uses_only_development_winners_and_reports_holdout_loss(saved: Callable) -> None:
    def candidate(name: str, dev: int, holdout: int) -> tuple[Path, Path]:
        return saved(name+'d', [_row(0, 'dev', dev)]), saved(name+'h', [_row(0, 'holdout', holdout)])

    runs = {'base': candidate('base', 0, 1), 'one': candidate('one', 1, 0), 'two': candidate('two', 1, 1)}
    result = validate_model_selection(runs, reference='base')
    assert result.shared_model_configs == [['base', 'one', 'two']]
    assert result.development.winners == ['one', 'two']
    assert result.holdout.winners == ['base', 'two']
    assert (result.selected_score, result.gain_over_reference, result.regret) == (0.5, -0.5, 0.5)


@pytest.mark.parametrize('same_question', [True, False])
def test_selection_rejects_overlap_before_excluding_unknowns(saved: Callable, same_question: bool) -> None:
    dev = _row(1, 'dev', None)
    test = _row(2, 'dev' if same_question else 'rewrite', 1)
    if not same_question:
        dev.sample_score.sample_metadata = test.sample_score.sample_metadata = {'lineage_id': 'original'}
    a = saved('dev', [dev, _row(0, 'other', 1)])
    b = saved('test', [test])
    with pytest.raises(ValueError, match='share a question or lineage'):
        validate_model_selection({'base':(a,b), 'other':(a,b)}, reference='base')


def test_cli_shows_changes_in_candidate_direction(saved: Callable, capsys: pytest.CaptureFixture) -> None:
    a, b = saved('a', [_row(1, 'a', 1)]), saved('b', [_row(8, 'a', 0)])
    parser = ArgumentParser()
    AnalyzeCMD.define_args(parser.add_subparsers())
    args = ['analyze', '--run-dir', str(b), '--baseline-dir', str(a), '--benchmark', 'demo']
    AnalyzeCMD(parser.parse_args(args)).execute()
    out = capsys.readouterr().out
    assert 'Regressed: 1' in out and 'default/8' in out and '-100.00 pp' in out
    with pytest.raises(ValueError, match='diagnosis options'):
        AnalyzeCMD(parser.parse_args([*args, '--level', 'diagnose'])).execute()


def test_bundled_reports_match_documented_regression() -> None:
    samples = Path(__file__).resolve().parents[2] / 'examples' / 'viz'
    baseline, candidate = samples / 'qwen-plus', samples / 'qwen3-max'
    with pytest.raises(ValueError, match='one model and benchmark'):
        compare_runs(baseline, candidate)
    result = compare_runs(baseline, candidate, benchmark='ifeval')
    assert (result.baseline_score, result.candidate_score, result.common) == (0.9, 0.8, 10)
    assert [row.candidate_index for row in result.regressed] == [8]


def test_settings_detect_rescoring_and_hide_values(saved: Callable) -> None:
    a, b = saved('a', [_row(0, 'A', 1)]), saved('b', [_row(0, 'A', 0)])
    path = b / 'configs/task_config.yaml'
    original = path.read_text()
    path.write_text(original.replace('fingerprint: b', 'fingerprint: b, review_pending: true'))
    with pytest.raises(ValueError, match='Finish rescoring'):
        compare_runs(a, b)
    path.write_text(original.replace('max_tokens: 16', 'max_tokens: 64, stop: [private-text]'))
    with pytest.raises(ValueError, match='generation_config') as error:
        compare_runs(a, b)
    assert 'private-text' not in str(error.value)
    path.write_text('datasets: [demo]')
    with pytest.raises(ValueError, match='Cannot verify'):
        compare_runs(a, b)


def test_incomplete_reviews_and_ambiguous_inputs_are_rejected(saved: Callable) -> None:
    a = saved('a', [_row(0, 'A', 1)])
    b = saved('b', [_row(0, 'A', 1), _row(1, 'B', 0)])
    path = b / 'reviews/m/demo_default.jsonl'
    path.write_text(path.read_text().splitlines(keepends=True)[0])
    with pytest.raises(ValueError, match='Incomplete'):
        compare_runs(a, b)
    conversation = _row(0, 'A', 0)
    conversation.messages.extend(_row(1, 'follow-up', 1).messages)
    with pytest.raises(ValueError, match='single-turn'):
        compare_runs(a, saved('chat', [conversation]))


def test_checkpoint_revision_can_change_between_candidates_but_not_between_splits(saved: Callable) -> None:
    def run(name: str, question: str, revision: str, thinking: bool = False) -> Path:
        path = saved(name, [_row(0, question, int(revision == 'v2'))])
        with (path / 'configs/task_config.yaml').open('a', encoding='utf-8') as f:
            f.write(f'model_args: {{revision: {revision}, enable_thinking: {thinking}}}\n')
        return path

    base, new = run('base', 'dev', 'v1'), run('new', 'dev', 'v2')
    assert compare_runs(base, new).delta == 1
    with pytest.raises(ValueError, match='model_args'):
        compare_runs(base, run('thinking', 'dev', 'v2', thinking=True))
    test = run('test', 'holdout', 'v1')
    selected = validate_model_selection(
        {'base': (base, test), 'new': (new, run('test-new', 'holdout', 'v2'))}, reference='base'
    )
    assert selected.shared_model_configs == []
    with pytest.raises(ValueError, match='Model differs between splits'):
        validate_model_selection({'base': (base, test), 'new': (new, test)}, reference='base')


def test_only_plugins_used_by_the_saved_benchmark_must_match(saved: Callable) -> None:
    def run(name: str, metric: str, version: str) -> Path:
        path = saved(name, [_row(0, 'dev', 1)])
        config = path / 'configs/task_config.yaml'
        text = config.read_text().replace('dataset_id: local', 'dataset_id: local, metric_list: [exact]')
        config.write_text(
            text + 'plugin_packages:\n'
            f'  - name: custom\n    module: custom.metrics\n    version: "{version}"\n'
            f'    registrations: {{metric: [{metric}]}}\n'
        )
        return path

    base = run('base', 'exact', '1')
    with pytest.raises(ValueError, match='plugin_packages'):
        compare_runs(base, run('changed', 'exact', '2'))
    unrelated = run('unrelated', 'other', '1')
    assert compare_runs(unrelated, run('unused', 'other', '2')).common == 1


def test_extra_rows_in_an_active_subset_cannot_hide_a_missing_subset(saved: Callable) -> None:
    root = saved('run', [_row(0, 'first', 1), _row(1, 'second', 0)])
    report = root / 'reports/m/demo.json'
    payload = json.loads(report.read_text())
    payload['execution_summary']['subsets'] = {s: {'requested': 1, 'succeeded': 1} for s in ('default', 'other')}
    report.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='subset'):
        compare_runs(root, root)


def test_regression_issues_only_count_each_candidate_once_per_issue(saved: Callable) -> None:
    from evalscope.api.analysis import SampleDiagnosis

    baseline = saved('a', [_row(0, 'A', 1), _row(1, 'B', 1)])
    candidate = saved('b', [_row(9, 'A', 0), _row(8, 'B', 0)])
    comparison = compare_runs(baseline, candidate)
    samples = [
        SampleDiagnosis(
            key={'subset': subset, 'index': index}, task_success=False, score_status='success', observed_types=issues
        )
        for subset, index, issues in [
            ('default', 9, ['tool_error', 'tool_error', 'bad_arguments']),
            ('other', 9, ['bad_arguments']),
            ('default', 0, ['tool_error']),
            ('default', 8, []),
        ]
    ]
    assert comparison.regression_samples(samples) == {'tool_error': [1], 'bad_arguments': [1], 'unexplained': [0]}


def test_web_changes_and_diagnosis_use_candidate_locations(saved: Callable, monkeypatch: pytest.MonkeyPatch) -> None:
    from evalscope.analysis import diagnose_benchmark
    from evalscope.service.app import create_app
    from evalscope.service.blueprints import diagnosis as routes

    a = saved('a', [_row(0, 'A', 1), _row(1, 'B', 0), _row(2, 'C', 1), _row(3, 'D', 0), _row(4, 'E', None)])
    b = saved('b', [_row(7, 'B', 1), _row(8, 'C', 1), _row(9, 'A', 0), _row(10, 'D', 0), _row(11, 'E', 0)])
    client = create_app(outputs=str(a.parent)).test_client()
    url = '/api/v1/reports/compare'
    options = {'baseline': 'a/m', 'candidate': 'b/m', 'dataset': 'demo'}
    first = client.post(url, json=options)
    assert first.status_code == 200, first.data
    assert first.json['diagnosis_status'] == 'missing'
    assert not (b / 'analysis').exists()
    result = first.json['details']
    change = result['comparison']
    assert (change['common'], change['excluded']) == (4, 1)
    assert change['fixed'] == [{'subset': 'default', 'baseline_index': 1, 'candidate_index': 7}]
    assert change['regressed'] == [{'subset': 'default', 'baseline_index': 0, 'candidate_index': 9}]
    assert [m['candidate_index'] for m in result['both_passed']] == [8]
    assert [m['candidate_index'] for m in result['both_failed']] == [10]
    predictions = '/api/v1/reports/runs/b/models/m/predictions?dataset_name=demo&subset_name=default'
    located = client.get(f'{predictions}&index=9').json['predictions']
    assert [(row['Index'], row['GenerationIndex']) for row in located] == [('9', 0)]
    assert len(client.get(predictions).json['predictions']) == 5
    diagnose_benchmark(str(b), 'm', 'demo')
    result = client.post(url, json=options).json
    assert result['diagnosis_status'] == 'ready'
    assert result['regression_samples'] == {'unexplained': [0]}

    selected = []
    monkeypatch.setattr(routes, 'run_in_subprocess', lambda *args: selected.append(args[-1].samples))
    diagnosis = '/api/v1/reports/runs/b/models/m/diagnosis?dataset_name=demo'
    config = {'level': 'diagnose', 'model_id': 'analyst', 'api_url': 'http://localhost/v1', 'regression_baseline': 'a/m'}
    assert client.post(diagnosis, json=config).status_code == 200
    assert client.post(diagnosis, json={**config, 'regression_baseline': 'b/m'}).status_code == 409
    assert [[key.index for key in keys] for keys in selected] == [[9]]
    assert client.post(url, json={**options, 'dataset': '../demo'}).status_code == 400
    assert client.post(url, json={**options, 'baseline': '../m'}).status_code == 400
    assert client.post(url, json={**options, 'subset_weights': {'default': 0}}).status_code == 409
    saved('old', [_row(0, 'A', 0)], version='v2.0')
    incompatible = client.post(url, json={**options, 'baseline': 'old/m'})
    assert incompatible.status_code == 409 and 'evaluation_version' in incompatible.json['error']


@pytest.mark.parametrize('malformed', [False, True])
def test_web_browsing_without_verifiable_settings(saved: Callable, malformed: bool) -> None:
    from evalscope.service.app import create_app

    root = saved('a', [_row(0, 'A', 1)])
    config = root / 'configs/task_config.yaml'
    if malformed:
        config.write_text('invalid: [', encoding='utf-8')
    else:
        config.unlink()
    saved('b', [_row(9, 'A', 0)])
    client = create_app(outputs=str(root.parent)).test_client()
    url = '/api/v1/reports/runs/a/models/m'
    report = client.get(url)
    assert report.status_code == 200
    assert report.json['datasets'] == ['demo'] and report.json['task_config'] == {}
    rows = client.get(f'{url}/predictions?dataset_name=demo&subset_name=default').json['predictions']
    assert [row['Index'] for row in rows] == ['0']
    options = {'baseline': 'a/m', 'candidate': 'b/m', 'dataset': 'demo'}
    assert client.post('/api/v1/reports/compare', json=options).status_code == 409

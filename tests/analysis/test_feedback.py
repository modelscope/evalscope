"""Public feedback contract against saved runs only."""

import json
from argparse import ArgumentParser
from collections.abc import Callable
from pathlib import Path

import pytest

from evalscope.analysis import CaseLabels, TaskBinding, Verdict, analyze_feedback, compare_outcomes, compare_runs
from evalscope.api.agent.trace import AgentTrace
from evalscope.api.analysis.schema import AnalysisFactsConfig
from evalscope.api.evaluator.cache import ReviewResult
from evalscope.cli.analyze import AnalyzeCMD
from evalscope.constants import ScoreStatus
from evalscope.evaluation_versioning import ComparisonIdentity
from tests.analysis.helpers import review


def _row(i: int, prompt: str, answer: str, score: int | None = 1, repeat: int = 0) -> ReviewResult:
    row = review(i, score or 0, output=answer, generation=repeat)
    row.messages[0].content = prompt
    if score is None:
        row.sample_score.score.status = ScoreStatus.TRANSPORT_ERROR
    return row


def test_metric_coverage_and_replay(saved: Callable) -> None:
    a = saved('a', [_row(0, 'A', 'A'), _row(1, 'A', 'A', repeat=1), _row(2, 'B', 'X', None)], repeats=2)
    b = saved('b', [_row(4, 'B', 'B'), _row(5, 'A', 'X'), _row(6, 'A', '?', repeat=1)], repeats=2)
    opts = dict(baseline_dir=a, check_id='keep@1', detail='samples')
    result = analyze_feedback(b, check=lambda q, r: None if r == '?' else q in r, **opts)
    first, second, third = result.samples
    assert first.case_ref == second.case_ref != third.case_ref
    assert first.baseline.record_ref != second.baseline.record_ref
    assert first.transitions == {'task_success': 'both_passed', 'check': 'regressed'}
    assert second.transitions == {'task_success': 'both_passed'}
    assert third.transitions == {'check': 'fixed'}
    original, check = result.overall.metrics.values()
    assert (original.common, original.distinct, original.candidate_score) == (2, 1, 1)
    assert (check.common, check.distinct, check.baseline_score, check.candidate_score) == (2, 2, 0.5, 0.5)
    assert result.overall.passed_but_failed_check == {'baseline': 0, 'candidate': 1}
    decisions = [
        Verdict(record_ref=side.record_ref, verdict=side.values['check'], check_id='keep@1')
        for row in result.samples for side in (row.baseline, row.candidate)
    ]
    assert analyze_feedback(b, verdicts=reversed(decisions), **opts) == result
    partial = analyze_feedback(b, verdicts=decisions[:2], **opts)
    assert partial.overall.metrics['check'].common == 1
    assert partial.samples[1].candidate.unknown['check'] == 'not_submitted'
    with pytest.raises(ValueError, match='Conflicting'):
        analyze_feedback(b, verdicts=[*decisions, decisions[0].model_copy(update={'verdict': False})], **opts)
    with pytest.raises(ValueError, match='check_id'):
        analyze_feedback(b, verdicts=decisions, **{**opts, 'check_id': 'v2'})
    with pytest.raises(ValueError, match='exactly one'):
        analyze_feedback(b, verdicts=[], check=lambda *_: True, **opts)
    path = b / 'reviews/m/demo_default.jsonl'
    path.write_text('\n'.join(reversed(path.read_text().splitlines())) + '\n')
    assert analyze_feedback(b, verdicts=decisions, **opts) == result
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]['sample_score']['score']['prediction'] = 'changed'
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    with pytest.raises(ValueError, match='Stale'):
        analyze_feedback(b, verdicts=decisions, **opts)


def test_explicit_empty_missing_and_unknown(saved: Callable) -> None:
    missing = _row(0, 'A', 'earlier', None)
    missing.sample_score.score.prediction = None
    missing.messages.pop()
    root = saved('a', [missing, _row(1, 'B', '', None)])
    calls = []

    def check(q: str, r: str) -> bool:
        calls.append((q, r))
        return bool(r)

    report = analyze_feedback(root, check=check, check_id='empty', detail='samples')
    assert calls == [('B', '')]
    assert report.samples[0].candidate.unknown['check'] == 'missing_text'
    assert report.overall.metrics['task_success'].candidate_score is None
    assert report.overall.metrics['check'].candidate_score == 0
    with pytest.raises(TypeError, match='bool'):
        analyze_feedback(root, check=lambda *_: 1, check_id='bad')
    with pytest.raises(ZeroDivisionError):
        analyze_feedback(root, check=lambda *_: 1 / 0, check_id='bad')
    with pytest.raises(ValueError, match='No common'):
        compare_runs(root, root)


def test_group_coverage_and_conflicts(saved: Callable) -> None:
    r = _row(0, 'a', 'abc', 0)
    r.sample_score.sample_metadata = {'kind': 'parcel'}
    root = saved('a', [r, _row(1, 'b', 'ok'), _row(2, 'c', 'ok')])
    ref = analyze_feedback(root, detail='samples').samples[0].case_ref
    args = dict(
        labels=[CaseLabels(case_ref=ref, labels={'level': 2})], group_by=['kind', 'level'],
        expected_groups=[dict(kind='parcel', level=1)],
    )
    result = analyze_feedback(root, **args)
    assert [(g.total, g.metrics['task_success'].status) for g in result.groups] == [
        (1, 'sparse'), (2, 'sparse'), (0, 'uncovered')
    ]
    assert result.groups[1].labels == {'kind': None, 'level': None}
    group = analyze_feedback(root, facts=AnalysisFactsConfig(weak_subset_min_samples=1), **args).groups[0]
    assert group.metrics['task_success'].status == 'weak'
    with pytest.raises(ValueError, match='Conflicting labels'):
        analyze_feedback(root, labels=[dict(case_ref=ref, labels={'kind': 'other'})], group_by=['kind'])
    with pytest.raises(ValueError, match='Unknown case_ref'):
        analyze_feedback(root, labels=[dict(case_ref='stale', labels={})])
    with pytest.raises(ValueError):
        CaseLabels(case_ref=ref, labels={'kind': ['mixed']})
    with pytest.raises(ValueError, match='weight'):
        analyze_feedback(root, subset_weights={'wrong': 1})
    weighted = analyze_feedback(root, subset_weights={'default': 1}, check_id='v1', verdicts=[])
    assert weighted.overall.metrics['check'].status == 'missing_weighted_subset'
    assert weighted.overall.metrics['check'].candidate_score is None


def test_detail_is_opt_in_and_selection_keeps_totals(saved: Callable) -> None:
    secret = 'sk-abcdefghijklmnopqrst'
    root = saved('a', [_row(0, 'private prompt', secret + ' ' + 'x' * 5000), _row(1, 'other', 'ok')])
    pairs = compare_outcomes(root, root)
    summary = analyze_feedback(root, baseline_dir=root)
    samples = analyze_feedback(root, baseline_dir=root, detail='samples')
    selected = analyze_feedback(root, baseline_dir=root, detail='evidence', select=pairs.both_passed[:1])
    assert selected.overall == samples.overall == summary.overall
    assert len(selected.samples) == 1
    assert selected.samples[0].candidate.evidence.truncated
    assert selected.samples[0].candidate.evidence.prompt == 'private prompt'
    assert secret not in selected.model_dump_json()
    ref = samples.samples[1].candidate.record_ref
    single = analyze_feedback(root, detail='evidence', select=[ref])
    assert single.overall.total == 2 and len(single.samples) == 1
    assert single.samples[0].candidate.evidence.prompt == 'other'
    with pytest.raises(ValueError, match='Unknown record_ref'):
        analyze_feedback(root, detail='evidence', select=['unknown'])
    assert 'private prompt' not in samples.model_dump_json()
    assert all(s not in summary.model_dump_json() for s in ('record_ref', 'case_ref', 'private prompt', str(root)))
    assert not (root / 'analysis').exists()


def test_select_one_side_and_keep_saved_files(saved: Callable) -> None:
    a = saved('a', [_row(0, 'private', 'original')])
    b = saved('b', [_row(7, 'private', 'updated')])
    before = {p: p.read_bytes() for root in (a, b) for p in root.rglob('*') if p.is_file()}
    ref = analyze_feedback(b, detail='samples').samples[0].candidate.record_ref
    result = analyze_feedback(b, baseline_dir=a, detail='evidence', select=[ref])
    assert result.samples[0].baseline.evidence is None
    assert result.samples[0].candidate.evidence.answer == 'updated'
    assert before == {p: p.read_bytes() for root in (a, b) for p in root.rglob('*') if p.is_file()}
    with pytest.raises(ValueError, match='public code') as exc:
        CaseLabels(case_ref='q', labels={'kind': 'sk-abcdefghijklmnopqrst'})
    assert 'abcdefghijklmnopqrst' not in str(exc.value)


def test_cli_jsonl(saved: Callable, capsys: pytest.CaptureFixture) -> None:
    root = saved('a', [_row(0, 'secret', 'x')])
    sample = analyze_feedback(root, detail='samples').samples[0]
    labels, verdicts = root / 'labels', root / 'verdicts'
    labels.write_text(CaseLabels(case_ref=sample.case_ref, labels={'kind': 'msg'}).model_dump_json())
    verdicts.write_text(Verdict(record_ref=sample.candidate.record_ref, check_id='v1', verdict=False).model_dump_json())
    parser = ArgumentParser()
    AnalyzeCMD.define_args(parser.add_subparsers())
    args = parser.parse_args([
        'analyze', '--run-dir', str(root), '--format', 'json', '--labels', str(labels), '--group-by', 'kind',
        '--verdicts', str(verdicts), '--check-id', 'v1',
    ])
    AnalyzeCMD(args).execute()
    output = capsys.readouterr().out
    assert 'secret' not in output and json.loads(output)['groups'][0]['metrics']['check']['candidate_score'] == 0
    verdicts.write_text('{"verdict": 1}')
    with pytest.raises(ValueError, match='Invalid Verdict at line 1'):
        AnalyzeCMD(args).execute()
    args.level = 'diagnose'
    with pytest.raises(ValueError, match='without diagnosis'):
        AnalyzeCMD(args).execute()


def _agent(saved: Callable, name: str, steps: int, exact: int | None, **task: str) -> Path:
    row = _row(steps, 'find parcel', 'result')
    row.agent_trace = AgentTrace(environment='test', events=[
        dict(type='tool_call', step=i, payload={'name': 'search'}) for i in range(steps)
    ])
    row.sample_score.score.value = {'tool_success': 1.0}
    if exact is not None:
        row.sample_score.score.value['exact_match'] = exact
    row.sample_score.score.metadata = {'scope': None, 'trace_key': name, 'duration_ms': steps * 10}
    if task:
        row.sample_score.sample_metadata = {'feedback_task': task}
    root = saved(name, [row])
    for part, ext in [('reviews', '_default.jsonl'), ('reports', '.json')]:
        folder = root / part / 'm'
        (folder / f'demo{ext}').rename(folder / f'recorded_agent{ext}')
    config = root / 'configs/task_config.yaml'
    config.write_text(config.read_text().replace('demo', 'recorded_agent').replace(
        'dataset_id: local', 'dataset_id: local, extra_params: {snapshot: ' + name + '}'
    ))
    return root


def test_recorded_task_pairing_and_supplemental_manifest(saved: Callable) -> None:
    task = dict(case_id='q', environment='read-only-v1', context='test', verifier='em@1', scope='root')
    a = _agent(saved, 'a', 5, 1, version='v1', **task)
    b = _agent(saved, 'b', 3, 0)
    opts = dict(baseline_dir=a, detail='samples', task_mode=True)
    incomplete = analyze_feedback(b, **opts)
    assert incomplete.overall.metrics['task_success'].common == 0
    ref = next(row.candidate.record_ref for row in incomplete.samples if row.candidate)
    binding = TaskBinding(record_ref=ref, version='v2', **task)
    result = analyze_feedback(b, tasks=[binding], **opts)
    assert result.samples[0].transitions['task_success'] == 'regressed'
    assert result.samples[0].candidate.version == 'v2'
    assert result.overall.metrics['tool_success'].delta == 0
    assert result.overall.metrics['tool_calls'].delta == -2
    assert result.overall.metrics['duration_ms'].delta == -20
    assert result.overall.metrics['historical_tokens'].delta is None
    assert result.overall.metrics['safety_violation'].candidate_score is None
    for field in ('environment', 'scope', 'verifier', 'context'):
        with pytest.raises(ValueError, match='scope|changed'):
            analyze_feedback(b, tasks=[binding.model_copy(update={field: 'changed'})], **opts)
    unknown = _agent(saved, 'c', 4, None, version='v3', **task)
    metrics = analyze_feedback(unknown, **opts).overall.metrics
    assert metrics['tool_success'].common == 1 and metrics['task_success'].common == 0
    with pytest.raises(ValueError, match='single-turn'):
        compare_runs(a, b)
    original = ComparisonIdentity.from_snapshot(a / 'configs/task_config.yaml', 'recorded_agent')
    with pytest.raises(ValueError, match='extra_params'):
        original.check_compatible(ComparisonIdentity.from_snapshot(b / 'configs/task_config.yaml', 'recorded_agent'))


def test_searchqa_example(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture) -> None:
    from examples.agent.searchqa_feedback import Question, convert, main

    dataset = tmp_path / 'dataset.json'
    context = 'read ' * 1000
    dataset.write_text(json.dumps([dict(id=i, question=str(i), context=context, answers=['A']) for i in range(3)]))
    usage = dict(record_id='call1', usage_status='complete', usage=dict(prompt_tokens=100, completion_tokens=8))
    runs = [tmp_path / name for name in ('init', 'last', 'best')]
    for i, run in enumerate(runs):
        directory = run / 'evaluation_results'
        directory.mkdir(parents=True)
        for j in (1, 0):
            messages = [
                dict(role='system', content=f"QA task\n## Your workspace and the framework's records\nrun-{i}-{j}"),
                dict(role='assistant', tool_calls=[dict(id='tool1', tool_name='skill_view')], usage_records=[usage]),
                dict(role='tool', tool_call_id='tool1', content='not exported'),
                dict(role='user', content=f'## Context\n{context}\n\n## Question\n{j}'),
                dict(role='assistant', content='A' if i else 'B', usage_records=[usage] if not j else []),
            ]
            result = dict(messages=messages, score=int(bool(i)), f1_score=1 if i else 0.5, answers=['A'])
            if j and i == 1:
                result = dict(messages=[], score=0)
            (directory / f'{j}.json').write_text(json.dumps(result))
    output = tmp_path / 'reviews'
    monkeypatch.setattr('sys.argv', ['searchqa', str(dataset), *map(str, runs), '--output', str(output),
                                     '--environment', 'env', '--verifier', 'v1'])
    main()
    reports = [json.loads(line) for line in capfd.readouterr().out.splitlines() if line.startswith('{')]
    assert [r['em'] for r in reports[:3]] == [0, 0.5, 1]
    assert reports[1]['missing'] == reports[1]['empty'] == reports[1]['f1_n'] == 1
    assert reports[3]['task_success']['common'] == 1
    assert reports[4]['f1']['common'] == 2 and reports[4]['f1']['delta'] == 0.5
    assert reports[4]['historical_tokens']['common'] == 1
    assert reports[4]['historical_tokens']['candidate_score'] == 108
    opts = dict(baseline_dir=output / 'init', task_mode=True)
    ref = analyze_feedback(output / 'best', detail='samples', **opts).samples[0].candidate.record_ref
    pair, = analyze_feedback(output / 'best', detail='evidence', select=[ref], **opts).samples
    assert pair.transitions['task_success'] == 'fixed' and pair.baseline.values['task_success'] is False
    assert pair.candidate.evidence.prompt.endswith('## Question\n0') and pair.candidate.evidence.truncated
    assert 'skill_view' in pair.candidate.evidence.tools[0] and 'not exported' not in pair.model_dump_json()
    original = runs[0] / 'evaluation_results/0.json'
    original.write_text(original.read_text().replace('QA task', 'Changed instructions'))
    with pytest.raises(ValueError, match='Inconsistent system prompts'):
        convert([Question(**q) for q in json.loads(dataset.read_text())], runs[0], tmp_path / 'bad', 'env', 'v1')

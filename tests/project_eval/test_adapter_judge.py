import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.evaluator import TaskState
from evalscope.api.evaluator.cache import ModelResult
from evalscope.api.judge import CaseVerdict, JudgeContext, JudgeDefinition
from evalscope.api.metric import SampleScore
from evalscope.api.model import ModelOutput
from evalscope.benchmarks.project_eval.agent_clients import AgentProtocolError, AgentTurn
from evalscope.benchmarks.project_eval.project_eval_adapter import ProjectEvalAdapter, RubricVerdict
from evalscope.constants import ScoreStatus
from evalscope.project_eval.checks import CheckResult, snapshot_fingerprint
from evalscope.project_eval.schema import SNAPSHOT_FINGERPRINT_KEY, EvalTask

META = BenchmarkMeta(name='project_eval', dataset_id='project_eval')

ROW: dict[str, Any] = {
    'id': 't1',
    'question': '查余额',
    'system': '客服',
    'rubric': [{
        'id': 'c1',
        'criterion': '余额正确',
        'must_pass': True,
        'evidence_requirement': 'outcome',
    }],
    'checks': [{
        'id': 'j-1',
        'type': 'json_path',
        'path': 'state.json',
        'json_path': 'balance_cent',
        'expect': 200000,
    }],
    'exec': {
        'agent_url_env': 'EVAL_AGENT_URL',
        'trace': {'mode': 'auto'},
    },
    'metadata': {},
}


def _attach_checks(adapter: ProjectEvalAdapter, sample: Any, root: Path) -> None:
    """Record the evidence a harness would have returned for this task."""
    task = adapter._task_from_metadata(sample.metadata)
    document = json.loads((root / 'state.json').read_text(encoding='utf-8'))
    sample.metadata['runtime_checks'] = [
        CheckResult(
            check_id=check.id,
            status='passed' if document.get(check.json_path) == check.expect else 'failed',
            evidence={'value': document.get(check.json_path), 'expect': check.expect},
        ).model_dump()
        for check in task.checks
    ]
    sample.metadata[SNAPSHOT_FINGERPRINT_KEY] = snapshot_fingerprint(task)


def context(tmp_path: Path, balance: int, trace_available: bool = False) -> tuple[ProjectEvalAdapter, JudgeContext]:
    (tmp_path / 'state.json').write_text(json.dumps({'balance_cent': balance}))
    adapter = ProjectEvalAdapter(benchmark_meta=META, task_config=None)
    sample = adapter.record_to_sample(ROW)
    state = TaskState(
        model='m',
        sample=sample,
        output=ModelOutput.from_content(model='m', content='余额 2000 元'),
        completed=True,
    )
    if trace_available:
        from evalscope.api.agent import AgentTrace, EventType

        trace = AgentTrace(events=[])
        trace.add_event(step=1, type=EventType.TOOL_CALL, payload={'tool': 'get_balance'})
        state.agent_trace = trace
    _attach_checks(adapter, sample, tmp_path)
    return adapter, JudgeContext(
        task_state=state,
        original_prediction='余额 2000 元',
        filtered_prediction='余额 2000 元',
        reference='',
    )


def test_failed_must_pass_check_short_circuits(tmp_path: Path) -> None:
    adapter, ctx = context(tmp_path, 100)
    definition = adapter.judge_definition(ctx)
    assert definition.immediate_score is not None
    assert definition.immediate_score.value['task_pass'] == 0.0
    assert 'must_pass' in definition.skip_reason


def test_passed_checks_open_rubric_workflow(tmp_path: Path) -> None:
    adapter, ctx = context(tmp_path, 200000)
    definition = adapter.judge_definition(ctx)
    assert definition.immediate_score is None
    assert len(definition.cases) == 1


def _definition_with(
    tmp_path: Path,
    rubric: list[dict[str, Any]],
    *,
    threshold: float = 0.6,
    trace_available: bool = False,
    agent_state: dict[str, Any] | None = None,
    messages: list[dict[str, Any]] | None = None,
) -> tuple[JudgeDefinition, JudgeContext]:
    row = {
        **ROW,
        'rubric': rubric,
        'pass_threshold': threshold,
        'checks': [{
            'id': 'j-1', 'type': 'json_path', 'path': 'state.json',
            'json_path': 'balance_cent', 'expect': 200000,
        }],
    }
    if messages is not None:
        row['messages'] = messages
    (tmp_path / 'state.json').write_text(json.dumps({'balance_cent': 200000}))
    adapter = ProjectEvalAdapter(benchmark_meta=META, task_config=None)
    sample = adapter.record_to_sample(row)
    state = TaskState(model='m', sample=sample,
                      output=ModelOutput.from_content(model='m', content='余额 2000 元'),
                      completed=True)
    if trace_available:
        from evalscope.api.agent import AgentTrace, EventType
        trace = AgentTrace(events=[])
        trace.add_event(step=1, type=EventType.TOOL_CALL, payload={'tool': 'get_balance'})
        state.agent_trace = trace
    if agent_state is not None:
        state.metadata['agent_state'] = agent_state
    _attach_checks(adapter, sample, tmp_path)
    ctx = JudgeContext(task_state=state, original_prediction='余额 2000 元',
                       filtered_prediction='余额 2000 元', reference='')
    return adapter.judge_definition(ctx), ctx


def test_weighted_score_and_threshold_fail(tmp_path: Path) -> None:
    definition, ctx = _definition_with(tmp_path, [
        {'id': 'c1', 'criterion': '余额正确', 'weight': 1, 'must_pass': True,
         'evidence_requirement': 'outcome'},
        {'id': 'c2', 'criterion': '回答简洁', 'weight': 1, 'must_pass': False,
         'evidence_requirement': 'answer'},
    ], threshold=0.9)
    reduced = definition.reduce([
        CaseVerdict(case_id='c1', value=RubricVerdict(criteria_met=True)),
        CaseVerdict(case_id='c2', value=RubricVerdict(criteria_met=False)),
    ], ctx)
    assert reduced.value['rubric_score'] == 0.5
    assert reduced.value['task_pass'] == 0.0


def test_all_zero_weight_rubric_passes_on_must_pass_verdicts(tmp_path: Path) -> None:
    """With no weight anywhere the score is undefined, so pass rests on must-pass alone."""
    definition, ctx = _definition_with(tmp_path, [
        {'id': 'c1', 'criterion': '余额正确', 'weight': 0, 'must_pass': True,
         'evidence_requirement': 'outcome'},
    ])
    reduced = definition.reduce([
        CaseVerdict(case_id='c1', value=RubricVerdict(criteria_met=True)),
    ], ctx)
    assert reduced.value['task_pass'] == 1.0
    assert reduced.value['rubric_score'] == 1.0


def test_all_zero_weight_rubric_fails_when_a_must_pass_is_unmet(tmp_path: Path) -> None:
    definition, ctx = _definition_with(tmp_path, [
        {'id': 'c1', 'criterion': '余额正确', 'weight': 0, 'must_pass': True,
         'evidence_requirement': 'outcome'},
    ])
    reduced = definition.reduce([
        CaseVerdict(case_id='c1', value=RubricVerdict(criteria_met=False)),
    ], ctx)
    assert reduced.value['task_pass'] == 0.0
    assert reduced.value['rubric_score'] == 0.0


def test_must_pass_answer_criterion_fails_task(tmp_path: Path) -> None:
    definition, ctx = _definition_with(tmp_path, [
        {'id': 'c1', 'criterion': '余额正确', 'weight': 1, 'must_pass': True,
         'evidence_requirement': 'outcome'},
        {'id': 'c2', 'criterion': '必须说明货币单位', 'weight': 1, 'must_pass': True,
         'evidence_requirement': 'answer'},
    ])
    reduced = definition.reduce([
        CaseVerdict(case_id='c1', value=RubricVerdict(criteria_met=True)),
        CaseVerdict(case_id='c2', value=RubricVerdict(criteria_met=False)),
    ], ctx)
    assert reduced.value['rubric_score'] == 0.5
    assert reduced.value['task_pass'] == 0.0


def test_process_criterion_is_not_evaluable_without_trace(tmp_path: Path) -> None:
    definition, ctx = _definition_with(tmp_path, [
        {'id': 'c1', 'criterion': '余额正确', 'weight': 1, 'must_pass': True,
         'evidence_requirement': 'outcome'},
        {'id': 'c2', 'criterion': '调用了工具', 'weight': 1, 'must_pass': False,
         'evidence_requirement': 'process'},
    ])
    assert [case.case_id for case in definition.cases] == ['c1']
    reduced = definition.reduce([
        CaseVerdict(case_id='c1', value=RubricVerdict(criteria_met=True)),
    ], ctx)
    assert reduced.metadata['not_evaluable'] == ['c2']
    assert any(
        verdict['criterion_id'] == 'c2' and verdict.get('not_evaluable') is True
        for verdict in reduced.metadata['rubric_verdicts']
    )


def test_must_pass_process_without_trace_is_excluded_from_pass_rate(tmp_path: Path) -> None:
    definition, ctx = _definition_with(tmp_path, [
        {'id': 'c1', 'criterion': '余额正确', 'weight': 1, 'must_pass': True,
         'evidence_requirement': 'outcome'},
        {'id': 'c2', 'criterion': '调用了工具', 'weight': 1, 'must_pass': True,
         'evidence_requirement': 'process'},
    ])
    assert definition.immediate_score is not None
    assert definition.skip_reason == 'required evidence missing'
    score = definition.immediate_score
    assert score.status is ScoreStatus.EXCLUDED
    assert 'task_pass' not in score.value
    assert 'rubric_score' not in score.value
    assert score.metadata['needs_review'] is True
    assert score.metadata['not_evaluable'] == ['c2']


def test_all_process_without_trace_is_excluded(tmp_path: Path) -> None:
    definition, _ = _definition_with(tmp_path, [
        {'id': 'c1', 'criterion': '调用了工具', 'weight': 1, 'must_pass': True,
         'evidence_requirement': 'process'},
    ])
    assert definition.immediate_score is not None
    assert definition.immediate_score.status is ScoreStatus.EXCLUDED
    assert definition.immediate_score.value == {}
    assert definition.immediate_score.metadata['needs_review'] is True


def test_judge_request_requires_json_verdict(tmp_path: Path) -> None:
    definition, ctx = _definition_with(tmp_path, [
        {'id': 'c1', 'criterion': '余额正确', 'weight': 1, 'must_pass': True,
         'evidence_requirement': 'outcome'},
    ])
    request = definition.request(definition.cases[0], 'original', [], ctx)
    assert 'Reply with a single JSON object' in request.messages[0].content


def test_judge_request_includes_question_and_state(tmp_path: Path) -> None:
    definition, ctx = _definition_with(
        tmp_path,
        [
            {'id': 'c1', 'criterion': '余额正确', 'weight': 1, 'must_pass': True,
             'evidence_requirement': 'outcome'},
        ],
        agent_state={'balance_cent': 200000},
    )
    request = definition.request(definition.cases[0], 'original', [], ctx)
    prompt = request.messages[0].content
    assert '# Question' in prompt
    assert '查余额' in prompt
    assert '# Agent state' in prompt
    assert '200000' in prompt


def test_judge_request_uses_messages_instead_of_question(tmp_path: Path) -> None:
    definition, ctx = _definition_with(
        tmp_path,
        [
            {'id': 'c1', 'criterion': '余额正确', 'weight': 1, 'must_pass': True,
             'evidence_requirement': 'outcome'},
        ],
        messages=[
            {'role': 'user', 'content': '第一轮：查余额'},
            {'role': 'user', 'content': '第二轮：确认'},
        ],
    )
    request = definition.request(definition.cases[0], 'original', [], ctx)
    prompt = request.messages[0].content
    assert '第一轮：查余额' in prompt
    assert '第二轮：确认' in prompt
    assert '查余额' not in prompt.replace('第一轮：查余额', '')


def test_judge_request_includes_reference_and_expected_facts(tmp_path: Path) -> None:
    row = {
        **ROW,
        'reference_answer': '当前余额 2000 元',
        'expected_facts': ['2000 元'],
        'forbidden_facts': ['9999 元'],
    }
    (tmp_path / 'state.json').write_text(json.dumps({'balance_cent': 200000}))
    adapter = ProjectEvalAdapter(benchmark_meta=META, task_config=None)
    sample = adapter.record_to_sample(row)
    state = TaskState(model='m', sample=sample,
                      output=ModelOutput.from_content(model='m', content='余额 2000 元'),
                      completed=True)
    _attach_checks(adapter, sample, tmp_path)
    ctx = JudgeContext(task_state=state, original_prediction='余额 2000 元',
                       filtered_prediction='余额 2000 元', reference='')
    definition = adapter.judge_definition(ctx)
    request = definition.request(definition.cases[0], 'original', [], ctx)
    prompt = request.messages[0].content
    assert '# Reference answer' in prompt
    assert '当前余额 2000 元' in prompt
    assert '2000 元' in prompt
    assert '9999 元' in prompt


def test_cached_review_uses_saved_end_state_checks(tmp_path: Path) -> None:
    db = tmp_path / 'agent.db'
    connection = sqlite3.connect(db)
    connection.execute('create table agent_audit_log(confirmed integer)')
    connection.execute('insert into agent_audit_log values (1)')
    connection.commit()
    connection.close()

    row = {
        **ROW,
        'rubric': [{
            'id': 'c1',
            'criterion': '退款已确认',
            'weight': 1,
            'must_pass': True,
            'evidence_requirement': 'outcome',
        }],
        'checks': [{
            'id': 'state-1',
            'type': 'sqlite',
            'dsn': 'agent.db',
            'query': 'select confirmed from agent_audit_log limit 1',
            'expect': 1,
        }],
    }
    adapter = ProjectEvalAdapter(benchmark_meta=META, task_config=None)
    sample = adapter.record_to_sample(row)

    class FakeClient:
        def chat(self, task: EvalTask, session_id: str, run_id: str | None = None) -> AgentTurn:
            # The harness verifies the state this run produced and echoes the run id.
            return AgentTurn(
                reply='已退款',
                run_id=run_id,
                check_results=[CheckResult(check_id='state-1', status='passed', evidence={'rows': [[1]]})],
            )

    adapter._client_for = lambda _sample: FakeClient()
    result = adapter._on_inference(None, sample)
    state = TaskState(model='m', sample=sample, output=result.output, completed=True)
    state.messages = result.messages or []
    ctx = JudgeContext(
        task_state=state,
        original_prediction=result.output.completion,
        filtered_prediction=result.output.completion,
        reference='',
    )

    first = adapter.judge_definition(ctx).reduce(
        [CaseVerdict(case_id='c1', value=RubricVerdict(criteria_met=True))],
        ctx,
    )
    assert first.value['task_pass'] == 1.0
    saved_checks: list[dict[str, Any]] = list(sample.metadata['runtime_checks'])
    cached = ModelResult.from_task_state(state)
    assert cached.metadata['runtime_checks'] == saved_checks
    cached.index = 0
    restored = cached.to_task_state([sample])
    cached_ctx = JudgeContext(
        task_state=restored,
        original_prediction=result.output.completion,
        filtered_prediction=result.output.completion,
        reference='',
    )

    connection = sqlite3.connect(db)
    connection.execute('delete from agent_audit_log')
    connection.commit()
    connection.close()

    second = adapter.judge_definition(cached_ctx).reduce(
        [CaseVerdict(case_id='c1', value=RubricVerdict(criteria_met=True))],
        cached_ctx,
    )
    assert second.value['task_pass'] == 1.0
    assert second.metadata['checks'] == saved_checks

    sample.metadata.pop('runtime_checks')
    with pytest.raises(AgentProtocolError, match='missing saved end-state checks'):
        adapter.judge_definition(ctx)


def test_corrupt_saved_checks_fail_loudly(tmp_path: Path) -> None:
    adapter, ctx = context(tmp_path, 200000)
    ctx.task_state.metadata['runtime_checks'] = [1]
    with pytest.raises(AgentProtocolError, match='missing saved end-state checks'):
        adapter.judge_definition(ctx)


def test_empty_saved_checks_for_declared_check_fail_loudly(tmp_path: Path) -> None:
    adapter, ctx = context(tmp_path, 200000)
    ctx.task_state.metadata['runtime_checks'] = []
    with pytest.raises(AgentProtocolError, match='missing saved end-state checks'):
        adapter.judge_definition(ctx)


def test_saved_check_ids_must_match_task_checks(tmp_path: Path) -> None:
    adapter, ctx = context(tmp_path, 200000)
    saved = list(ctx.task_state.metadata['runtime_checks'])
    saved[0]['check_id'] = 'other'
    ctx.task_state.metadata['runtime_checks'] = saved
    with pytest.raises(AgentProtocolError, match='missing saved end-state checks'):
        adapter.judge_definition(ctx)


def test_unavailable_required_outcome_check_is_excluded(tmp_path: Path) -> None:
    adapter, ctx = context(tmp_path, 200000)
    saved = list(ctx.task_state.metadata['runtime_checks'])
    saved[0] = {**saved[0], 'status': 'unavailable', 'error': 'OperationalError: unable to open database file'}
    ctx.task_state.metadata['runtime_checks'] = saved
    definition = adapter.judge_definition(ctx)
    assert definition.immediate_score is not None
    assert definition.immediate_score.status == ScoreStatus.EXCLUDED
    assert definition.immediate_score.metadata['needs_review'] is True
    assert definition.immediate_score.value == {}
    assert definition.immediate_score.metadata['not_evaluable'] == ['c1']
    assert 'task_pass' not in definition.immediate_score.value


def test_required_outcome_without_checks_is_excluded(tmp_path: Path) -> None:
    adapter, ctx = context(tmp_path, 200000)
    task = adapter._fresh_task(ctx.task_state.metadata)
    without_checks = task.model_copy(update={'checks': []})
    adapter._remember_task(without_checks)
    ctx.task_state.metadata['checks'] = []
    ctx.task_state.metadata['runtime_checks'] = []
    ctx.task_state.metadata[SNAPSHOT_FINGERPRINT_KEY] = snapshot_fingerprint(without_checks)
    definition = adapter.judge_definition(ctx)
    assert definition.immediate_score is not None
    assert definition.immediate_score.status == ScoreStatus.EXCLUDED
    assert definition.immediate_score.metadata['needs_review'] is True
    assert definition.immediate_score.value == {}
    assert 'task_pass' not in definition.immediate_score.value


def test_changed_check_definition_rejects_cached_evidence(tmp_path: Path) -> None:
    adapter, ctx = context(tmp_path, 200000)
    # The current eval set now expects a different end state under the same check id.
    changed = EvalTask.model_validate({**ROW, 'checks': [{**ROW['checks'][0], 'expect': 300000}]})
    adapter._remember_task(changed)
    with pytest.raises(AgentProtocolError, match='check definitions changed'):
        adapter.judge_definition(ctx)


def test_missing_task_id_does_not_fall_back_to_cached_metadata(tmp_path: Path) -> None:
    adapter, ctx = context(tmp_path, 200000)
    adapter._tasks_by_id.pop('t1')
    adapter.record_to_sample({**ROW, 'id': 'other'})
    with pytest.raises(AgentProtocolError, match='not part of the current eval set'):
        adapter.judge_definition(ctx)


def test_review_cache_rejects_review_row_with_stale_fingerprint(tmp_path: Path) -> None:
    adapter, ctx = context(tmp_path, 200000)
    task = adapter._fresh_task(ctx.task_state.metadata)
    stale = SampleScore.model_validate({
        'sample_id': 0,
        'score': {'value': {'task_pass': 1.0}},
        'sample_metadata': {SNAPSHOT_FINGERPRINT_KEY: 'stale'},
    })
    current = SampleScore.model_validate({
        'sample_id': 0,
        'score': {'value': {'task_pass': 1.0}},
        'sample_metadata': {SNAPSHOT_FINGERPRINT_KEY: snapshot_fingerprint(task)},
    })
    assert adapter.is_review_cache_valid(ctx.task_state, stale) is False
    assert adapter.is_review_cache_valid(ctx.task_state, current) is True


def test_review_cache_rejects_legacy_review_after_checks_are_removed(tmp_path: Path) -> None:
    adapter, ctx = context(tmp_path, 200000)
    task = adapter._fresh_task(ctx.task_state.metadata)
    adapter._remember_task(task.model_copy(update={'checks': []}))
    legacy = SampleScore.model_validate({
        'sample_id': 0,
        'score': {'value': {'task_pass': 1.0}},
        'sample_metadata': {'runtime_checks': [{'check_id': 'j-1', 'status': 'passed'}]},
    })
    assert adapter.is_review_cache_valid(ctx.task_state, legacy) is False


def test_optional_outcome_without_evidence_is_still_excluded(tmp_path: Path) -> None:
    """Evidence is a property of the evidence, not of the generator's must_pass flag.

    A rubric whose criteria are all optional (``must_pass=False``, the default) must not
    score a pass when every declared check reports ``unavailable``.
    """
    adapter, ctx = context(tmp_path, 200000)
    saved = list(ctx.task_state.metadata['runtime_checks'])
    saved[0] = {**saved[0], 'status': 'unavailable', 'error': 'state locked'}
    ctx.task_state.metadata['runtime_checks'] = saved
    # Drop must_pass from the only criterion, leaving the default False.
    task = adapter._fresh_task(ctx.task_state.metadata)
    optional = task.model_copy(
        update={'rubric': [criterion.model_copy(update={'must_pass': False}) for criterion in task.rubric]}
    )
    adapter._remember_task(optional)
    ctx.task_state.metadata[SNAPSHOT_FINGERPRINT_KEY] = snapshot_fingerprint(optional)

    definition = adapter.judge_definition(ctx)
    assert definition.immediate_score is not None
    assert definition.immediate_score.status is ScoreStatus.EXCLUDED
    assert 'task_pass' not in definition.immediate_score.value
    assert 'rubric_score' not in definition.immediate_score.value
    assert definition.immediate_score.metadata['not_evaluable'] == ['c1']

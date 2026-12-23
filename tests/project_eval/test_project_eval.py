"""project_eval: the JSONL contract, the adapter's evidence binding, and an end-to-end run."""

import json
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from evalscope import TaskConfig, run_task
from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.evaluator import TaskState
from evalscope.api.judge import JudgeContext
from evalscope.api.metric import SampleScore
from evalscope.api.model import ModelOutput
from evalscope.benchmarks.project_eval.project_eval_adapter import (
    AgentProtocolError,
    ProjectEvalAdapter,
    chat_agent,
)
from evalscope.benchmarks.project_eval.schema import (
    RUN_ID_KEY,
    RUNTIME_CHECKS_KEY,
    SNAPSHOT_FINGERPRINT_KEY,
    CheckResult,
    EvalTask,
    saved_checks,
    snapshot_fingerprint,
)
from evalscope.constants import ScoreStatus
from evalscope.report.data_frames import get_model_prediction

META = BenchmarkMeta(name='project_eval', dataset_id='project_eval')
ROW: dict[str, Any] = {
    'id': 't1',
    'question': '查余额',
    'checks': [{'id': 'j-1', 'type': 'file_exists', 'path': 'state.json'}],
}


def make_adapter(reply: str = '已处理', results: list[CheckResult] | None = None) -> ProjectEvalAdapter:
    """An adapter whose Agent call is stubbed, so no HTTP server is needed to drive inference."""
    config = TaskConfig(model='m', eval_type='mock_llm', datasets=['project_eval'],
                        dataset_args={'project_eval': {'agent_url': 'http://agent'}})
    adapter = ProjectEvalAdapter(benchmark_meta=META, task_config=config)
    adapter.transport = lambda url, payload, timeout: {
        'reply': reply,
        'run_id': payload['run_id'],
        **({'checks': [result.model_dump() for result in results]} if results is not None else {}),
    }
    return adapter


def infer(adapter: ProjectEvalAdapter, row: dict[str, Any] | None = None) -> Any:
    sample = adapter.record_to_sample(row or ROW)
    adapter._on_inference(None, sample)
    return sample


def judge(adapter: ProjectEvalAdapter, row: dict[str, Any] | None = None) -> Any:
    """Run inference so the sample carries the evidence and fingerprint, then score it."""
    sample = infer(adapter, row)
    state = TaskState(model='m', sample=sample, output=ModelOutput.from_content('m', 'ok'), completed=True)
    ctx = JudgeContext(task_state=state, original_prediction='ok', filtered_prediction='ok', reference='')
    return adapter.judge_definition(ctx).immediate_score


# -- the JSONL contract -----------------------------------------------------


def test_loads_a_task_and_keeps_unknown_check_fields() -> None:
    task = EvalTask.model_validate({**ROW, 'messages': [{'role': 'user', 'content': '查余额'}]})
    assert task.id == 't1'
    assert task.reference_answer == ''
    assert task.messages[0].content == '查余额'
    # Check definitions are forwarded to the harness verbatim, so extra fields survive.
    assert task.checks[0].path == 'state.json'


@pytest.mark.parametrize('overrides', [{'id': ''}, {'question': ''}])
def test_rejects_an_empty_id_or_question(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        EvalTask.model_validate({**ROW, **overrides})


def test_rejects_duplicate_check_ids() -> None:
    with pytest.raises(ValidationError, match='check ids must be unique'):
        EvalTask.model_validate({**ROW, 'checks': [{'id': 'j-1'}, {'id': 'j-1'}]})


def test_saved_checks_round_trip_and_reject_unusable_records() -> None:
    saved = saved_checks({RUNTIME_CHECKS_KEY: [{'check_id': 'j-1', 'status': 'passed'}]})
    assert saved is not None
    assert saved[0].status == 'passed'

    # A record from the old boolean contract must not be read as a status.
    assert saved_checks({RUNTIME_CHECKS_KEY: [{'check_id': 'c1', 'ok': True}]}) is None
    assert saved_checks({}) is None
    assert saved_checks({RUNTIME_CHECKS_KEY: 'nope'}) is None
    assert saved_checks(None) is None


def test_fingerprint_changes_with_everything_execution_reads() -> None:
    def fingerprint(**overrides: Any) -> str:
        return snapshot_fingerprint(EvalTask.model_validate({**ROW, **overrides}))

    base = fingerprint()
    assert fingerprint() == base
    for changed in [
        {'question': '查一下余额'},
        {'version': 2},
        {'checks': []},
        {'system': '别的'},
        {'agent_url_env': 'OTHER_AGENT_URL'},  # selects which Agent the run talks to
    ]:
        assert fingerprint(**changed) != base


def test_fingerprint_ignores_fields_execution_never_reads() -> None:
    """Editing provenance or the stored target must not cost a run."""
    base = snapshot_fingerprint(EvalTask.model_validate(ROW))
    assert snapshot_fingerprint(EvalTask.model_validate({**ROW, 'metadata': {'note': 'v2'}})) == base
    assert snapshot_fingerprint(EvalTask.model_validate({**ROW, 'reference_answer': '余额 2000 元'})) == base
    # A multi-turn task sends messages, so question is only a label there.
    messages = [{'role': 'user', 'content': '第一轮'}]
    assert snapshot_fingerprint(
        EvalTask.model_validate({**ROW, 'question': 'A', 'messages': messages})
    ) == snapshot_fingerprint(EvalTask.model_validate({**ROW, 'question': 'B', 'messages': messages}))


# -- the REST envelope ------------------------------------------------------


def test_chat_sends_system_run_id_and_check_definitions() -> None:
    task = EvalTask.model_validate({**ROW, 'system': '客服'})
    calls: list[dict[str, Any]] = []

    def transport(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        calls.append(payload)
        return {
            'reply': 'done',
            'run_id': payload['run_id'],
            'checks': [{'check_id': 'j-1', 'status': 'passed', 'evidence': {'rows': [[1]]}}],
        }

    replies, results = chat_agent('http://agent', task, 't1', 'run-1', transport)
    assert [message.content for message in replies] == ['done']
    assert calls[0]['system'] == '客服'
    assert calls[0]['run_id'] == 'run-1'
    assert calls[0]['checks'] == [task.checks[0].model_dump()]
    assert results is not None and results[0].status == 'passed'


@pytest.mark.parametrize(
    'response, message',
    [
        ({'steps': []}, 'missing reply'),
        ({'reply': 'done', 'checks': [{'check_id': 'j-1', 'status': 'passed'}]}, 'echo the request run_id'),
        ({'reply': 'done', 'run_id': 'run-1', 'checks': [{'check_id': 'j-1', 'status': 'ok'}]}, 'invalid check'),
    ],
)
def test_chat_rejects_a_reply_it_cannot_attribute(response: dict[str, Any], message: str) -> None:
    task = EvalTask.model_validate(ROW)
    with pytest.raises(AgentProtocolError, match=message):
        chat_agent('http://agent', task, 't1', 'run-1', lambda *a, **k: response)


def test_multi_turn_only_keeps_the_last_turns_evidence() -> None:
    """An earlier turn's checks describe an intermediate state, not the end state."""
    task = EvalTask.model_validate({**ROW, 'messages': [{'role': 'user', 'content': '第一轮'},
                                                       {'role': 'user', 'content': '确认'}]})
    calls: list[dict[str, Any]] = []

    def transport(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        calls.append(payload)
        if len(calls) == 1:
            return {'reply': '预览', 'run_id': payload['run_id'], 'checks': [{'check_id': 'j-1', 'status': 'passed'}]}
        return {'reply': '完成', 'run_id': payload['run_id']}

    assert chat_agent('http://agent', task, 't1', 'run-1', transport)[1] is None


def test_multi_turn_keeps_every_assistant_reply_in_the_transcript() -> None:
    """The stored conversation is what a human reviews, so it must not drop a turn."""
    task = EvalTask.model_validate({**ROW, 'messages': [{'role': 'user', 'content': '第一轮'},
                                                       {'role': 'user', 'content': '确认'}]})
    replies, _ = chat_agent(
        'http://agent', task, 't1', 'run-1',
        lambda url, payload, timeout: {'reply': f'reply-to-{payload["message"]}', 'run_id': payload['run_id']},
    )
    assert [message.content for message in replies] == ['reply-to-第一轮', 'reply-to-确认']


# -- run-level evidence binding ---------------------------------------------


def test_evidence_is_saved_with_the_run_that_produced_it() -> None:
    adapter = make_adapter(results=[CheckResult(check_id='j-1', status='passed')])
    sample = infer(adapter)
    assert sample.metadata[RUN_ID_KEY]
    task = adapter._task_for(sample.metadata)
    assert sample.metadata[SNAPSHOT_FINGERPRINT_KEY] == snapshot_fingerprint(task, adapter._agent_url(task))
    assert sample.metadata[RUNTIME_CHECKS_KEY][0]['status'] == 'passed'


def test_a_silent_harness_leaves_the_checks_unresolved() -> None:
    """Reading live state instead would let one run credit an earlier run's state."""
    saved = infer(make_adapter()).metadata[RUNTIME_CHECKS_KEY]
    assert [result['status'] for result in saved] == ['unavailable']
    assert 'harness returned no results' in saved[0]['error']


def test_results_for_other_checks_are_rejected() -> None:
    adapter = make_adapter(results=[CheckResult(check_id='other', status='passed')])
    with pytest.raises(AgentProtocolError, match='do not match the task'):
        infer(adapter)


def test_repeats_above_one_is_rejected_before_expansion(tmp_path: Path) -> None:
    """One task with repeats=2 is not a duplicate; it is an unsupported stateful rerun."""
    eval_set = tmp_path / 'eval_set.v1.jsonl'
    eval_set.write_text(json.dumps(ROW), encoding='utf-8')
    config = TaskConfig(
        model='m',
        eval_type='mock_llm',
        datasets=['project_eval'],
        dataset_args={'project_eval': {'local_path': str(eval_set)}},
        repeats=2,
        work_dir=str(tmp_path / 'outputs'),
        no_timestamp=True,
    )
    adapter = ProjectEvalAdapter(benchmark_meta=BenchmarkMeta(name='project_eval', dataset_id=str(eval_set)),
                                 task_config=config)
    with pytest.raises(ValueError, match='does not support repeats > 1'):
        adapter.load_dataset()


# -- cache hooks ------------------------------------------------------------


def test_prediction_cache_row_must_match_the_task_now_at_its_index() -> None:
    adapter = make_adapter(results=[CheckResult(check_id='j-1', status='passed')])
    sample = infer(adapter)
    state = TaskState(model='m', sample=sample, output=ModelOutput.from_content('m', 'ok'), completed=True)

    assert adapter.is_prediction_cache_valid(state, sample) is True
    moved = sample.model_copy(deep=True)
    moved.metadata['id'] = 'other'
    assert adapter.is_prediction_cache_valid(state, moved) is False


def test_review_cache_row_must_belong_to_the_same_run() -> None:
    """The snapshot cannot tell two runs apart, but their evidence differs."""
    adapter = make_adapter(results=[CheckResult(check_id='j-1', status='passed')])
    sample = infer(adapter)
    state = TaskState(model='m', sample=sample, output=ModelOutput.from_content('m', 'ok'), completed=True)

    def valid(metadata: dict[str, Any]) -> bool:
        score = SampleScore.model_validate({
            'sample_id': 0,
            'score': {'value': {'task_pass': 1.0}},
            'sample_metadata': metadata,
        })
        return adapter.is_review_cache_valid(state, score)

    fingerprint = sample.metadata[SNAPSHOT_FINGERPRINT_KEY]
    assert valid({SNAPSHOT_FINGERPRINT_KEY: 'stale'}) is False
    assert valid({SNAPSHOT_FINGERPRINT_KEY: fingerprint, RUN_ID_KEY: 'another-run'}) is False
    # A row without a run id predates run binding, so it cannot be attributed to this run.
    assert valid({SNAPSHOT_FINGERPRINT_KEY: fingerprint}) is False
    assert valid({SNAPSHOT_FINGERPRINT_KEY: fingerprint, RUN_ID_KEY: sample.metadata[RUN_ID_KEY]}) is True

    # Two rows that both predate run binding must not be accepted just because both are empty.
    legacy = sample.model_copy(deep=True)
    legacy.metadata.pop(RUN_ID_KEY)
    legacy_state = TaskState(model='m', sample=legacy, output=ModelOutput.from_content('m', 'ok'), completed=True)
    legacy_row = SampleScore.model_validate({
        'sample_id': 0,
        'score': {'value': {'task_pass': 1.0}},
        'sample_metadata': {SNAPSHOT_FINGERPRINT_KEY: fingerprint},
    })
    assert adapter.is_review_cache_valid(legacy_state, legacy_row) is False


def test_cache_row_is_rejected_when_the_agent_endpoint_changed() -> None:
    """Pointing a cached run at a different Agent must re-execute, not replay its evidence."""
    adapter = make_adapter(results=[CheckResult(check_id='j-1', status='passed')])
    sample = infer(adapter)
    state = TaskState(model='m', sample=sample, output=ModelOutput.from_content('m', 'ok'), completed=True)
    assert adapter.is_prediction_cache_valid(state, sample) is True

    # Point the same cached row at a different Agent: the resolved URL is part of the digest.
    adapter._agent_url = lambda task: 'http://another-agent'
    assert adapter.is_prediction_cache_valid(state, sample) is False
    with pytest.raises(AgentProtocolError, match='check definitions changed'):
        adapter.judge_definition(
            JudgeContext(
                task_state=state, original_prediction='ok', filtered_prediction='ok', reference=''
            )
        )


def test_a_duplicate_id_is_rejected_whichever_loader_is_used(tmp_path: Path) -> None:
    """The guard lives on load_dataset, so a hub load cannot bypass it."""
    eval_set = tmp_path / 'eval_set.v1.jsonl'
    eval_set.write_text(
        '\n'.join(json.dumps({**ROW, 'question': q, 'checks': [{'id': c}]}) for q, c in
                  [('Q-FIRST', 'first'), ('Q-SECOND', 'second')]),
        encoding='utf-8',
    )
    config = TaskConfig(model='m', eval_type='mock_llm', datasets=['project_eval'],
                        dataset_args={'project_eval': {'local_path': str(eval_set)}},
                        work_dir=str(tmp_path / 'outputs'), no_timestamp=True)
    adapter = ProjectEvalAdapter(benchmark_meta=BenchmarkMeta(name='project_eval', dataset_id=str(eval_set)),
                                 task_config=config)
    with pytest.raises(ValueError, match='duplicate task id'):
        adapter.load_dataset()


# -- scoring ----------------------------------------------------------------


@pytest.mark.parametrize(
    'statuses, expected_value, expected_status, needs_review',
    [
        (['passed'], 1.0, ScoreStatus.SUCCESS, False),
        (['failed'], 0.0, ScoreStatus.SUCCESS, False),
        (['passed', 'failed'], 0.0, ScoreStatus.SUCCESS, False),
        (['unavailable'], None, ScoreStatus.EXCLUDED, True),
        (['passed', 'unavailable'], None, ScoreStatus.EXCLUDED, True),
    ],
)
def test_scoring_reads_the_saved_evidence(
    statuses: list[str], expected_value: float | None, expected_status: ScoreStatus, needs_review: bool
) -> None:
    row = {**ROW, 'checks': [{'id': f'j-{index}'} for index in range(len(statuses))]}
    results = [CheckResult(check_id=f'j-{index}', status=status) for index, status in enumerate(statuses)]
    score = judge(make_adapter(results=results), row)

    assert score.status is expected_status
    assert score.value.get('task_pass') == expected_value
    assert score.metadata['needs_review'] is needs_review


@pytest.mark.parametrize('stray', [[], [{'check_id': 'stale', 'status': 'failed'}]])
def test_a_task_without_checks_is_excluded(stray: list[dict[str, Any]]) -> None:
    """A task that declares no checks has nothing to fail, whatever evidence was saved."""
    adapter = make_adapter()
    sample = adapter.record_to_sample({**ROW, 'checks': []})
    sample.metadata[RUNTIME_CHECKS_KEY] = stray
    task = adapter._task_for(sample.metadata)
    sample.metadata[SNAPSHOT_FINGERPRINT_KEY] = snapshot_fingerprint(task, adapter._agent_url(task))
    state = TaskState(model='m', sample=sample, output=ModelOutput.from_content('m', 'ok'), completed=True)
    score = adapter.judge_definition(
        JudgeContext(task_state=state, original_prediction='ok', filtered_prediction='ok', reference='')
    ).immediate_score
    assert score.status is ScoreStatus.EXCLUDED
    assert score.metadata['needs_review'] is True


def test_a_changed_definition_rejects_the_saved_evidence() -> None:
    adapter = make_adapter(results=[CheckResult(check_id='j-1', status='passed')])
    sample = infer(adapter)
    # The eval set now expects a different end state under the same check id.
    adapter._tasks_by_id['t1'] = EvalTask.model_validate(
        {**ROW, 'checks': [{'id': 'j-1', 'type': 'file_exists', 'path': 'other.json'}]}
    )
    state = TaskState(model='m', sample=sample, output=ModelOutput.from_content('m', 'ok'), completed=True)
    with pytest.raises(AgentProtocolError, match='check definitions changed'):
        adapter.judge_definition(
            JudgeContext(task_state=state, original_prediction='ok', filtered_prediction='ok', reference='')
        )


@pytest.mark.parametrize(
    'saved',
    [[1], [], [{'check_id': 'other', 'status': 'passed'}]],  # corrupt, empty, ids do not match
)
def test_unusable_saved_checks_fail_loudly(saved: list[Any]) -> None:
    adapter = make_adapter(results=[CheckResult(check_id='j-1', status='passed')])
    sample = infer(adapter)
    sample.metadata[RUNTIME_CHECKS_KEY] = saved
    state = TaskState(model='m', sample=sample, output=ModelOutput.from_content('m', 'ok'), completed=True)
    with pytest.raises(AgentProtocolError, match='missing saved end-state checks'):
        adapter.judge_definition(
            JudgeContext(task_state=state, original_prediction='ok', filtered_prediction='ok', reference='')
        )


# -- end to end -------------------------------------------------------------

Responder = Callable[[dict[str, Any]], dict[str, Any]]


@contextmanager
def harness(respond: Responder) -> Iterator[int]:
    """Serve the business Agent and a stub judge on one port for the duration of a run."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get('content-length', '0'))
            request = json.loads(self.rfile.read(length) or b'{}')
            if self.path.endswith('/v1/eval/chat'):
                response = respond(request)
            else:
                response = {
                    'id': 'stub',
                    'model': 'stub-judge',
                    'choices': [{'message': {'content': json.dumps({'explanation': 'ok', 'criteria_met': True})}}],
                }
            body = json.dumps(response).encode()
            self.send_response(200)
            self.send_header('content-type', 'application/json')
            self.send_header('content-length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()


def run_eval(tmp_path: Path, eval_set: Path, port: int, **config: Any) -> None:
    run_task(TaskConfig(
        model='agent',
        eval_type='mock_llm',
        datasets=['project_eval'],
        dataset_args={'project_eval': {'local_path': str(eval_set), 'agent_url': f'http://127.0.0.1:{port}'}},
        eval_batch_size=1,
        work_dir=str(tmp_path / config.pop('output_dir', 'outputs')),
        no_timestamp=True,
        judge={'strategy': 'llm', 'models': {
            'model_id': 'stub-judge',
            'api_url': f'http://127.0.0.1:{port}/v1',
            'api_key': 'EMPTY',
            'eval_type': 'openai_api',
        }},
        **config,
    ))


def e2e_task(task_id: str, expect: int = 1) -> dict[str, Any]:
    return {
        'id': task_id,
        'version': 1,
        'question': '新建一个订单',
        'checks': [{
            'id': 'order-created',
            'type': 'sqlite',
            'dsn': 'state.db',
            'query': f"select count(*) from orders where session_id='{task_id}'",
            'expect': expect,
        }],
    }


def scores(tmp_path: Path, output_dir: str = 'outputs') -> dict[str, tuple[float, int]]:
    reports = list((tmp_path / output_dir / 'reports').glob('*/*.json'))
    assert reports, 'report was not written'
    report = json.loads(reports[0].read_text(encoding='utf-8'))
    return {metric['identity']['name']: (metric['score'], metric['num']) for metric in report['metrics']}


def test_e2e_evidence_separates_a_state_change_from_an_identical_reply(tmp_path: Path) -> None:
    """Both tasks return the same reply; only the one whose action changed state passes."""
    eval_set = tmp_path / 'eval_set.v1.jsonl'
    eval_set.write_text('\n'.join(json.dumps(e2e_task(name)) for name in ['changed', 'nochange']), encoding='utf-8')
    db_path = tmp_path / 'state.db'
    with sqlite3.connect(db_path) as connection:
        connection.execute('create table orders(session_id text not null)')
    requests: list[dict[str, Any]] = []

    def respond(request: dict[str, Any]) -> dict[str, Any]:
        session_id = request['session_id']
        requests.append(request)
        with sqlite3.connect(db_path) as connection:
            if session_id == 'changed':
                connection.execute('insert into orders(session_id) values (?)', (session_id,))
            value = connection.execute(f"select count(*) from orders where session_id='{session_id}'").fetchone()[0]
        return {
            'reply': '已处理',
            'run_id': request['run_id'],
            'checks': [{'check_id': 'order-created', 'status': 'passed' if value else 'failed'}],
        }

    with harness(respond) as port:
        run_eval(tmp_path, eval_set, port)

    assert len(requests) == 2
    # Every call carries a fresh run id, so the harness can scope its state per run.
    assert len({request['run_id'] for request in requests}) == 2
    assert scores(tmp_path)['task_pass'] == (0.5, 2)


def test_e2e_a_second_run_gets_its_own_evidence(tmp_path: Path) -> None:
    eval_set = tmp_path / 'eval_set.v1.jsonl'
    eval_set.write_text(json.dumps(e2e_task('t1')), encoding='utf-8')
    runs: dict[str, set[str]] = {}

    def respond(request: dict[str, Any]) -> dict[str, Any]:
        state = runs.setdefault(request['run_id'], set())
        if len(runs) == 1:
            state.add('order')
        return {
            'reply': '已处理',
            'run_id': request['run_id'],
            'checks': [{'check_id': 'order-created', 'status': 'passed' if 'order' in state else 'failed'}],
        }

    with harness(respond) as port:
        run_eval(tmp_path, eval_set, port, output_dir='run1')
        run_eval(tmp_path, eval_set, port, output_dir='run2')

    assert scores(tmp_path, 'run1')['task_pass'] == (1.0, 1)
    assert scores(tmp_path, 'run2')['task_pass'] == (0.0, 1)


def test_e2e_cache_is_reused_only_while_the_task_definition_is_unchanged(tmp_path: Path) -> None:
    eval_set = tmp_path / 'eval_set.v1.jsonl'
    eval_set.write_text(json.dumps(e2e_task('t1')), encoding='utf-8')
    calls: list[str] = []

    def respond(request: dict[str, Any]) -> dict[str, Any]:
        calls.append(request['run_id'])
        return {
            'reply': '已处理',
            'run_id': request['run_id'],
            'checks': [{'check_id': 'order-created', 'status': 'passed'}],
        }

    with harness(respond) as port:
        run_eval(tmp_path, eval_set, port)
        assert len(calls) == 1

        # Same definition: the saved review is reused, so the Agent is not called again.
        run_eval(tmp_path, eval_set, port, use_cache=str(tmp_path / 'outputs'))
        assert len(calls) == 1
        assert scores(tmp_path)['task_pass'] == (1.0, 1)

        # Changed expectation: a changed snapshot must collect fresh evidence.
        eval_set.write_text(json.dumps(e2e_task('t1', expect=5)), encoding='utf-8')
        run_eval(tmp_path, eval_set, port, use_cache=str(tmp_path / 'outputs'))
        assert len(calls) == 2


def test_e2e_cache_row_does_not_follow_its_index_after_a_reorder(tmp_path: Path) -> None:
    """Rows are keyed by position, so a reordered eval set must not reuse the wrong answer."""
    eval_set = tmp_path / 'eval_set.v1.jsonl'
    eval_set.write_text('\n'.join(json.dumps(e2e_task(name)) for name in ['changed', 'nochange']), encoding='utf-8')
    sessions: list[str] = []

    def respond(request: dict[str, Any]) -> dict[str, Any]:
        sessions.append(request['session_id'])
        return {
            'reply': 'done',
            'run_id': request['run_id'],
            'checks': [{'check_id': 'order-created', 'status': 'passed' if request['session_id'] == 'changed' else 'failed'}],
        }

    with harness(respond) as port:
        run_eval(tmp_path, eval_set, port)
        assert sessions == ['changed', 'nochange']

        sessions.clear()
        # `new` is inserted at slot 0; `changed` moves to slot 1.
        eval_set.write_text('\n'.join(json.dumps(e2e_task(name)) for name in ['new', 'changed']), encoding='utf-8')
        run_eval(tmp_path, eval_set, port, use_cache=str(tmp_path / 'outputs'))

    assert sorted(sessions) == ['changed', 'new'], 'the new task was never executed'
    assert scores(tmp_path)['task_pass'] == (0.5, 2)


def test_e2e_a_silent_harness_leaves_the_sample_out_of_the_pass_rate(tmp_path: Path) -> None:
    eval_set = tmp_path / 'eval_set.v1.jsonl'
    eval_set.write_text(json.dumps(e2e_task('t1')), encoding='utf-8')
    with harness(lambda request: {'reply': '已处理', 'run_id': request['run_id']}) as port:
        run_eval(tmp_path, eval_set, port)

    assert scores(tmp_path).get('task_pass', (None, 0))[1] == 0
    reviews = (tmp_path / 'outputs' / 'reviews').rglob('*.jsonl')
    assert '"unavailable"' in '\n'.join(path.read_text(encoding='utf-8') for path in reviews)


def test_e2e_a_reply_that_fails_the_contract_errors_the_sample(tmp_path: Path) -> None:
    """A malformed payload is a transport failure, never a silent zero or full credit."""
    eval_set = tmp_path / 'eval_set.v1.jsonl'
    eval_set.write_text(json.dumps(e2e_task('t1')), encoding='utf-8')
    with harness(lambda request: {'steps': []}) as port:
        run_eval(tmp_path, eval_set, port, ignore_errors=True)

    reports = list((tmp_path / 'outputs' / 'reports').glob('*/*.json'))
    report = json.loads(reports[0].read_text(encoding='utf-8'))
    assert report['execution_summary']['errored'] == 1


def test_e2e_detail_view_shows_only_the_active_revision_after_resume(tmp_path: Path) -> None:
    eval_set = tmp_path / 'eval_set.v1.jsonl'
    eval_set.write_text(json.dumps(e2e_task('t1', expect=1)), encoding='utf-8')
    calls: list[int] = []
    run_ids: list[str] = []

    def respond(request: dict[str, Any]) -> dict[str, Any]:
        expect = request['checks'][0]['expect']
        calls.append(expect)
        run_ids.append(request['run_id'])
        return {
            'reply': f'已处理-{len(calls)}',
            'run_id': request['run_id'],
            'checks': [{'check_id': 'order-created', 'status': 'passed' if expect == 1 else 'failed'}],
        }

    with harness(respond) as port:
        run_eval(tmp_path, eval_set, port)
        assert scores(tmp_path)['task_pass'] == (1.0, 1)

        eval_set.write_text(json.dumps(e2e_task('t1', expect=2)), encoding='utf-8')
        run_eval(tmp_path, eval_set, port, use_cache=str(tmp_path / 'outputs'))
        assert scores(tmp_path)['task_pass'] == (0.0, 1)

        # Another resume reuses the active revision and must not re-add or revert it.
        run_eval(tmp_path, eval_set, port, use_cache=str(tmp_path / 'outputs'))
        assert calls == [1, 2]

        # Reverting the definition validates the latest prediction instead of an older matching row.
        eval_set.write_text(json.dumps(e2e_task('t1', expect=1)), encoding='utf-8')
        run_eval(tmp_path, eval_set, port, use_cache=str(tmp_path / 'outputs'))
        assert calls == [1, 2, 1]
        assert scores(tmp_path)['task_pass'] == (1.0, 1)

    model_name = next((tmp_path / 'outputs' / 'reviews').iterdir()).name
    frame = get_model_prediction(str(tmp_path / 'outputs'), model_name, 'project_eval', 'default')
    assert frame['Index'].tolist() == ['0']
    assert frame['NScore'].tolist() == [1.0]
    assert frame.iloc[0]['Metadata']['run_id'] == run_ids[-1]
    assert frame['Messages'].tolist()[0][-1]['content'] == f'已处理-{len(run_ids)}'


def test_e2e_detail_view_drops_samples_removed_from_the_eval_set(tmp_path: Path) -> None:
    eval_set = tmp_path / 'eval_set.v1.jsonl'
    eval_set.write_text('\n'.join(json.dumps(e2e_task(name)) for name in ['A', 'B']), encoding='utf-8')

    def respond(request: dict[str, Any]) -> dict[str, Any]:
        passed = request['session_id'] == 'B' or request['checks'][0]['expect'] == 1
        return {
            'reply': '已处理',
            'run_id': request['run_id'],
            'checks': [{'check_id': 'order-created', 'status': 'passed' if passed else 'failed'}],
        }

    with harness(respond) as port:
        run_eval(tmp_path, eval_set, port)
        assert scores(tmp_path)['task_pass'] == (1.0, 2)

        # Drop B and change A's expectation so A is re-reviewed as a failure.
        eval_set.write_text(json.dumps(e2e_task('A', expect=2)), encoding='utf-8')
        run_eval(tmp_path, eval_set, port, use_cache=str(tmp_path / 'outputs'))
        assert scores(tmp_path)['task_pass'] == (0.0, 1)

    model_name = next((tmp_path / 'outputs' / 'reviews').iterdir()).name
    frame = get_model_prediction(str(tmp_path / 'outputs'), model_name, 'project_eval', 'default')
    assert frame['Index'].tolist() == ['0']
    assert frame['NScore'].tolist() == [0.0]

    # Reports written before completeness metadata existed keep showing their cached rows.
    report_file = next((tmp_path / 'outputs' / 'reports').glob('*/*.json'))
    report = json.loads(report_file.read_text(encoding='utf-8'))
    report.pop('execution_summary', None)
    report_file.write_text(json.dumps(report), encoding='utf-8')
    legacy = get_model_prediction(str(tmp_path / 'outputs'), model_name, 'project_eval', 'default')
    assert legacy['Index'].tolist() == ['0', '1']


def test_e2e_detail_view_drops_failed_replacement_before_review(tmp_path: Path) -> None:
    eval_set = tmp_path / 'eval_set.v1.jsonl'
    eval_set.write_text('\n'.join(json.dumps(e2e_task(name)) for name in ['A', 'B']), encoding='utf-8')

    def respond(request: dict[str, Any]) -> dict[str, Any]:
        session_id = request['session_id']
        if session_id == 'C':
            return {'steps': []}
        return {
            'reply': f'reply-{session_id}',
            'run_id': request['run_id'],
            'checks': [{
                'check_id': 'order-created',
                'status': 'passed' if session_id == 'A' else 'failed',
            }],
        }

    with harness(respond) as port:
        run_eval(tmp_path, eval_set, port)
        assert scores(tmp_path)['task_pass'] == (0.5, 2)

        # Replace the passing A with C; C fails before it writes a prediction or review row.
        eval_set.write_text(
            '\n'.join(json.dumps(e2e_task(name)) for name in ['C', 'B']), encoding='utf-8'
        )
        run_eval(tmp_path, eval_set, port, use_cache=str(tmp_path / 'outputs'), ignore_errors=True)
        assert scores(tmp_path)['task_pass'] == (0.0, 1)

    report_file = next((tmp_path / 'outputs' / 'reports').glob('*/*.json'))
    report = json.loads(report_file.read_text(encoding='utf-8'))
    assert report['execution_summary']['subsets']['default']['active_sample_ids'] == [1]

    model_name = next((tmp_path / 'outputs' / 'reviews').iterdir()).name
    frame = get_model_prediction(str(tmp_path / 'outputs'), model_name, 'project_eval', 'default')
    assert frame['Index'].tolist() == ['1']
    assert frame['NScore'].tolist() == [0.0]
    assert frame['Generated'].tolist() == ['reply-B']


def test_e2e_saved_transcript_keeps_system_and_turn_order(tmp_path: Path) -> None:
    eval_set = tmp_path / 'eval_set.v1.jsonl'
    task = {
        **e2e_task('t1'),
        'system': '只处理退款',
        'messages': [{'role': 'user', 'content': '第一轮'}, {'role': 'user', 'content': '确认'}],
    }
    eval_set.write_text(json.dumps(task), encoding='utf-8')
    with harness(lambda request: {
        'reply': f'回复{request["message"]}',
        'run_id': request['run_id'],
        'checks': [{'check_id': 'order-created', 'status': 'passed'}],
    }) as port:
        run_eval(tmp_path, eval_set, port)

    review_file = next((tmp_path / 'outputs' / 'reviews').rglob('*.jsonl'))
    review = json.loads(review_file.read_text(encoding='utf-8').splitlines()[-1])
    assert [(message['role'], message['content']) for message in review['messages']] == [
        ('system', '只处理退款'),
        ('user', '第一轮'),
        ('assistant', '回复第一轮'),
        ('user', '确认'),
        ('assistant', '回复确认'),
    ]

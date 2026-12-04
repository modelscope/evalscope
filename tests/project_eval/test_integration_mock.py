import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from evalscope import TaskConfig, run_task
from evalscope.benchmarks.project_eval.agent_clients import AgentProtocolError


def _handler(
    chat_calls: list[int],
    judge_calls: list[int] | None = None,
    state_root: Path | None = None,
    sessions: list[str] | None = None,
) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get('content-length', '0'))
            request = json.loads(self.rfile.read(length) or b'{}')
            if self.path.endswith('/v1/eval/chat'):
                chat_calls[0] += 1
                if sessions is not None:
                    sessions.append(str(request.get('session_id')))
                # The harness verifies the run's own end state and echoes the run id, so
                # EvalScope never has to read live state that a later run could pollute.
                payload = {
                    'reply': '余额 2000 元',
                    'trace_id': 'tr-1',
                    'steps': [{'type': 'tool', 'name': 'get_balance', 'arguments': {},
                               'result': {'balance_cent': 200000}}],
                    'state': {'balance_cent': 200000},
                    'usage': {'total_tokens': 10},
                    'run_id': request.get('run_id'),
                    'checks': _harness_checks(request, state_root),
                }
            else:
                if judge_calls is not None:
                    judge_calls[0] += 1
                payload = {
                    'id': 'stub', 'model': 'stub-judge',
                    'choices': [{'message': {'content': json.dumps({'explanation': 'ok', 'criteria_met': True})}}],
                }
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header('content-type', 'application/json')
            self.send_header('content-length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return Handler


def _harness_checks(request: dict[str, Any], state_root: Path | None) -> list[dict[str, Any]]:
    """Evaluate the declared checks against the current on-disk state file."""
    results = []
    for check in request.get('checks') or []:
        if state_root is None:
            results.append({'check_id': check['id'], 'status': 'unavailable', 'error': 'no state root'})
            continue
        try:
            document = json.loads((state_root / check['path']).read_text(encoding='utf-8'))
            value = document[check['json_path']]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            results.append({'check_id': check['id'], 'status': 'unavailable', 'error': str(exc)})
            continue
        results.append({
            'check_id': check['id'],
            'status': 'passed' if value == check['expect'] else 'failed',
            'evidence': {'value': value, 'expect': check['expect']},
        })
    return results


def _task(
    task_id: str,
    balance_expect: int,
    must_pass: bool = True,
    rubric: list[dict[str, Any]] | None = None,
    trace_mode: str = 'auto',
) -> dict[str, Any]:
    return {
        'id': task_id,
        'version': 1,
        'question': '查余额',
        'system': '客服',
        'messages': [],
        'rubric': rubric or [{
            'id': 'c1',
            'criterion': '余额正确',
            'must_pass': must_pass,
            'evidence_requirement': 'outcome',
        }],
        'checks': [{
            'id': 'j-1',
            'type': 'json_path',
            'path': 'state.json',
            'json_path': 'balance_cent',
            'expect': balance_expect,
        }],
        'exec': {
            'type': 'agent_api',
            'protocol': 'rest_steps',
            'agent_url_env': 'EVAL_AGENT_URL',
            'trace': {'mode': trace_mode},
            'session': {'id_from': 'sample_id'},
        },
        'source_refs': [],
        'origin': 'fact',
        'materials': [],
        'metadata': {},
    }


def _config(
    tmp_path: Path,
    eval_set: Path,
    port: int,
    *,
    rerun_review: bool = False,
    use_cache: bool = False,
) -> TaskConfig:
    return TaskConfig(
        model='agent',
        eval_type='mock_llm',
        datasets=['project_eval'],
        dataset_args={'project_eval': {
            'local_path': str(eval_set),
            'agent_url': f'http://127.0.0.1:{port}',
        }},
        eval_batch_size=1,
        work_dir=str(tmp_path / 'outputs'),
        use_cache=str(tmp_path / 'outputs') if use_cache else None,
        no_timestamp=True,
        rerun_review=rerun_review,
        judge={
            'strategy': 'llm',
            'models': {
                'model_id': 'stub-judge',
                'api_url': f'http://127.0.0.1:{port}/v1',
                'api_key': 'EMPTY',
                'eval_type': 'openai_api',
            },
        },
    )


def _start_server(
    chat_calls: list[int],
    judge_calls: list[int] | None = None,
    state_root: Path | None = None,
    sessions: list[str] | None = None,
) -> tuple[ThreadingHTTPServer, threading.Thread, int]:
    server = ThreadingHTTPServer(('127.0.0.1', 0), _handler(chat_calls, judge_calls, state_root, sessions))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, server.server_address[1]


def test_project_eval_mock_run_writes_report(tmp_path: Path) -> None:
    (tmp_path / 'state.json').write_text(json.dumps({'balance_cent': 200000}))
    eval_set = tmp_path / 'eval_set.v1.jsonl'
    eval_set.write_text(
        '\n'.join(json.dumps(task) for task in [
            _task('ok', 200000),
            _task('bad', 1),
        ]),
        encoding='utf-8',
    )

    chat_calls = [0]
    server, _, port = _start_server(chat_calls, state_root=tmp_path)
    try:
        run_task(_config(tmp_path, eval_set, port))
    finally:
        server.shutdown()

    assert chat_calls[0] == 2
    reports = list((tmp_path / 'outputs' / 'reports').glob('*/*.json'))
    assert reports, 'report was not written'
    text = reports[0].read_text(encoding='utf-8')
    assert 'task_pass' in text

    reviews = list((tmp_path / 'outputs' / 'reviews').rglob('*.jsonl'))
    assert reviews, 'review file was not written'
    review_text = '\n'.join(path.read_text(encoding='utf-8') for path in reviews)
    assert 'rubric_verdicts' in review_text
    assert 'runtime_checks' in review_text


def test_project_eval_rerun_review_reuses_saved_checks(tmp_path: Path) -> None:
    (tmp_path / 'state.json').write_text(json.dumps({'balance_cent': 200000}))
    eval_set = tmp_path / 'eval_set.v1.jsonl'
    eval_set.write_text(json.dumps(_task('ok', 200000)), encoding='utf-8')

    chat_calls = [0]
    server, _, port = _start_server(chat_calls, state_root=tmp_path)
    try:
        run_task(_config(tmp_path, eval_set, port))
        assert chat_calls[0] == 1

        (tmp_path / 'state.json').write_text(json.dumps({'balance_cent': 1}))
        run_task(_config(tmp_path, eval_set, port, rerun_review=True, use_cache=True))
    finally:
        server.shutdown()

    assert chat_calls[0] == 1, 'rerun_review regenerated the Agent answer'
    reviews = list((tmp_path / 'outputs' / 'reviews').rglob('*.jsonl'))
    review_text = '\n'.join(path.read_text(encoding='utf-8') for path in reviews)
    assert 'runtime_checks' in review_text
    assert '"status": "passed"' in review_text
    assert '"task_pass": 1.0' in review_text


def test_rerun_review_rejects_changed_check_definition(tmp_path: Path) -> None:
    (tmp_path / 'state.json').write_text(json.dumps({'balance_cent': 200000}))
    eval_set = tmp_path / 'eval_set.v1.jsonl'
    eval_set.write_text(json.dumps(_task('ok', 200000)), encoding='utf-8')

    chat_calls = [0]
    server, _, port = _start_server(chat_calls, state_root=tmp_path)
    try:
        run_task(_config(tmp_path, eval_set, port))
        assert chat_calls[0] == 1

        # Same task id and same saved answer, but the required end state changed. The
        # snapshot no longer matches, so the cached prediction is dropped and re-run.
        eval_set.write_text(json.dumps(_task('ok', 300000)), encoding='utf-8')
        run_task(_config(tmp_path, eval_set, port, rerun_review=True, use_cache=True))
        assert chat_calls[0] == 2, 'a changed snapshot must collect fresh evidence'
    finally:
        server.shutdown()

    assert _metric_scores(tmp_path)['task_pass'] == (0.0, 1)


def test_use_cache_rejects_changed_check_definition(tmp_path: Path) -> None:
    (tmp_path / 'state.json').write_text(json.dumps({'balance_cent': 200000}))
    eval_set = tmp_path / 'eval_set.v1.jsonl'
    eval_set.write_text(json.dumps(_task('ok', 200000)), encoding='utf-8')

    chat_calls = [0]
    server, _, port = _start_server(chat_calls, state_root=tmp_path)
    try:
        run_task(_config(tmp_path, eval_set, port))
        assert chat_calls[0] == 1

        # A changed check definition is a changed snapshot, so the cached prediction is dropped.
        eval_set.write_text(json.dumps(_task('ok', 300000)), encoding='utf-8')
        run_task(_config(tmp_path, eval_set, port, use_cache=True))
        assert chat_calls[0] == 2, 'a changed snapshot must not reuse the cached answer'
    finally:
        server.shutdown()


def test_use_cache_drops_prediction_when_task_id_changes(tmp_path: Path) -> None:
    (tmp_path / 'state.json').write_text(json.dumps({'balance_cent': 200000}))
    eval_set = tmp_path / 'eval_set.v1.jsonl'
    eval_set.write_text(json.dumps(_task('old', 200000)), encoding='utf-8')

    chat_calls = [0]
    server, _, port = _start_server(chat_calls, state_root=tmp_path)
    try:
        run_task(_config(tmp_path, eval_set, port))
        assert chat_calls[0] == 1

        eval_set.write_text(json.dumps(_task('new', 200000)), encoding='utf-8')
        run_task(_config(tmp_path, eval_set, port, use_cache=True))
        assert chat_calls[0] == 2, 'the prediction for the removed task id was reused'
    finally:
        server.shutdown()

    assert _metric_scores(tmp_path)['task_pass'] == (1.0, 1)
    predictions = list((tmp_path / 'outputs' / 'predictions').rglob('*.jsonl'))
    prediction_text = '\n'.join(path.read_text(encoding='utf-8') for path in predictions)
    assert '"new"' in prediction_text


def test_use_cache_drops_prediction_when_question_changes(tmp_path: Path) -> None:
    """Editing the question under the same task id and checks must not reuse the old answer."""
    (tmp_path / 'state.json').write_text(json.dumps({'balance_cent': 200000}))
    eval_set = tmp_path / 'eval_set.v1.jsonl'
    eval_set.write_text(json.dumps(_task('ok', 200000)), encoding='utf-8')

    chat_calls = [0]
    server, _, port = _start_server(chat_calls, state_root=tmp_path)
    try:
        run_task(_config(tmp_path, eval_set, port))
        assert chat_calls[0] == 1

        edited = {**_task('ok', 200000), 'question': '查一下账户余额并说明', 'version': 2}
        eval_set.write_text(json.dumps(edited), encoding='utf-8')
        run_task(_config(tmp_path, eval_set, port, use_cache=True))
        assert chat_calls[0] == 2, 'an edited question reused the cached answer'
    finally:
        server.shutdown()


def test_plain_use_cache_reuses_unchanged_review(tmp_path: Path) -> None:
    (tmp_path / 'state.json').write_text(json.dumps({'balance_cent': 200000}))
    eval_set = tmp_path / 'eval_set.v1.jsonl'
    eval_set.write_text(json.dumps(_task('ok', 200000)), encoding='utf-8')

    chat_calls = [0]
    judge_calls = [0]
    server, _, port = _start_server(chat_calls, judge_calls, state_root=tmp_path)
    try:
        run_task(_config(tmp_path, eval_set, port))
        assert chat_calls[0] == 1 and judge_calls[0] == 1

        # Live state no longer matters when the unchanged review cache is reused.
        (tmp_path / 'state.json').write_text(json.dumps({'balance_cent': 1}))
        run_task(_config(tmp_path, eval_set, port, use_cache=True))
        assert chat_calls[0] == 1
        assert judge_calls[0] == 1
    finally:
        server.shutdown()

    assert _metric_scores(tmp_path)['task_pass'] == (1.0, 1)


def _metric_scores(tmp_path: Path) -> dict[str, tuple[float, int]]:
    """Return {metric: (aggregated score, sample count)} from the written report."""
    reports = list((tmp_path / 'outputs' / 'reports').glob('*/*.json'))
    assert reports, 'report was not written'
    report = json.loads(reports[0].read_text(encoding='utf-8'))
    return {metric['identity']['name']: (metric['score'], metric['num']) for metric in report['metrics']}


def _prediction_rows(tmp_path: Path) -> list[dict[str, Any]]:
    """Return the per-sample rows the dashboard renders for this run."""
    from evalscope.report.data_frames import get_model_prediction

    frame = get_model_prediction(str(tmp_path / 'outputs'), 'agent', 'project_eval', 'default')
    return frame.to_dict('records')


def test_missing_required_process_evidence_leaves_sample_out_of_pass_rate(tmp_path: Path) -> None:
    """A required criterion without evidence must not count as a pass or a score."""
    (tmp_path / 'state.json').write_text(json.dumps({'balance_cent': 200000}))
    eval_set = tmp_path / 'eval_set.v1.jsonl'
    eval_set.write_text(
        '\n'.join(json.dumps(task) for task in [
            _task('ok', 200000),
            _task('unresolved', 200000, rubric=[
                {'id': 'c1', 'criterion': '余额正确', 'must_pass': True, 'evidence_requirement': 'outcome'},
                {
                    'id': 'c2',
                    'criterion': '调用了查询工具',
                    'must_pass': True,
                    'evidence_requirement': 'process',
                },
            ], trace_mode='none'),
        ]),
        encoding='utf-8',
    )

    chat_calls = [0]
    server, _, port = _start_server(chat_calls, state_root=tmp_path)
    try:
        run_config = _config(tmp_path, eval_set, port)
        run_task(run_config)
    finally:
        server.shutdown()

    assert chat_calls[0] == 2
    scores = _metric_scores(tmp_path)
    # Only the fully evidenced sample may enter the pass rate, and it passed.
    assert scores['task_pass'] == (1.0, 1)
    assert scores['rubric_score'] == (1.0, 1)
    # Coverage still reports the unresolved sample: (1.0 + 0.5) / 2.
    assert scores['evidence_coverage'] == (0.75, 2)

    reviews = list((tmp_path / 'outputs' / 'reviews').rglob('*.jsonl'))
    review_text = '\n'.join(path.read_text(encoding='utf-8') for path in reviews)
    assert '"status": "excluded"' in review_text
    assert '"needs_review": true' in review_text

    # The unresolved sample is not an execution error and exposes no per-sample score, so the
    # dashboard cannot render it as a 0.5 result.
    reports = list((tmp_path / 'outputs' / 'reports').glob('*/*.json'))
    execution = json.loads(reports[0].read_text(encoding='utf-8'))['execution_summary']
    assert execution['errored'] == 0, execution
    assert execution['requested'] == 2 and execution['succeeded'] == 1, execution
    rows = _prediction_rows(tmp_path)
    unresolved = next(row for row in rows if row['Status'] == 'excluded')
    # pandas widens a mixed column to float, so a missing score arrives as NaN, not None.
    assert pd.isna(unresolved['NScore'])


def _unavailable_task(task_id: str) -> dict[str, Any]:
    task = _task(task_id, 200000)
    task['checks'] = [{
        'id': 'j-1',
        'type': 'sqlite',
        'dsn': 'missing.db',
        'query': 'select count(*) from agent_audit_log',
        'expect': 1,
    }]
    return task


def test_unavailable_required_outcome_is_excluded_from_pass_rate(tmp_path: Path) -> None:
    (tmp_path / 'state.json').write_text(json.dumps({'balance_cent': 200000}))
    eval_set = tmp_path / 'eval_set.v1.jsonl'
    eval_set.write_text(
        '\n'.join(json.dumps(task) for task in [_task('ok', 200000), _unavailable_task('unavailable')]),
        encoding='utf-8',
    )

    chat_calls = [0]
    server, _, port = _start_server(chat_calls, state_root=tmp_path)
    try:
        run_task(_config(tmp_path, eval_set, port))
    finally:
        server.shutdown()

    assert chat_calls[0] == 2
    scores = _metric_scores(tmp_path)
    assert scores['task_pass'] == (1.0, 1)
    assert scores['rubric_score'] == (1.0, 1)
    assert scores['evidence_coverage'] == (0.5, 2)

    reviews = list((tmp_path / 'outputs' / 'reviews').rglob('*.jsonl'))
    review_text = '\n'.join(path.read_text(encoding='utf-8') for path in reviews)
    assert '"status": "unavailable"' in review_text
    assert '"needs_review": true' in review_text

    reports = list((tmp_path / 'outputs' / 'reports').glob('*/*.json'))
    execution = json.loads(reports[0].read_text(encoding='utf-8'))['execution_summary']
    assert execution['errored'] == 0, execution
    rows = _prediction_rows(tmp_path)
    unresolved = next(row for row in rows if row['Status'] == 'excluded')
    assert pd.isna(unresolved['NScore'])


def test_use_cache_rejects_row_restored_onto_a_different_task(tmp_path: Path) -> None:
    """A cache row is stored by index; after reordering it must not follow the slot.

    Reviewer's case: run `[changed, nochange]`, then replace the eval set with
    `[new, changed]` and resume with `use_cache`. The old slot 0 belongs to
    `changed`, which still exists at slot 1, so validating the row's own metadata
    would accept it for `new` and never execute that task.
    """
    passing = {'changed'}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get('content-length', '0'))
            request = json.loads(self.rfile.read(length) or b'{}')
            if self.path.endswith('/v1/eval/chat'):
                session = str(request.get('session_id'))
                sessions.append(session)
                status = 'passed' if session in passing else 'failed'
                payload = {
                    'reply': 'done',
                    'run_id': request.get('run_id'),
                    'checks': [{'check_id': check['id'], 'status': status} for check in request.get('checks', [])],
                }
            else:
                payload = {
                    'id': 'stub', 'model': 'stub-judge',
                    'choices': [{'message': {'content': json.dumps({'explanation': 'ok', 'criteria_met': True})}}],
                }
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header('content-type', 'application/json')
            self.send_header('content-length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    sessions: list[str] = []
    eval_set = tmp_path / 'eval_set.v1.jsonl'
    eval_set.write_text(
        '\n'.join(json.dumps(_task(name, 200000)) for name in ['changed', 'nochange']),
        encoding='utf-8',
    )

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        run_task(_config(tmp_path, eval_set, port))
        assert sessions == ['changed', 'nochange']

        sessions.clear()
        # `new` is inserted at slot 0; `changed` moves to slot 1.
        eval_set.write_text(
            '\n'.join(json.dumps(_task(name, 200000)) for name in ['new', 'changed']),
            encoding='utf-8',
        )
        run_task(_config(tmp_path, eval_set, port, use_cache=True))
    finally:
        server.shutdown()

    assert sorted(sessions) == ['changed', 'new'], 'the new task was never executed'
    assert _metric_scores(tmp_path)['task_pass'] == (0.5, 2)

    reviews = list((tmp_path / 'outputs' / 'reviews').rglob('*.jsonl'))
    review_text = '\n'.join(path.read_text(encoding='utf-8') for path in reviews)
    assert '"id": "new"' in review_text
    assert '"id": "changed"' in review_text

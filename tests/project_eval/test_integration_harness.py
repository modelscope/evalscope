import json
import sqlite3
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from evalscope import TaskConfig, run_task


def _serve(
    chat_requests: list[dict[str, Any]],
    respond: Callable[[dict[str, Any]], dict[str, Any]],
) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get('content-length', '0'))
            payload = json.loads(self.rfile.read(length) or b'{}')
            if self.path.endswith('/v1/eval/chat'):
                chat_requests.append(payload)
                response = respond(payload)
            else:
                response = {
                    'id': 'stub',
                    'model': 'stub-judge',
                    'choices': [{
                        'message': {'content': json.dumps({'explanation': 'ok', 'criteria_met': True})}
                    }],
                }
            body = json.dumps(response).encode()
            self.send_response(200)
            self.send_header('content-type', 'application/json')
            self.send_header('content-length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format: str, *args: Any) -> None:
            pass

    return Handler


def _handler(chat_requests: list[dict[str, Any]], db_path: Path) -> type[BaseHTTPRequestHandler]:
    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        session_id = payload['session_id']
        with sqlite3.connect(db_path) as connection:
            if session_id == 'changed':
                connection.execute(
                    'insert into orders(session_id) values (?)',
                    (session_id,),
                )
            results = []
            for check in payload.get('checks', []):
                value = connection.execute(check['query']).fetchone()[0]
                results.append({
                    'check_id': check['id'],
                    'status': 'passed' if str(value) == str(check['expect']) else 'failed',
                    'evidence': {'rows': [[value]], 'session_id': session_id},
                })
        # Both tasks return the same reply; only the task whose action changed the
        # verified state reports a pass.
        return {
            'reply': '已处理',
            'steps': [],
            'checks': results,
            'run_id': payload['run_id'],
        }

    return _serve(chat_requests, respond)


def _run_scoped_handler(chat_requests: list[dict[str, Any]]) -> type[BaseHTTPRequestHandler]:
    runs: dict[str, set[str]] = {}

    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        run_id = payload['run_id']
        state = runs.setdefault(run_id, set())
        if len(runs) == 1:
            state.add('order')
        status = 'passed' if 'order' in state else 'failed'
        return {
            'reply': '已处理',
            'steps': [],
            'checks': [
                {
                    'check_id': check['id'],
                    'status': status,
                    'evidence': {'run_id': run_id, 'rows': [[int('order' in state)]]},
                }
                for check in payload.get('checks', [])
            ],
            'run_id': run_id,
        }

    return _serve(chat_requests, respond)


def _task(task_id: str) -> dict[str, Any]:
    return {
        'id': task_id,
        'version': 1,
        'question': '创建一个订单',
        'rubric': [{
            'id': 'c1',
            'criterion': '订单创建成功',
            'must_pass': True,
            'evidence_requirement': 'outcome',
        }],
        'checks': [{
            'id': 'order-created',
            'type': 'sqlite',
            'dsn': 'state.db',
            'query': f"select count(*) from orders where session_id='{task_id}'",
            'expect': 1,
        }],
        'exec': {
            'type': 'agent_api',
            'protocol': 'rest_steps',
            'agent_url_env': 'EVAL_AGENT_URL',
            'trace': {'mode': 'none'},
            'session': {'id_from': 'sample_id'},
        },
        'metadata': {},
    }


def _config(tmp_path: Path, eval_set: Path, port: int, output_dir: str = 'outputs') -> TaskConfig:
    return TaskConfig(
        model='agent',
        eval_type='mock_llm',
        datasets=['project_eval'],
        dataset_args={'project_eval': {
            'local_path': str(eval_set),
            'agent_url': f'http://127.0.0.1:{port}',
        }},
        eval_batch_size=1,
        work_dir=str(tmp_path / output_dir),
        no_timestamp=True,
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


def test_harness_evidence_separates_state_change_from_same_reply(tmp_path: Path) -> None:
    eval_set = tmp_path / 'eval_set.v1.jsonl'
    eval_set.write_text(
        '\n'.join(json.dumps(task) for task in [_task('changed'), _task('nochange')]),
        encoding='utf-8',
    )

    db_path = tmp_path / 'state.db'
    with sqlite3.connect(db_path) as connection:
        connection.execute('create table orders(session_id text not null)')

    chat_requests: list[dict[str, Any]] = []
    server = ThreadingHTTPServer(('127.0.0.1', 0), _handler(chat_requests, db_path))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        run_task(_config(tmp_path, eval_set, server.server_address[1]))
    finally:
        server.shutdown()

    assert len(chat_requests) == 2
    assert {request['session_id'] for request in chat_requests} == {'changed', 'nochange'}
    assert all(request['run_id'] for request in chat_requests)
    assert len({request['run_id'] for request in chat_requests}) == 2
    assert all([check['id'] for check in request['checks']] == ['order-created'] for request in chat_requests)

    reports = list((tmp_path / 'outputs' / 'reports').glob('*/*.json'))
    assert reports, 'report was not written'
    report = json.loads(reports[0].read_text(encoding='utf-8'))
    scores = {metric['identity']['name']: (metric['score'], metric['num']) for metric in report['metrics']}
    assert scores['task_pass'] == (0.5, 2)
    assert report['execution_summary']['errored'] == 0

    reviews = list((tmp_path / 'outputs' / 'reviews').rglob('*.jsonl'))
    review_text = '\n'.join(path.read_text(encoding='utf-8') for path in reviews)
    assert '"status": "passed"' in review_text
    assert '"status": "failed"' in review_text
    assert 'run_id' in review_text
    with sqlite3.connect(db_path) as connection:
        rows = connection.execute('select session_id from orders').fetchall()
    assert rows == [('changed',)]


def test_harness_uses_run_id_to_isolate_repeated_runs(tmp_path: Path) -> None:
    eval_set = tmp_path / 'eval_set.v1.jsonl'
    eval_set.write_text(json.dumps(_task('changed')), encoding='utf-8')

    chat_requests: list[dict[str, Any]] = []
    server = ThreadingHTTPServer(('127.0.0.1', 0), _run_scoped_handler(chat_requests))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        run_task(_config(tmp_path, eval_set, server.server_address[1], output_dir='run1'))
        run_task(_config(tmp_path, eval_set, server.server_address[1], output_dir='run2'))
    finally:
        server.shutdown()

    assert len(chat_requests) == 2
    assert len({request['run_id'] for request in chat_requests}) == 2
    scores = []
    for output_dir in ('run1', 'run2'):
        reports = list((tmp_path / output_dir / 'reports').glob('*/*.json'))
        report = json.loads(reports[0].read_text(encoding='utf-8'))
        metrics = {metric['identity']['name']: (metric['score'], metric['num']) for metric in report['metrics']}
        scores.append(metrics['task_pass'])
    assert scores == [(1.0, 1), (0.0, 1)]

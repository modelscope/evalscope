"""Offline contract, process lifecycle, and benchmark integration tests."""

import argparse
import asyncio
import csv
import json
import multiprocessing
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Generator

import pytest

from evalscope.perf.arguments import Arguments, add_argument
from evalscope.perf.core import pipeline
from evalscope.perf.main import run_perf_benchmark
from evalscope.perf.monitoring.collector import parse_samples
from evalscope.perf.monitoring.config import MonitorConfig, MonitorSourceConfig, parse_monitor
from evalscope.perf.monitoring.manager import MonitorManager
from evalscope.perf.monitoring.storage import merge_database

METRICS = """# HELP load Current load.
# TYPE load gauge
load{gpu="0"} 0.4
load{gpu="1"} 0.8
# TYPE requests_total counter
requests_total 17
# TYPE latency_seconds histogram
latency_seconds_bucket{le="0.1"} 2
latency_seconds_bucket{le="+Inf"} 3
latency_seconds_sum 0.5
latency_seconds_count 3
# TYPE size summary
size{quantile="0.5"} 4
size_sum 20
size_count 3
unknown NaN
"""


@pytest.fixture
def endpoint() -> Generator[str, None, None]:
    class Handler(BaseHTTPRequestHandler):
        flaky_calls = 0

        def log_message(self, *_: object) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == '/flaky':
                type(self).flaky_calls += 1
                if type(self).flaky_calls > 1:
                    self.send_error(503)
                    return
            if self.path == '/error':
                self.send_error(503)
                return
            if self.path == '/slow':
                time.sleep(0.3)
            self.send_response(200)
            self.send_header('Content-Type', 'text/plain; version=0.0.4')
            self.end_headers()
            try:
                self.wfile.write(METRICS.encode())
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
            time.sleep(0.12)
            if request.get('stream'):
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                for content in ('hello', ' world'):
                    item = {'choices': [{'index': 0, 'delta': {'content': content}, 'finish_reason': None}]}
                    self.wfile.write(('data: ' + json.dumps(item) + '\n\n').encode())
                    self.wfile.flush()
                    time.sleep(0.02)
                usage = {'choices': [], 'usage': {'prompt_tokens': 2, 'completion_tokens': 2}}
                self.wfile.write(('data: ' + json.dumps(usage) + '\n\ndata: [DONE]\n\n').encode())
                return
            body = json.dumps(
                {
                    'id': 'mock',
                    'object': 'chat.completion',
                    'choices': [
                        {'index': 0, 'message': {'role': 'assistant', 'content': 'hello'}, 'finish_reason': 'stop'}
                    ],
                    'usage': {'prompt_tokens': 2, 'completion_tokens': 1, 'total_tokens': 3},
                }
            ).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f'http://127.0.0.1:{server.server_port}'
    server.shutdown()
    server.server_close()
    thread.join()


def configuration(endpoint: str, **kwargs: object) -> MonitorConfig:
    return MonitorConfig(interval_s=0.05, dcgm={'url': endpoint + '/metrics', 'metrics': ['load']}, **kwargs)


def test_cli_json_file_and_python(tmp_path: Path, endpoint: str) -> None:
    config = configuration(endpoint).model_dump(mode='json', exclude_none=True)
    filename = tmp_path / 'monitor.json'
    filename.write_text(json.dumps(config))
    parser = argparse.ArgumentParser()
    add_argument(parser)
    for value in (json.dumps(config), '@' + str(filename), str(filename)):
        assert parser.parse_args(['--monitor', value]).monitor == config
    assert Arguments(model='mock', number=1, monitor=config).monitor == configuration(endpoint)
    for invalid in ('{}', '{"interval_s":0}', '{"typo":true}', '[]'):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_monitor(invalid)


def test_scalar_family_summary_and_nonfinite() -> None:
    source = MonitorSourceConfig(url='http://localhost/metrics', metrics='*')
    rows, missing = parse_samples(METRICS, 'text/plain', source)
    assert not missing
    assert {'gauge', 'counter', 'histogram', 'summary', 'unknown'} <= {row['family_type'] for row in rows}
    assert next(row for row in rows if row['sample_name'] == 'unknown')['value'] is None
    source = MonitorSourceConfig(url='http://localhost/metrics', metrics={'families': ['latency_seconds']})
    rows, missing = parse_samples(METRICS, 'text/plain', source)
    assert len(rows) == 4 and not missing
    assert {json.loads(row['labels_json']).get('le') for row in rows} >= {'0.1', '+Inf'}
    source = MonitorSourceConfig(url='http://localhost', metrics=['load'], match_labels={'gpu': ['1']})
    rows, _ = parse_samples(METRICS, 'text/plain', source)
    assert len(rows) == 1 and rows[0]['value'] == 0.8


def test_openmetrics_and_unsupported_protocol() -> None:
    source = MonitorSourceConfig(url='http://localhost', metrics='*')
    rows, _ = parse_samples('# TYPE x gauge\nx 1\n# EOF\n', 'application/openmetrics-text', source)
    assert rows[0]['value'] == 1
    with pytest.raises(ValueError, match='Content-Type'):
        parse_samples('{}', 'application/json', source)


def test_process_storage_csv_and_idempotent_merge(tmp_path: Path, endpoint: str) -> None:
    async def exercise() -> None:
        manager = MonitorManager(configuration(endpoint), str(tmp_path))
        target = tmp_path / 'benchmark_data.db'
        with sqlite3.connect(target) as connection:
            connection.execute('CREATE TABLE result (request TEXT)')
            connection.execute("INSERT INTO result VALUES ('retained')")
        try:
            await manager.start()
            await asyncio.sleep(0.18)
        finally:
            await asyncio.to_thread(manager.finish, target, True)
        with sqlite3.connect(target) as connection:
            count = connection.execute('SELECT count(*) FROM monitor_data').fetchone()[0]
            assert count >= 4
            assert connection.execute('SELECT request FROM result').fetchone()[0] == 'retained'
            assert connection.execute('SELECT count(DISTINCT labels_json) FROM monitor_data').fetchone()[0] == 2
        merge_database(tmp_path / 'monitoring/monitoring.db', target)
        with sqlite3.connect(target) as connection:
            assert connection.execute('SELECT count(*) FROM monitor_data').fetchone()[0] == count
        with (tmp_path / 'monitoring/raw_samples.csv').open() as stream:
            assert len(list(csv.DictReader(stream))) == count
        assert not manager.process.is_alive()

    asyncio.run(exercise())


@pytest.mark.parametrize('path,policy', [('/error', 'on_error'), ('/metrics', 'missing_metric'), ('/slow', 'on_error')])
def test_failed_start_retains_evidence(tmp_path: Path, endpoint: str, path: str, policy: str) -> None:
    async def exercise() -> None:
        config = MonitorConfig(
            **{policy: 'fail'},
            dcgm={
                'url': endpoint + path,
                'metrics': ['absent'],
                'timeout_s': 0.05,
            },
        )
        manager = MonitorManager(config, str(tmp_path))
        try:
            with pytest.raises(RuntimeError):
                await manager.start()
        finally:
            await asyncio.to_thread(manager.finish, tmp_path / 'benchmark_data.db', False)
        assert (tmp_path / 'monitoring/events.csv').exists()
        assert json.loads((tmp_path / 'monitoring/manifest.json').read_text())['status'] == 'failed'
        assert not manager.process.is_alive()

    asyncio.run(exercise())


def test_pipeline_cancellation_retains_partial(tmp_path: Path, endpoint: str, monkeypatch: pytest.MonkeyPatch) -> None:
    async def consumer(*_: object) -> None:
        with sqlite3.connect(tmp_path / 'benchmark_data.db') as connection:
            connection.execute('CREATE TABLE result (id INTEGER)')
        await asyncio.sleep(20)

    monkeypatch.setattr(pipeline, 'statistic_benchmark_metric', consumer)

    async def exercise() -> None:
        args = Arguments(model='mock', number=1, monitor=configuration(endpoint), outputs_dir=str(tmp_path))
        task = asyncio.create_task(pipeline.run_benchmark_pipeline(asyncio.sleep(20), asyncio.Queue(), args, None))
        for _ in range(100):
            if (tmp_path / 'benchmark_data.db').exists():
                break
            await asyncio.sleep(0.05)
        assert (tmp_path / 'benchmark_data.db').exists()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        manifest = json.loads((tmp_path / 'monitoring/manifest.json').read_text())
        assert manifest['status'] == 'partial' and manifest['import_status'] == 'completed'
        assert not any(child.name == 'evalscope-monitor' for child in multiprocessing.active_children())

    asyncio.run(exercise())


def test_slow_endpoint_does_not_block_fast_source(tmp_path: Path, endpoint: str) -> None:
    async def exercise() -> None:
        config = MonitorConfig(
            interval_s=0.05,
            timeout_s=0.05,
            dcgm={
                'url': endpoint + '/metrics',
                'metrics': ['load'],
            },
            node={'url': endpoint + '/slow', 'metrics': ['requests_total']},
        )
        manager = MonitorManager(config, str(tmp_path))
        try:
            await manager.start()
            await asyncio.sleep(0.2)
        finally:
            await asyncio.to_thread(manager.finish, tmp_path / 'benchmark_data.db', True)
        with sqlite3.connect(tmp_path / 'monitoring/monitoring.db') as connection:
            assert connection.execute("SELECT count(*) FROM monitor_data WHERE source_id='dcgm'").fetchone()[0] >= 4
            assert (
                connection.execute("SELECT count(*) FROM monitor_events WHERE event_type='scrape_error'").fetchone()[0]
                > 0
            )

    asyncio.run(exercise())


def test_runtime_fatal_cleans_pipeline(tmp_path: Path, endpoint: str, monkeypatch: pytest.MonkeyPatch) -> None:
    async def consumer(*_: object) -> None:
        with sqlite3.connect(tmp_path / 'benchmark_data.db') as connection:
            connection.execute('CREATE TABLE result (id INTEGER)')
        await asyncio.sleep(20)

    monkeypatch.setattr(pipeline, 'statistic_benchmark_metric', consumer)

    async def exercise() -> None:
        config = MonitorConfig(
            interval_s=0.3,
            on_error='fail',
            dcgm={
                'url': endpoint + '/flaky',
                'metrics': ['load'],
            },
        )
        args = Arguments(model='mock', number=1, outputs_dir=str(tmp_path), monitor=config)
        with pytest.raises(RuntimeError):
            await asyncio.wait_for(
                pipeline.run_benchmark_pipeline(asyncio.sleep(20), asyncio.Queue(), args, None),
                timeout=15,
            )
        assert not any(child.name == 'evalscope-monitor' for child in multiprocessing.active_children())
        manifest = json.loads((tmp_path / 'monitoring/manifest.json').read_text())
        assert manifest['status'] == 'failed'

    asyncio.run(exercise())


@pytest.mark.skipif(sys.platform == 'win32', reason='POSIX signal integration')
def test_cli_sigint_exports_partial(tmp_path: Path, endpoint: str) -> None:
    command = [
        str(Path(sys.executable).parent / 'evalscope'),
        'perf',
        '--model',
        'mock',
        '--url',
        endpoint + '/v1/chat/completions',
        '--prompt',
        'hello',
        '--no-stream',
        '--number',
        '1000',
        '--parallel',
        '1',
        '--no-test-connection',
        '--no-timestamp',
        '--outputs-dir',
        str(tmp_path),
        '--name',
        'interrupt',
        '--monitor',
        configuration(endpoint).model_dump_json(exclude_none=True),
    ]
    with (tmp_path / 'cli.log').open('w') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.perf_counter() + 30
            while not list(tmp_path.glob('interrupt/parallel_*/benchmark_data.db')):
                assert process.poll() is None, (tmp_path / 'cli.log').read_text()
                assert time.perf_counter() < deadline
                time.sleep(0.1)
            os.kill(process.pid, signal.SIGINT)
            assert process.wait(timeout=15) == 130
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    manifest = next(tmp_path.glob('interrupt/parallel_*/monitoring/manifest.json'))
    assert json.loads(manifest.read_text())['status'] == 'partial'
    assert (manifest.parent / 'raw_samples.csv').exists()


@pytest.mark.parametrize('enabled', [True, False])
@pytest.mark.parametrize('stream', [True, False])
def test_real_evalscope_mock_inference_sweep(tmp_path: Path, endpoint: str, enabled: bool, stream: bool) -> None:
    results = run_perf_benchmark(
        Arguments(
            model='mock',
            url=endpoint + '/v1/chat/completions',
            prompt='hello',
            stream=stream,
            number=[4, 4],
            parallel=[1, 2],
            warmup_num=0,
            no_test_connection=True,
            sleep_interval=0,
            outputs_dir=str(tmp_path),
            name='smoke',
            no_timestamp=True,
            monitor=configuration(endpoint) if enabled else None,
        )
    )
    assert len(results) == 2
    for directory in (tmp_path / 'smoke').glob('parallel_*'):
        with sqlite3.connect(directory / 'benchmark_data.db') as connection:
            assert connection.execute('SELECT count(*) FROM result WHERE success=1').fetchone()[0] == 4
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            assert ('monitor_data' in tables) == enabled
            if enabled:
                assert connection.execute('SELECT count(*) FROM monitor_data').fetchone()[0] >= 2
                assert (directory / 'monitoring/raw_samples.csv').exists()


@pytest.mark.parametrize('policy,completed', [('warn', True), ('fail', True), ('fail', False)])
def test_finalization_failure_status_and_policy(
    tmp_path: Path,
    endpoint: str,
    monkeypatch: pytest.MonkeyPatch,
    policy: str,
    completed: bool,
) -> None:
    from evalscope.perf.monitoring import manager as manager_module
    from evalscope.perf.monitoring.storage import ensure_schema

    manager = MonitorManager(configuration(endpoint, on_error=policy), str(tmp_path))
    target = tmp_path / 'benchmark_data.db'
    sqlite3.connect(target).close()
    with sqlite3.connect(manager.directory / 'monitoring.db') as db:
        ensure_schema(db)
        db.execute(
            'INSERT INTO monitor_config(run_id,config_json,clock_json,status) VALUES (?,?,?,?)',
            (manager.run_id, '{}', '{}', 'completed'),
        )

    def fail_merge(*_: object) -> None:
        raise sqlite3.OperationalError('simulated target lock')

    monkeypatch.setattr(manager_module, 'merge_database', fail_merge)
    if completed and policy == 'fail':
        with pytest.raises(RuntimeError, match='finalization failed'):
            manager.finish(target, completed)
    else:
        manager.finish(target, completed)
    manifest = json.loads((manager.directory / 'manifest.json').read_text())
    assert manifest['status'] == 'partial' and manifest['import_status'] == 'failed'
    assert (manager.directory / 'raw_samples.csv').exists()
    assert (manager.directory / 'monitoring.db').exists()


@pytest.mark.parametrize('status', ['collecting', 'failed'])
@pytest.mark.parametrize('policy', ['warn', 'fail'])
def test_late_collector_failure_cannot_report_completed(tmp_path: Path, endpoint: str, status: str, policy: str) -> None:
    from evalscope.perf.monitoring.storage import ensure_schema

    manager = MonitorManager(configuration(endpoint, on_error=policy), str(tmp_path))
    with sqlite3.connect(manager.directory / 'monitoring.db') as db:
        ensure_schema(db)
        db.execute(
            'INSERT INTO monitor_config(run_id,config_json,clock_json,status) VALUES (?,?,?,?)',
            (manager.run_id, '{}', '{}', status),
        )
    if policy == 'fail':
        with pytest.raises(RuntimeError, match='finalization failed'):
            manager.finish(tmp_path / 'benchmark_data.db', True)
    else:
        manager.finish(tmp_path / 'benchmark_data.db', True)
    manifest = json.loads((manager.directory / 'manifest.json').read_text())
    assert manifest['status'] == 'failed'


def test_manifest_failure_preserves_interruption(
    tmp_path: Path, endpoint: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evalscope.perf.monitoring import manager as manager_module

    manager = MonitorManager(configuration(endpoint, on_error='fail'), str(tmp_path))

    def fail_manifest(*_: object) -> None:
        raise OSError('simulated full disk')

    monkeypatch.setattr(manager_module, 'write_manifest', fail_manifest)
    manager.finish(tmp_path / 'benchmark_data.db', False)


def test_duplicate_samples_and_unknown_metric_metadata() -> None:
    source = MonitorSourceConfig(url='http://localhost/metrics', metrics='*')
    text = '# HELP custom_watts Exporter-defined power.\n# TYPE custom_watts gauge\n'
    text += '# UNIT custom_watts watts\ncustom_watts{device="a"} 42 123.5\n# EOF\n'
    rows, missing = parse_samples(text, 'application/openmetrics-text', source)
    assert not missing
    assert rows[0]['unit'] == 'watts'
    assert rows[0]['measurement_timestamp_s'] == 123.5
    assert rows[0]['help_text'] == 'Exporter-defined power.'
    assert rows[0]['value'] == 42
    rows, _ = parse_samples('x{gpu="0"} 1\nx{gpu="0"} 2\n', 'text/plain', source)
    assert len(rows) == 2
    assert all(row['validity'] == 'duplicate' and row['value'] is None for row in rows)
    assert {float(row['value_raw']) for row in rows} == {1.0, 2.0}


def test_target_authentication_is_same_origin_and_not_serialized() -> None:
    config = MonitorConfig(
        dcgm={'metrics': '*'},
        vllm={'metrics': '*'},
        sglang={'metrics': '*'},
        nodes=[{
            'name': 'server',
            'dcgm': 'http://engine:8000/hardware',
            'vllm': ['http://engine:8000/metrics', 'http://other:8000/metrics'],
            'sglang': 'http://engine:30000/metrics',
        }],
    ).resolve('http://engine:8000/v1/chat/completions', 'Bearer test-only-secret')
    targets = list(config.targets().values())
    assert len(targets) == 4
    for target in targets:
        expected = {'Authorization': 'Bearer test-only-secret'} if target.config.url == 'http://engine:8000/metrics' else {}
        assert target.config.runtime_headers() == expected
        assert 'test-only-secret' not in target.model_dump_json()
    assert 'test-only-secret' not in config.model_dump_json()


@pytest.mark.parametrize('source_name', ['dcgm', 'npu', 'node', 'vllm', 'sglang'])
def test_source_category_does_not_limit_metric_names(source_name: str, endpoint: str) -> None:
    config = MonitorConfig(**{source_name: {'url': endpoint + '/metrics', 'metrics': '*'}}).resolve(endpoint)
    target = next(iter(config.targets().values()))
    rows, missing = parse_samples(METRICS, 'text/plain', target.config)
    assert not missing
    assert {'load', 'requests_total', 'latency_seconds_count', 'size_sum'} <= {row['sample_name'] for row in rows}


def test_same_labels_on_two_targets_keep_separate_identities(tmp_path: Path, endpoint: str) -> None:
    async def exercise() -> None:
        config = MonitorConfig(
            interval_s=0.05,
            dcgm={'metrics': ['load'], 'match_labels': {'gpu': ['1']}},
            nodes=[
                {'name': 'first', 'dcgm': endpoint + '/first'},
                {'name': 'second', 'dcgm': endpoint + '/second'},
            ],
        )
        manager = MonitorManager(config, str(tmp_path))
        target = tmp_path / 'benchmark_data.db'
        sqlite3.connect(target).close()
        try:
            await manager.start()
            await asyncio.sleep(0.12)
        finally:
            await asyncio.to_thread(manager.finish, target, True)
        with sqlite3.connect(target) as db:
            records = db.execute('''SELECT t.node_name, d.labels_json, d.value
                FROM monitor_data d JOIN monitor_identity i ON i.record_id=d.id AND i.record_type='sample'
                JOIN monitor_targets t ON t.target_id=i.target_id AND t.run_id=d.run_id''').fetchall()
            assert {row[0] for row in records} == {'first', 'second'}
            assert all(json.loads(row[1]) == {'gpu': '1'} and row[2] == 0.8 for row in records)
            assert db.execute('SELECT count(DISTINCT target_id) FROM monitor_targets').fetchone()[0] == 2

    asyncio.run(exercise())

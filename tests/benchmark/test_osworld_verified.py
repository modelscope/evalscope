"""Offline OSWorld-Verified adapter, tool and scoring checks."""

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
from unittest.mock import AsyncMock, Mock

import pytest

from evalscope import TaskConfig, run_task
from evalscope.api.messages import ContentImage
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.osworld_verified import osworld_verified_adapter as adapter
from evalscope.benchmarks.osworld_verified import runtime
from evalscope.benchmarks.osworld_verified.actions import DesktopAction
from evalscope.benchmarks.osworld_verified.runtime import load_inventory, read_task
from evalscope.benchmarks.osworld_verified.worker import _check_controller_response
from evalscope.constants import ScoreStatus


@pytest.fixture
def desktop(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Mock:
    records = [{'id': str(i), 'domain': 'os', 'proxy': i >= 312} for i in range(361)]
    monkeypatch.setattr(adapter, 'checkout', lambda: tmp_path)
    monkeypatch.setattr(adapter, 'load_inventory', lambda root: records)
    monkeypatch.setattr(adapter, 'read_task', lambda root, r: {'instruction': 'Open a file', 'evaluator': 'hidden_rubric'})
    monkeypatch.delenv('PROXY_CONFIG_FILE', raising=False)
    session = Mock()
    session.request.side_effect = lambda p: {'reward': 0.75} if p is None else {'screenshot': 'frame.png'}

    @contextmanager
    def open_session(*args: Any) -> Iterator[Mock]:
        try:
            yield session
        finally:
            session.close()

    monkeypatch.setattr(adapter, 'desktop_session', open_session)
    return session


def benchmark(**kwargs: Any) -> adapter.OSWorldVerifiedAdapter:
    cfg = TaskConfig(model='scripted', eval_type='mock_llm', datasets=['osworld_verified'], **kwargs)
    return get_benchmark('osworld_verified', cfg)


def test_split_filter_and_proxy_preflight(desktop: Mock, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert len(benchmark().load_dataset()['default']) == 312
    args = {'osworld_verified': {'subset_list': ['nogdrive']}}
    with pytest.raises(ValueError, match='PROXY_CONFIG_FILE'):
        benchmark(dataset_args=args).load_dataset()
    proxy = tmp_path / 'proxy.json'
    proxy.write_text(json.dumps([dict(host='example.org', port=1080, username='u', password='p')]))
    monkeypatch.setenv('PROXY_CONFIG_FILE', str(proxy))
    assert len(benchmark(dataset_args=args).load_dataset()['nogdrive']) == 361
    args = {'osworld_verified': {'extra_params': {'task_ids': ['3', '6']}}}
    samples = benchmark(dataset_args=args, repeats=2, limit=1).load_dataset()['default']
    assert [s.metadata['id'] for s in samples] == ['3', '3']
    assert samples[0].id != samples[1].id
    desktop.request.assert_not_called()


def test_reject_modified_files(tmp_path: Path) -> None:
    examples = tmp_path / 'evaluation_examples'
    (examples / 'examples/os').mkdir(parents=True)
    (examples / 'test_nogdrive.json').write_text('{}')
    with pytest.raises(ValueError, match='split'):
        load_inventory(tmp_path)
    (examples / 'examples/os/task.json').write_text('{}')
    with pytest.raises(ValueError, match='changed'):
        read_task(tmp_path, dict(domain='os', id='task', task_sha256='wrong'))


def cache_config(path: Path, **kwargs: Any) -> TaskConfig:
    return TaskConfig(
        model='mock',
        eval_type='mock_llm',
        agent_config={'max_steps': 1},
        datasets=['osworld_verified'],
        eval_batch_size=1,
        limit=3,
        work_dir=str(path),
        no_timestamp=True,
        **kwargs,
    )


@pytest.mark.parametrize('ids', [None, ['4', '5', '6']])
def test_reject_rerun_before_cache_write(desktop: Mock, tmp_path: Path, ids: list[str] | None) -> None:
    run_task(cache_config(tmp_path))
    desktop.reset_mock()
    files = [
        tmp_path / 'configs/task_config.yaml',
        tmp_path / 'predictions/mock/osworld_verified_default.jsonl',
        tmp_path / 'reviews/mock/osworld_verified_default.jsonl',
    ]
    original = {path: path.read_bytes() for path in files}
    args = {'osworld_verified': {'extra_params': {'task_ids': ids}}} if ids else {}
    with pytest.raises(ValueError, match='OSWorld-Verified.*rerun_review'):
        run_task(cache_config(tmp_path, use_cache=str(tmp_path), rerun_review=True, dataset_args=args))
    desktop.request.assert_not_called()
    assert {path: path.read_bytes() for path in files} == original


def test_resume_runs_only_missing_desktop(desktop: Mock, tmp_path: Path) -> None:
    run_task(cache_config(tmp_path))
    # Keep a completed task, a prediction awaiting review and a task without a prediction.
    for folder, count in [('predictions', 2), ('reviews', 1)]:
        path = next((tmp_path / folder).glob('*/*.jsonl'))
        path.write_bytes(b''.join(path.read_bytes().splitlines(keepends=True)[:count]))
    desktop.reset_mock()
    run_task(cache_config(tmp_path, use_cache=str(tmp_path)))
    desktop.close.assert_called_once()
    reviews = next(tmp_path.glob('reviews/*/*.jsonl')).read_text().splitlines()
    assert sorted(json.loads(row)['index'] for row in reviews) == [0, 1, 2]
    report = json.loads(next(tmp_path.glob('reports/*/osworld_verified.json')).read_text())
    assert report['execution_summary']['succeeded'] == 3
    assert report['metrics'][0]['score'] == 0.75


@pytest.mark.parametrize('args', [
    {'action': 'CLICK', 'x': 1920, 'y': 1},
    {'action': 'CLICK', 'x': True, 'y': 9},
    {'action': 'DONE', 'text': 'extra'},
    {'action': 'PRESS', 'key': "'"},
    {'action': 'HOTKEY', 'keys': []},
    {'action': 'exec', 'text': 'print(1)'},
])
def test_reject_invalid_action(args: dict) -> None:
    with pytest.raises(ValueError):
        DesktopAction.model_validate(args)


def scripted(*actions: dict) -> Mock:
    model = Mock()
    model.name = 'scripted'
    model.generate_async = AsyncMock(side_effect=[
        ModelOutput.for_tool_call(model.name, 'desktop', a, tool_call_id=str(i)) for i, a in enumerate(actions)
    ])
    return model


@pytest.mark.parametrize('terminal', ['FAIL', 'DONE'])
def test_native_loop(desktop: Mock, tmp_path: Path, terminal: str) -> None:
    bench = benchmark(limit=1)
    sample = bench.load_dataset()['default'][0]
    model = scripted({'action': 'CLICK', 'x': 830, 'y': 420}, {'action': terminal})
    state = bench.run_inference(model, sample, str(tmp_path))
    first = model.generate_async.await_args_list[0].kwargs
    assert [tool.name for tool in first['tools']] == ['desktop']
    assert isinstance(first['input'][1].content[1], ContentImage)
    assert 'hidden_rubric' not in str(first['input'])
    assert [call.args[0] for call in desktop.request.call_args_list[1:]] == [
        {'action_type': 'CLICK', 'parameters': {'x': 830, 'y': 420}},
        {'action_type': terminal, 'parameters': {}},
        None,
    ]
    desktop.close.assert_called_once()
    assert state.agent_trace is not None
    assert bench.calculate_metrics(state).score.value == {'reward': 0.75}
    assert bench.calculate_metrics(state).score.main_value == 0.75
    assert desktop.request.call_count == 4


def test_transport_error_excludes_task(desktop: Mock, tmp_path: Path) -> None:
    bench = benchmark(limit=1)
    sample = bench.load_dataset()['default'][0]
    desktop.request.side_effect = [{'screenshot': 'frame.png'}, TimeoutError('desktop timed out')]
    state = bench.run_inference(scripted({'action': 'WAIT'}), sample, str(tmp_path))
    assert bench.calculate_metrics(state).score.status == ScoreStatus.INVALID_SESSION
    assert desktop.request.call_count == 2
    desktop.close.assert_called_once()


def test_text_is_never_an_action(desktop: Mock, tmp_path: Path) -> None:
    bench = benchmark(limit=1, agent_config={'max_steps': 1})
    sample = bench.load_dataset()['default'][0]
    model = scripted()
    model.generate_async = AsyncMock(return_value=ModelOutput.from_content('scripted', 'FAIL'))
    state = bench.run_inference(model, sample, str(tmp_path))
    assert desktop.request.call_count == 2
    desktop.request.assert_called_with(None)
    assert 'last_action' not in state.metadata


def test_provider_error_is_not_fail(desktop: Mock, tmp_path: Path) -> None:
    bench = benchmark(limit=1)
    sample = bench.load_dataset()['default'][0]
    model = scripted()
    model.generate_async = AsyncMock(return_value=ModelOutput.from_content('scripted', '', error='server unavailable'))
    state = bench.run_inference(model, sample, str(tmp_path))
    assert bench.calculate_metrics(state).score.status == ScoreStatus.INVALID_SESSION
    assert desktop.request.call_count == 1
    desktop.close.assert_called_once()


@pytest.mark.parametrize('failure', [None, False])
def test_controller_failure_interrupts_episode(failure: Any) -> None:
    def controller(success: bool) -> Any:
        return {'returncode': 0} if success else failure

    guarded = _check_controller_response(controller)
    assert guarded(success=True) == {'returncode': 0}
    with pytest.raises(RuntimeError, match='controller failed'):
        guarded(False)


def test_report_preserves_partial_credit_and_excludes_failed_session(desktop: Mock, tmp_path: Path) -> None:
    rewards = iter([1.0, 0.0, 0.25, 0.5, None])

    def request(payload: dict | None) -> dict:
        if payload is not None:
            return {'screenshot': 'frame.png'}
        reward = next(rewards)
        if reward is None:
            raise RuntimeError('Desktop connection lost')
        return {'reward': reward}

    desktop.request.side_effect = request
    run_task(TaskConfig(
        model='mock',
        eval_type='mock_llm',
        agent_config={'max_steps': 1},
        datasets=['osworld_verified'],
        limit=5,
        eval_batch_size=1,
        work_dir=str(tmp_path),
    ))
    report = json.loads(next(tmp_path.glob('*/reports/*/osworld_verified.json')).read_text())
    assert report['execution_summary']['errored'] == 1
    assert report['execution_summary']['succeeded'] == 4
    assert report['metrics'][0]['score'] == pytest.approx(0.4375)


def test_modelscope_assets_preserve_web_targets_and_original_digest(tmp_path: Path) -> None:
    folder = tmp_path / 'evaluation_examples/examples/os'
    folder.mkdir(parents=True)
    prefix = 'https://huggingface.co/datasets/xlangai/ubuntu_osworld_file_cache/resolve/main/'
    url = prefix + 'os/1/test%20file.pdf?download=true'
    website = 'https://huggingface.co/papers/date/2024-03-01'
    task = dict(
        instruction=f'Download {url}',
        config=[{'url': url}, {'urls_to_open': [website]}],
        evaluator={'expected': {'path': [url]}, 'postconfig': [{'url': url}]},
    )
    path = folder / '1.json'
    path.write_text(json.dumps(task))
    digest = runtime.file_sha256(path)
    out = read_task(tmp_path, dict(domain='os', id='1', task_sha256=digest))
    mirror = f'https://www.modelscope.cn/datasets/xlangai/ubuntu_osworld_file_cache/resolve/{runtime.ASSET_REVISION}/'
    assert json.dumps(out).count(mirror + 'os/1/test%20file.pdf?download=true') == 4
    assert out['config'][1]['urls_to_open'] == [website]
    assert runtime.file_sha256(path) == digest


def test_history_is_a_private_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / 'seed.sqlite'
    db.write_bytes(b'seed')
    fetch = Mock(return_value=str(db))
    monkeypatch.setattr(runtime, 'download_dataset_file', fetch)
    runtime.prepare_history({'id': '1'}, tmp_path, 'hub')
    fetch.assert_not_called()
    runtime.prepare_history({'id': '2', 'config': [{'type': 'update_browse_history'}]}, tmp_path, 'hub')
    active = tmp_path / 'cache/2/history_new.sqlite'
    assert active.read_bytes() == b'seed'
    active.write_bytes(b'modified')
    assert db.read_bytes() == b'seed'
    assert fetch.call_args.kwargs['revision'] == runtime.ASSET_REVISION

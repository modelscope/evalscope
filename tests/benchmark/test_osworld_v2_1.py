"""Offline contract tests for the OSWorld 2.1 runner and EvalScope adapter."""

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
from unittest.mock import AsyncMock, Mock

import pytest

from evalscope import TaskConfig, run_task
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.osworld_v2_1 import osworld_v2_1_adapter as adapter
from evalscope.benchmarks.osworld_v2_1 import prepare, runner
from evalscope.constants import ScoreStatus


@pytest.fixture
def desktop(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Mock:
    # Dataset discovery must never import task modules into EvalScope.
    tasks = tmp_path / 'evaluation_examples/task_class'
    tasks.mkdir(parents=True)
    manifest = tmp_path / 'benchmark_releases/osworld-v2.1.task_hashes.json'
    manifest.parent.mkdir()
    files = {}
    for item in ('012', '040'):
        path = tasks / f'task_{item}.py'
        path.write_text(f'raise RuntimeError("imported")\nclass Task:\n    instruction = "Task {item}"\n')
        files[path.name] = {'sha256': adapter.file_sha256(path)}
    manifest.write_text(json.dumps({'files': files}))
    monkeypatch.setattr(adapter, '_MANIFEST', adapter.file_sha256(manifest))
    monkeypatch.setattr(adapter, 'checkout', lambda: tmp_path)
    monkeypatch.setenv('OSWORLD_V2_TASKS', str(tasks))
    monkeypatch.setenv('OSWORLD_FILE_BASE_URL', str(tmp_path / 'assets'))
    index = tmp_path / '.evalscope/assets.json'
    index.parent.mkdir()
    index.write_text('{}')
    monkeypatch.setattr(adapter, 'ASSET_DIGEST', adapter.file_sha256(index))
    session = Mock()
    session.request.side_effect = lambda payload: {'reward': 0.25} if payload is None else {'screenshot': 'frame.png', 'instruction': 'Task instruction'}

    @contextmanager
    def open_session(*args: Any, **kwargs: Any) -> Iterator[Mock]:
        try:
            yield session
        finally:
            session.close()

    monkeypatch.setattr(adapter, 'desktop_session', open_session)
    return session


def config(path: Path, ids: tuple[str, ...] = ('012', '040'), **kwargs: Any) -> TaskConfig:
    return TaskConfig(
        model='mock',
        eval_type='mock_llm',
        datasets=['osworld_v2_1'],
        eval_batch_size=1,
        work_dir=str(path),
        no_timestamp=True,
        agent_config={'max_steps': 2},
        dataset_args={'osworld_v2_1': {'extra_params': {'task_ids': list(ids)}}},
        **kwargs,
    )


def test_report_and_resume(tmp_path: Path, desktop: Mock) -> None:
    run_task(config(tmp_path))
    assert desktop.close.call_count == 2
    report = json.loads(next(tmp_path.glob('reports/*/osworld_v2_1.json')).read_text())
    assert report['metrics'][0]['score'] == 0.25
    assert report['execution_summary']['succeeded'] == 2
    desktop.reset_mock()
    run_task(config(tmp_path, use_cache=str(tmp_path)))
    desktop.request.assert_not_called()
    with pytest.raises(ValueError, match='rerun_review'):
        run_task(config(tmp_path, use_cache=str(tmp_path), rerun_review=True))


def test_pinned_task_and_selection(tmp_path: Path, desktop: Mock) -> None:
    with pytest.raises(ValueError, match='task_ids'):
        get_benchmark('osworld_v2_1', config(tmp_path, ids=('999',))).load_dataset()
    bench = get_benchmark('osworld_v2_1', config(tmp_path, ids=('012',)))
    sample = bench.load_dataset()['desktop'][0]
    assert sample.metadata['id'] == '012'
    (tmp_path / 'evaluation_examples/task_class/task_012.py').write_text('changed')
    model = Mock()
    model.name = 'scripted'
    state = bench.run_inference(model, sample, str(tmp_path))
    assert bench.calculate_metrics(state).score.status == ScoreStatus.INVALID_SESSION
    desktop.request.assert_not_called()


def test_assets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index = tmp_path / '.evalscope/assets.json'
    index.parent.mkdir()
    index.write_text(json.dumps({'task_012/input': hashlib.sha256(b'data').hexdigest()}))
    monkeypatch.setattr(adapter, 'ASSET_DIGEST', adapter.file_sha256(index))
    with pytest.raises(FileNotFoundError):
        adapter.verify_assets(tmp_path, tmp_path, '012')
    path = tmp_path / 'task_012/input'
    path.parent.mkdir()
    path.write_bytes(b'bad')
    with pytest.raises(ValueError, match='revision'):
        adapter.verify_assets(tmp_path, tmp_path, '012')
    path.write_bytes(b'data')
    adapter.verify_assets(tmp_path, tmp_path, '012')


def test_phase_and_question(tmp_path: Path, desktop: Mock) -> None:
    bench = get_benchmark('osworld_v2_1', config(tmp_path, ids=('012',)))
    sample = bench.load_dataset()['desktop'][0]
    desktop.request.side_effect = [
        {'screenshot': 'first.png', 'instruction': 'First goal', 'ask_user': True},
        {'answer': 'Use the blue file'},
        {'screenshot': 'first_done.png'},
        {'screenshot': 'second.png', 'instruction': 'Second goal'},
        {'screenshot': 'second_done.png'},
        {'reward': 0.6, 'partial_scores': {'file': 0.6}},
    ]
    model = Mock()
    model.name = 'scripted'
    model.generate_async = AsyncMock(
        side_effect=[
            ModelOutput.for_tool_call(model.name, 'ask_user', {'question': 'Which file?'}, tool_call_id='1'),
            ModelOutput.for_tool_call(model.name, 'desktop', {'action': 'DONE'}, tool_call_id='2'),
            ModelOutput.for_tool_call(model.name, 'desktop', {'action': 'DONE'}, tool_call_id='3'),
        ]
    )
    state = bench.run_inference(model, sample, str(tmp_path))
    calls = model.generate_async.await_args_list
    assert [t.name for t in calls[0].kwargs['tools']] == ['desktop', 'ask_user']
    assert 'Use the blue file' in str(calls[1].kwargs['input'])
    assert 'First goal' not in str(calls[2].kwargs['input'])
    assert 'Second goal' in str(calls[2].kwargs['input'])
    assert desktop.request.call_args_list[1].args[0] == {'question': 'Which file?'}
    assert state.metadata['partial_scores'] == {'file': 0.6}
    assert bench.calculate_metrics(state).score.main_value == 0.6
    assert desktop.close.call_count == 1


def test_phase_gate_and_partial_reward(tmp_path: Path) -> None:
    env = Mock(current_use_proxy=False, user_simulator=None, _traj_no=0)
    first = {'evaluate': lambda _: 0.35, 'gate_min_score': 0.35}
    second = {'evaluate': lambda _: 0.1, 'setup': Mock(), 'instruction': 'next', 'pause_after_setup_seconds': 0}
    scores = []
    assert runner.finish_phase(env, [first, second], scores, tmp_path)['instruction'] == 'next'
    assert runner.finish_phase(env, [first, second], scores, tmp_path)['reward'] == 0.45
    first['gate_min_score'] = 0.4
    assert runner.finish_phase(env, [first, second], [], tmp_path)['reward'] == 0.35
    second['setup'].assert_called_once()


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -0.2, 1.3, {}])
def test_malformed_reward_is_not_zero(tmp_path: Path, bad: Any) -> None:
    with pytest.raises((KeyError, ValueError)):
        runner.save_result(bad, tmp_path)


def test_save_official_breakdown(tmp_path: Path) -> None:
    result = {'score': 0.375, 'partial_scores': {'one': {'weight': 0.5, 'score': 0.75}}}
    assert runner.save_result(result, tmp_path) == {'reward': 0.375, 'partial_scores': result['partial_scores']}
    assert json.loads((tmp_path / 'result.json').read_text()) == result
    assert runner.save_result(0.0, tmp_path) == {'reward': 0.0}


def test_missing_output_and_failed_transfer(tmp_path: Path) -> None:
    env = Mock()
    env.controller.get_file.return_value = None
    env.evaluate.side_effect = lambda: env.controller.get_file('/home/user/result') or 0.0
    assert runner.evaluate(env, tmp_path) == {'reward': 0.0}
    env.setup_controller.execute.assert_called_once_with(['test', '!', '-e', '/home/user/result'], check=True)
    env.setup_controller.execute.side_effect = RuntimeError('File exists')
    with pytest.raises(RuntimeError, match='File exists'):
        runner.evaluate(env, tmp_path)


def test_modelscope_selection_and_hash_check(tmp_path: Path, desktop: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OSWORLD_V2_TASKS')
    monkeypatch.delenv('OSWORLD_FILE_BASE_URL')
    index = tmp_path / '.evalscope/assets.json'
    index.write_text(json.dumps({'task_012/input': hashlib.sha256(b'input').hexdigest()}))
    monkeypatch.setattr(adapter, 'ASSET_DIGEST', adapter.file_sha256(index))
    assets = tmp_path / 'assets'
    (assets / 'task_012').mkdir(parents=True)
    (assets / 'task_012/input').write_bytes(b'input')
    fetch = Mock(side_effect=[str(tmp_path / 'evaluation_examples/task_class'), str(assets)])
    monkeypatch.setattr(adapter, 'download_dataset_snapshot', fetch)
    cfg = config(tmp_path, ids=('012',), dataset_dir=str(tmp_path / 'hub'))
    run_task(cfg)
    tasks, media = fetch.call_args_list
    assert tasks.args == ('evalscope/osworld_v2_tasks',)
    assert tasks.kwargs == dict(
        revision=prepare.TASK_REVISION, cache_dir=cfg.dataset_dir, allow_file_pattern=['task_012.py']
    )
    assert media.args == ('evalscope/osworld_v2_assets_gated',)
    assert media.kwargs['revision'] == prepare.ASSET_REVISION
    assert media.kwargs['cache_dir'] == cfg.dataset_dir
    assert 'task_012/*' in media.kwargs['allow_file_pattern']
    assert desktop.close.call_count == 1


def test_asset_index_rejects_incomplete_mirror(monkeypatch: pytest.MonkeyPatch) -> None:
    from modelscope.hub.api import HubApi

    rows = [{'Path': 'task_007_hitl/input', 'Sha256': 'c' * 64, 'Type': 'blob'}]
    get_files = Mock(return_value=rows)
    monkeypatch.setattr(HubApi, 'get_dataset_files', get_files)
    with pytest.raises(ValueError, match='metadata'):
        prepare._asset_index()
    assert get_files.call_args.kwargs['revision'] == prepare.ASSET_REVISION


def test_hitl_asset_is_required(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index = tmp_path / '.evalscope/assets.json'
    index.parent.mkdir()
    index.write_text(json.dumps({'task_007_hitl/input': '0' * 64}))
    monkeypatch.setattr(adapter, 'ASSET_DIGEST', adapter.file_sha256(index))
    with pytest.raises(FileNotFoundError, match='task_007_hitl'):
        adapter.verify_assets(tmp_path, tmp_path, '007')


def test_first_run_retry_and_concurrent_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from concurrent.futures import ThreadPoolExecutor

    root = tmp_path.resolve() / 'osworld'
    monkeypatch.setenv('OSWORLD_V2_ROOT', str(root))
    monkeypatch.delenv('OSWORLD_V2_PYTHON', raising=False)
    monkeypatch.setattr(prepare, 'ASSET_DIGEST', hashlib.sha256(b'{}').hexdigest())
    monkeypatch.setattr(prepare, '_asset_index', lambda: '{}')

    def checkout(repo: str, commit: str, path: Path, *folders: str) -> None:
        if commit == prepare.OSWORLD_COMMIT:
            env = path / 'desktop_env'
            (env / 'providers').mkdir(parents=True, exist_ok=True)
            (env / 'providers/__init__.py').write_text('    if provider_name == "vmware":')
            (env / 'desktop_env.py').write_text('{"aliyun", "volcengine"}:')
        else:
            (path / 'provider').mkdir(parents=True, exist_ok=True)
            (path / 'provider/provider.py').touch()
            (path / 'e2b_policy.py').touch()

    monkeypatch.setattr(prepare, '_checkout', checkout)
    install = Mock(side_effect=[RuntimeError('interrupted'), None])
    monkeypatch.setattr(prepare, '_install_dependencies', install)
    with pytest.raises(RuntimeError, match='interrupted'):
        prepare.checkout()
    assert not (root / '.evalscope/version').exists()
    python = root / '.venv/bin/python'
    python.parent.mkdir(parents=True)
    python.touch()
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda _: prepare.checkout(), range(3)))
    assert results == [root] * 3
    assert prepare.checkout() == root
    assert install.call_count == 2
    assert 'E2BProvider' in (root / '.evalscope/desktop_env/providers/__init__.py').read_text()
    assert 'E2BProvider' not in (root / 'desktop_env/providers/__init__.py').read_text()


@pytest.mark.parametrize('text', ['missing', 'anchor anchor'])
def test_provider_patch_requires_unique_anchor(tmp_path: Path, text: str) -> None:
    path = tmp_path / 'provider.py'
    path.write_text(text)
    with pytest.raises(ValueError, match='provider layout'):
        prepare._patch(path, 'anchor', 'patched')
    assert path.read_text() == text


def test_image_tools_only_use_available_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / '.evalscope').mkdir()
    monkeypatch.setenv('PATH', str(tmp_path))
    with pytest.raises(RuntimeError, match='ImageMagick'):
        prepare.worker_path(tmp_path, '051')
    for name in ('identify', 'convert'):
        command = tmp_path / name
        command.touch(mode=0o700)
    assert str(tmp_path) in prepare.worker_path(tmp_path, '051').split(':')


def test_media_install_is_lazy_and_respects_custom_python(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    monkeypatch.delenv('OSWORLD_V2_PYTHON', raising=False)
    monkeypatch.setattr(prepare, '_uv', lambda root: 'uv')
    installer = Mock(side_effect=subprocess.CalledProcessError(1, 'uv'))
    monkeypatch.setattr(prepare.subprocess, 'run', installer)
    (tmp_path / '.evalscope').mkdir()
    prepare.worker_path(tmp_path, '012')
    installer.assert_not_called()
    with pytest.raises(RuntimeError, match='FFmpeg'):
        prepare.worker_path(tmp_path, '056')
    binary = tmp_path / '.venv/bin/ffprobe'
    binary.parent.mkdir(parents=True)
    binary.touch()
    assert prepare.worker_path(tmp_path, '056').split(':')[0] == str(binary.parent)
    monkeypatch.setenv('OSWORLD_V2_PYTHON', str(tmp_path / 'custom/python'))
    prepare.worker_path(tmp_path, '056')
    installer.assert_called_once()

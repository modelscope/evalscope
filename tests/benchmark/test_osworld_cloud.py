"""Offline checks for the shared OSWorld cloud worker and sandbox lifecycle."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest

from evalscope.benchmarks.osworld_verified import cloud
from evalscope.benchmarks.osworld_verified.runtime import DEFAULT_TEMPLATE, OSWORLD_COMMIT


def test_retry_and_share_one_evaluator(monkeypatch: pytest.MonkeyPatch) -> None:
    failed, judge = Mock(), Mock()
    failed.commands.run.side_effect = RuntimeError('interrupted')
    create = Mock(side_effect=[failed, judge])
    monkeypatch.setattr(cloud, '_create', create)
    evaluator = cloud.Evaluator()

    def acquire(_: int) -> Mock:
        return evaluator.acquire('key', 900, 'xlang-ai/OSWorld', OSWORLD_COMMIT, 'abc')

    with pytest.raises(RuntimeError, match='interrupted'):
        acquire(0)
    failed.kill.assert_called_once()
    with ThreadPoolExecutor(max_workers=3) as pool:
        assert list(pool.map(acquire, range(3))) == [judge] * 3
    judge.commands.run.assert_called_once()
    evaluator.close()
    evaluator.close()
    judge.kill.assert_called_once()


def test_separate_desktops_and_private_control_channel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    evaluator = cloud.Evaluator()
    judge, first, second = Mock(), Mock(), Mock()
    monkeypatch.setattr(cloud, '_create', Mock(side_effect=[judge, first, second]))
    monkeypatch.setenv('MODELSCOPE_API_TOKEN', 'hub-secret')
    monkeypatch.setenv('DASHSCOPE_API_KEY', 'model-secret')
    for i, guest in enumerate((first, second)):
        guest.sandbox_id = f'desktop-{i}'
        guest.traffic_access_token = f'token-{i}'
        guest.get_host.side_effect = lambda port: f'{port}.test'
        process = MagicMock()
        judge.commands.run.return_value = process
        process.__iter__.return_value = iter([
            ('{"screen', None, None), ('shot":"0000.png"}\n', None, None),
            ('{"reward":0.5}\n', None, None),
        ])
        judge.files.read.side_effect = [b'\x89PNGdata', b'0.5']
        with cloud.desktop_session(
            evaluator, tmp_path, DEFAULT_TEMPLATE, 'account-secret', False, 900,
            repo='xlang-ai/OSWorld', commit=OSWORLD_COMMIT, task_id='abc', files={},
        ) as session:
            config = json.loads(process.send_stdin.call_args.args[0])
            assert config['token'] == guest.traffic_access_token
            assert all(key not in str(judge.mock_calls) for key in ('account-secret', 'hub-secret', 'model-secret'))
            assert 'secret' not in str(process.mock_calls)
            assert session.request({})['screenshot'] == '0000.png'
            assert (tmp_path / '0000.png').read_bytes() == b'\x89PNGdata'
            assert session.request(None)['reward'] == 0.5
            assert (tmp_path / 'result.json').read_bytes() == b'0.5'
        guest.kill.assert_called_once()
        guest.files.write.assert_not_called()
        judge.kill.assert_not_called()
    assert len({call.args[0] for call in judge.files.remove.call_args_list}) == 2
    evaluator.close()
    judge.kill.assert_called_once()


def test_worker_failure_releases_guest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    judge, guest = Mock(), Mock()
    evaluator = Mock()
    evaluator.acquire.return_value = judge
    monkeypatch.setattr(cloud, '_create', Mock(return_value=guest))
    judge.commands.run.side_effect = TimeoutError('worker unavailable')
    with pytest.raises(TimeoutError):
        with cloud.desktop_session(
            evaluator, tmp_path, DEFAULT_TEMPLATE, 'key', False, 900,
            repo='xlang-ai/OSWorld', commit=OSWORLD_COMMIT, task_id='abc', files={},
        ):
            pytest.fail('Worker startup should fail')
    guest.kill.assert_called_once()
    judge.files.remove.assert_called_once()


def test_mismatched_result_is_not_recorded(tmp_path: Path) -> None:
    process = MagicMock()
    process.__iter__.return_value = iter([('{"reward":0.5}\n', None, None)])
    judge = Mock()
    judge.files.read.return_value = b'{"score":0.0}'
    with pytest.raises(ValueError, match='Inconsistent'):
        cloud.Desktop(judge, process, '/work', tmp_path).request(None)
    assert not (tmp_path / 'result.json').exists()


def test_reject_public_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    sdk = Mock()
    sandbox = sdk.Sandbox.create.return_value
    sandbox.traffic_access_token = None
    monkeypatch.setitem(sys.modules, 'e2b', sdk)
    with pytest.raises(RuntimeError, match='private traffic'):
        cloud._create(DEFAULT_TEMPLATE, 'key', 900)
    options = sdk.Sandbox.create.call_args.kwargs
    assert options['secure'] and options['network']['allow_public_traffic'] is False
    sandbox.kill.assert_called_once()

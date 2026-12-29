"""Regression coverage for OpenCompass temporary task-config cleanup."""

import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Callable, Dict, List

import pytest

from evalscope.backend.opencompass import backend_manager
from evalscope.backend.opencompass.backend_manager import CmdMode, OpenCompassBackendManager, RunMode


@dataclass
class _FakeApiModelConfig:
    path: str
    openai_api_base: str
    abbr: str = ''
    meta_template: Any = None


class _FakeTaskConfig:
    def __init__(self) -> None:
        self.datasets: List[Dict[str, Any]] = []
        self.models: List[Dict[str, Any]] = []

    def dump(self, path: str) -> None:
        Path(path).write_text('# dummy opencompass config\n', encoding='utf-8')


def _install_fake_opencompass(monkeypatch: pytest.MonkeyPatch, run_task: Callable[..., None]) -> None:
    opencompass = ModuleType('opencompass')
    cli = ModuleType('opencompass.cli')
    arguments = ModuleType('opencompass.cli.arguments')
    main = ModuleType('opencompass.cli.main')
    arguments.ApiModelConfig = _FakeApiModelConfig
    main.run_task = run_task
    monkeypatch.setitem(sys.modules, 'opencompass', opencompass)
    monkeypatch.setitem(sys.modules, 'opencompass.cli', cli)
    monkeypatch.setitem(sys.modules, 'opencompass.cli.arguments', arguments)
    monkeypatch.setitem(sys.modules, 'opencompass.cli.main', main)


def _make_manager() -> OpenCompassBackendManager:
    manager = OpenCompassBackendManager.__new__(OpenCompassBackendManager)
    manager.args = SimpleNamespace(
        models=[{
            'path': 'qwen-7b-chat',
            'openai_api_base': 'http://127.0.0.1:8000/v1/chat/completions',
        }],
        datasets=['mmlu'],
        limit=None,
        config=None,
    )
    manager.list_datasets = lambda return_details=False: (
        ['mmlu'],
        [{'dataset_name': 'mmlu', 'reader_cfg': {}}],
    )
    manager.load_task_template = _FakeTaskConfig
    return manager


def _track_temp_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> List[tempfile._TemporaryFileWrapper]:
    created: List[tempfile._TemporaryFileWrapper] = []
    real_named_temporary_file = tempfile.NamedTemporaryFile

    def _named_temporary_file(*args: Any, **kwargs: Any) -> tempfile._TemporaryFileWrapper:
        handle = real_named_temporary_file(*args, dir=tmp_path, **kwargs)
        created.append(handle)
        return handle

    monkeypatch.setattr(backend_manager.tempfile, 'NamedTemporaryFile', _named_temporary_file)
    return created


@pytest.mark.parametrize('run_task_error', [None, RuntimeError('opencompass failed'), KeyboardInterrupt()])
@pytest.mark.parametrize('unlink_fails', [False, True])
def test_opencompass_run_cleans_up_generated_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    run_task_error: BaseException | None,
    unlink_fails: bool,
) -> None:
    seen_configs: List[str] = []

    def _run_task(args: Any) -> None:
        seen_configs.append(args.config)
        assert len(created) == 1
        assert created[0].closed
        assert Path(args.config).read_text(encoding='utf-8') == '# dummy opencompass config\n'
        if run_task_error is not None:
            raise run_task_error

    _install_fake_opencompass(monkeypatch, _run_task)
    created = _track_temp_files(monkeypatch, tmp_path)
    manager = _make_manager()
    previous_config = tmp_path / 'previous.py'
    previous_config.touch()
    manager.args.config = str(previous_config)

    unlink = backend_manager.os.unlink

    def _unlink_with_lock(path: str) -> None:
        if created and path == created[0].name:
            raise PermissionError('config is locked')
        unlink(path)

    with monkeypatch.context() as patch:
        if unlink_fails:
            patch.setattr(backend_manager.os, 'unlink', _unlink_with_lock)
            patch.setattr(backend_manager.logger, 'propagate', True)
        if run_task_error is None:
            manager.run(run_mode=RunMode.FUNCTION)
        else:
            with pytest.raises(type(run_task_error)) as error:
                manager.run(run_mode=RunMode.FUNCTION)
            assert error.value is run_task_error

    assert seen_configs == [created[0].name]
    assert Path(created[0].name).exists() == unlink_fails
    assert manager.get_cmd(CmdMode.SCRIPT) == f'python -m run_oc {previous_config}'
    if unlink_fails:
        assert f'Could not remove OpenCompass task config {created[0].name}: config is locked' in caplog.text

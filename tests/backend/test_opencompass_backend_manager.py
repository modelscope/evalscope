"""Regression coverage for OpenCompass temporary task-config cleanup."""

import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Callable, Dict, List

import pytest

from evalscope.backend.opencompass import backend_manager
from evalscope.backend.opencompass.backend_manager import OpenCompassBackendManager, RunMode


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


def _track_temp_files(monkeypatch: pytest.MonkeyPatch) -> List[tempfile._TemporaryFileWrapper]:
    created: List[tempfile._TemporaryFileWrapper] = []
    real_named_temporary_file = tempfile.NamedTemporaryFile

    def _named_temporary_file(*args: Any, **kwargs: Any) -> tempfile._TemporaryFileWrapper:
        handle = real_named_temporary_file(*args, **kwargs)
        created.append(handle)
        return handle

    monkeypatch.setattr(backend_manager.tempfile, 'NamedTemporaryFile', _named_temporary_file)
    return created


@pytest.mark.parametrize('run_task_error', [None, RuntimeError('opencompass failed')])
def test_opencompass_run_closes_and_unlinks_temp_config(
    monkeypatch: pytest.MonkeyPatch,
    run_task_error: Exception | None,
) -> None:
    seen_configs: List[str] = []

    def _run_task(args: Any) -> None:
        seen_configs.append(args.config)
        assert Path(args.config).is_file()
        if run_task_error is not None:
            raise run_task_error

    _install_fake_opencompass(monkeypatch, _run_task)
    created = _track_temp_files(monkeypatch)
    manager = _make_manager()

    if run_task_error is None:
        manager.run(run_mode=RunMode.FUNCTION)
    else:
        with pytest.raises(RuntimeError, match='opencompass failed'):
            manager.run(run_mode=RunMode.FUNCTION)

    assert len(created) == 1
    assert created[0].closed
    assert seen_configs == [created[0].name]
    assert not Path(created[0].name).exists()

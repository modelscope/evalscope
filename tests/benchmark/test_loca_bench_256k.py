"""Exercise the LOCA-Bench adapter against the official CLI's file contract."""

import json
import subprocess
from pathlib import Path
from typing import Any

import datasets
import pytest
from pydantic import ValidationError

from evalscope import TaskConfig, run_task
from evalscope.benchmarks.loca_bench_256k import harness
from evalscope.report import Report

NAME = 'CanvasListTestS2LEnv'
ENVIRONMENT = 'gem.envs.canvas_list_test_s2l.canvas_list_test_s2l.CanvasListTestS2LEnv'
CONFIGURATION = {'name': NAME, 'env_class': ENVIRONMENT, 'env_params': {'seed': 13}, 'mcp_servers': {}}


def _config(tmp_path: Path, launcher: list[str]) -> TaskConfig:
    source = tmp_path / 'data'
    source.mkdir()
    row = {'name': NAME, 'env_class': ENVIRONMENT, 'configuration_json': json.dumps(CONFIGURATION)}
    (source / 'test.jsonl').write_text(json.dumps(row) + '\n', encoding='utf-8')
    return TaskConfig(
        model='mock-loca',
        eval_type='openai_api',
        api_url='http://127.0.0.1:12345/v1',
        api_key='stub',
        datasets=['loca_bench_256k'],
        dataset_args={
            'loca_bench_256k': {
                'local_path': str(source),
                'subset_list': [NAME],
                'extra_params': {'harness_launcher': launcher},
            }
        },
        work_dir=str(tmp_path / 'output'),
        dataset_dir=str(tmp_path / 'cache'),
        no_timestamp=True,
    )


@pytest.mark.parametrize('status', ['success', 'error'])
def test_official_file_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str) -> None:
    monkeypatch.setattr(datasets.config, 'HF_DATASETS_CACHE', str(tmp_path / 'hf-cache'))

    def run(command: list[str], cwd: Path, env: dict[str, str], **kwargs: Any) -> None:
        assert command[:3] == ['isolated-loca', 'run', '--strategy'] and command[3] == 'react'
        assert env['LOCA_OPENAI_BASE_URL'] == 'http://127.0.0.1:12345/v1'
        assert env['LOCA_OPENAI_API_KEY'] == 'stub'
        config_file = Path(command[command.index('--config-file') + 1])
        assert config_file.parent == cwd
        assert json.loads(config_file.read_text()) == {'configurations': [CONFIGURATION]}
        output = Path(command[command.index('--output-dir') + 1]) / 'tasks' / NAME / 'state0'
        output.mkdir(parents=True)
        (output / 'eval.json').write_text(
            json.dumps({'status': status, 'accuracy': 0.5, 'steps': 2, 'feedback': 'One case passed.'})
        )
        messages = [{'role': 'user', 'content': 'List exams.'}, {'role': 'assistant', 'content': 'Report complete.'}]
        (output / 'trajectory.json').write_text(json.dumps({'conversation': {'full_messages_history': messages}}))

    monkeypatch.setattr(harness.subprocess, 'run', run)
    config = _config(tmp_path, ['isolated-loca'])
    if status == 'error':
        with pytest.raises(ValidationError):
            run_task(config)
        return

    run_task(config)
    output = tmp_path / 'output'
    report_path = output / 'reports' / 'mock-loca' / 'loca_bench_256k.json'
    report = Report.from_dict(json.loads(report_path.read_text()))
    assert report.score == 0.5 and report.num == 1
    assert {metric.identity.name: metric.score for metric in report.metrics} == {'accuracy': 0.5, 'steps': 2.0}
    review_path = next((output / 'reviews' / 'mock-loca').glob('*.jsonl'))
    review = json.loads(review_path.read_text())
    assert review['agent_trace']['framework'] == 'loca-bench'
    assert review['sample_score']['score']['explanation'] == 'One case passed.'


def test_requires_isolated_launcher(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(datasets.config, 'HF_DATASETS_CACHE', str(tmp_path / 'hf-cache'))
    with pytest.raises(ValueError, match='trusted isolated launcher argv'):
        run_task(_config(tmp_path, []))


def test_launcher_error_includes_redacted_stderr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(datasets.config, 'HF_DATASETS_CACHE', str(tmp_path / 'hf-cache'))

    def run(command: list[str], **kwargs: Any) -> None:
        kwargs['stderr'].write(b'provider rejected stub')
        raise subprocess.CalledProcessError(7, command)

    monkeypatch.setattr(harness.subprocess, 'run', run)
    with pytest.raises(RuntimeError, match=r'exited with status 7\. provider rejected \[redacted\]'):
        run_task(_config(tmp_path, ['isolated-loca']))

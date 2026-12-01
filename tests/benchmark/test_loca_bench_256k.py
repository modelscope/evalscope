"""Exercise the LOCA-Bench adapter against the official CLI's file contract."""

import json
from pathlib import Path
from typing import Any

import datasets
import pytest
from pydantic import ValidationError

from evalscope import TaskConfig, run_task
from evalscope.agent.environments import enclave
from evalscope.api.agent.types import ExecResult
from evalscope.report import Report

BASE_URL = 'http://127.0.0.1:12345/v1'
NAME = 'CanvasListTestS2LEnv'
ENVIRONMENT = 'gem.envs.canvas_list_test_s2l.canvas_list_test_s2l.CanvasListTestS2LEnv'
CONFIGURATION = {'name': NAME, 'env_class': ENVIRONMENT, 'env_params': {'seed': 13}, 'mcp_servers': {}}


def _config(tmp_path: Path, api_url: str) -> TaskConfig:
    source = tmp_path / 'data'
    source.mkdir()
    row = {'name': NAME, 'env_class': ENVIRONMENT, 'configuration_json': json.dumps(CONFIGURATION)}
    (source / 'test.jsonl').write_text(json.dumps(row) + '\n', encoding='utf-8')
    return TaskConfig(
        model='mock-loca',
        eval_type='openai_api',
        api_url=api_url,
        api_key='stub',
        datasets=['loca_bench_256k'],
        dataset_args={
            'loca_bench_256k': {
                'local_path': str(source),
                'subset_list': [NAME],
            }
        },
        work_dir=str(tmp_path / 'output'),
        dataset_dir=str(tmp_path / 'cache'),
        no_timestamp=True,
    )


@pytest.mark.parametrize(
    ('status', 'endpoint_suffix'),
    [
        ('success', ''),
        ('success', '/chat/completions'),
        ('success', '/chat/completions/'),
        ('error', ''),
        ('runner_failure', ''),
        ('timeout', ''),
    ],
)
def test_official_file_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str, endpoint_suffix: str
) -> None:
    monkeypatch.setattr(datasets.config, 'HF_DATASETS_CACHE', str(tmp_path / 'hf-cache'))
    commands = []
    closed = []

    class Sandbox:
        def __init__(self, *, sandbox_config: dict[str, Any], **kwargs: Any) -> None:
            assert sandbox_config['image'] == 'evalscope-loca-bench:8b6fac4'
            assert sandbox_config['tools_config'] == ['shell_executor']

        async def exec(self, command: list[str], **kwargs: Any) -> ExecResult:
            commands.append(command)
            if command[0] == 'bash':
                assert json.loads(kwargs['input']) == {'configurations': [CONFIGURATION]}
            elif command[0] == 'loca':
                assert command[:4] == ['loca', 'run', '--strategy', 'react']
                assert command[command.index('--config-file') + 1] == 'config.json'
                assert kwargs['env'] == {'LOCA_OPENAI_BASE_URL': BASE_URL, 'LOCA_OPENAI_API_KEY': 'stub'}
                if status == 'runner_failure':
                    return ExecResult(returncode=7, stderr='provider rejected stub')
                if status == 'timeout':
                    return ExecResult(returncode=-1, timed_out=True)
            elif command == ['cat', f'output/tasks/{NAME}/state0/eval.json']:
                return ExecResult(
                    stdout=json.dumps({'status': status, 'accuracy': 0.5, 'steps': 2, 'feedback': 'One case passed.'})
                )
            elif command == ['cat', f'output/tasks/{NAME}/state0/trajectory.json']:
                messages = [
                    {'role': 'user', 'content': 'List exams.'},
                    {'role': 'assistant', 'content': 'Report complete.'},
                ]
                return ExecResult(stdout=json.dumps({'conversation': {'full_messages_history': messages}}))
            else:
                pytest.fail(f'Unexpected sandbox command {command}')
            return ExecResult()

        async def close(self) -> None:
            closed.append(True)

    monkeypatch.setattr(enclave, 'EnclaveAgentEnvironment', Sandbox)
    config = _config(tmp_path, f'{BASE_URL}{endpoint_suffix}')
    if status == 'error':
        with pytest.raises(ValidationError):
            run_task(config)
    elif status == 'runner_failure':
        with pytest.raises(RuntimeError, match=r'exited with status 7\. provider rejected \[redacted\]'):
            run_task(config)
    elif status == 'timeout':
        with pytest.raises(RuntimeError, match='runner timed out'):
            run_task(config)
    else:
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
        assert [cmd[0] for cmd in commands] == ['bash', 'loca', 'cat', 'cat']
    assert closed == [True]

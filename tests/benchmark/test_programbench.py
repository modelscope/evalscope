import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.programbench import utils
from evalscope.config import TaskConfig

pytest.importorskip('programbench')


def test_catalog_and_sample() -> None:
    adapter = get_benchmark('programbench')
    dataset, _ = adapter.load()
    assert len(dataset['default']) == 200
    record = utils.load_instances()['ajeetdsouza__zoxide.67ca1bc']
    sample = adapter.record_to_sample(record)
    assert sample.metadata['instance_id'] == record['instance_id']
    assert [tool.name for tool in sample.tools] == ['bash']


@pytest.mark.parametrize(
    ('statuses', 'error', 'expected'),
    [
        (['passed', 'failure', 'failure'], None, 0.5),
        (['not_run', 'not_run', 'not_run'], 'compile_failed', 0.0),
        (['passed', 'not_run', 'failure'], None, None),
    ],
)
def test_official_result_excludes_ignored_and_incomplete_tests(
    statuses: list[str], error: str | None, expected: float | None
) -> None:
    instance = {'branches': {'branch': {'ignored_tests': [{'name': 'ignored'}]}}}
    data = json.dumps({
        'test_branches': ['branch'],
        'error_code': error,
        'test_results': [
            {'name': name, 'status': status, 'branch': 'branch', 'extra': {}}
            for name, status in zip(('first', 'second', 'ignored'), statuses)
        ],
    }).encode()
    if expected is None:
        with pytest.raises(RuntimeError, match='did not complete'):
            utils.parse_grading_report(data, instance)
    else:
        assert utils.parse_grading_report(data, instance).score == expected


@pytest.mark.asyncio
async def test_grader_uploads_official_tests_and_releases_sandbox(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip('ms_enclave')
    pytest.importorskip('e2b')
    task = TaskConfig(model='mock', eval_type='mock_llm', sandbox={
        'enabled': True, 'engine': 'e2b', 'manager_config': {'api_key': 'placeholder'}
    })
    instance = {'instance_id': 'test__task.abc', 'image_name': 'programbench/test_1776_task.abc',
                'branches': {'branch': {}}}
    artifact = tmp_path / 'submission.tar.gz'
    artifact.write_bytes(b'submission')
    blob = tmp_path / 'branch.tar.gz'
    blob.write_bytes(b'tests')
    monkeypatch.setattr(utils, 'download_dataset_file', lambda *args, **kwargs: str(blob))
    monkeypatch.setattr(utils, 'resolve_e2b_docker_image', lambda *args: 'example.org/acr:converted')

    async def upload(directory: Path, target: str) -> None:
        assert target == '/tmp/evalscope-programbench'
        assert (directory / 'submissions/test__task.abc/submission.tar.gz').read_bytes() == b'submission'
        assert (directory / 'blobs/test__task.abc/tests/branch.tar.gz').read_bytes() == b'tests'

    report = b'{"test_branches":["branch"],"test_results":[{"branch":"branch","name":"first","status":"passed","extra":{}}]}'
    executor = AsyncMock(return_value=SimpleNamespace(returncode=0, stdout='x86_64', stderr=''))
    sandbox = SimpleNamespace(
        prepare=AsyncMock(), exec=executor, put_dir=upload, read_file=AsyncMock(return_value=report), close=AsyncMock()
    )
    monkeypatch.setattr(utils, 'EnclaveAgentEnvironment', lambda **config: sandbox)
    result = await utils.grade_submission(
        task=task, instance=instance, artifact=artifact, dataset_id='programbench/ProgramBench-Tests',
        cache_dir=str(tmp_path), grader_template='ready-grader', grader_python='python3', timeout=60,
        sandbox_timeout=None,
    )
    assert result.score == 1
    assert executor.await_args_list[1].args[0][-1] == 'example.org/acr:converted'
    assert executor.await_args_list[2].args[0][:2] == ['docker', 'tag']
    assert executor.await_args_list[3].kwargs['env']['DOCKER_DEFAULT_PLATFORM'] == 'linux/amd64'
    sandbox.close.assert_awaited_once()

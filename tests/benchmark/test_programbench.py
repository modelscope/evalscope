import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from evalscope.api.dataset import DatasetHub
from evalscope.api.evaluator import TaskState
from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.programbench import programbench_adapter, utils
from evalscope.config import TaskConfig
from evalscope.constants import HubType

pytest.importorskip('programbench')


def test_catalog_and_sample() -> None:
    adapter = get_benchmark('programbench')
    dataset, _ = adapter.load()
    assert len(dataset['default']) == 200
    assert adapter.dataset_id == utils.MODELSCOPE_TEST_DATASET_ID
    assert adapter.dataset_revision == utils.MODELSCOPE_TEST_REVISION
    record = utils.load_instances()['ajeetdsouza__zoxide.67ca1bc']
    sample = adapter.record_to_sample(record)
    assert sample.metadata['instance_id'] == record['instance_id']
    assert [tool.name for tool in sample.tools] == ['bash']


@pytest.mark.parametrize(
    ('statuses', 'error', 'branch_errors', 'expected'),
    [
        (['passed', 'failure', 'failure'], None, {}, 0.5),
        (['not_run', 'not_run', 'not_run'], 'compile_failed', {}, 0.0),
        (['passed', 'not_run', 'failure'], None, {}, 0.5),
        (
            ['passed', 'not_run', 'failure'],
            None,
            {'branch': [{'error_code': 'results_read_failed', 'error_details': 'missing results.xml'}]},
            None,
        ),
    ],
)
def test_official_result_counts_unrun_tests_and_excludes_ignored_tests(
    statuses: list[str], error: str | None, branch_errors: dict[str, list[dict[str, str]]], expected: float | None
) -> None:
    instance = {'branches': {'branch': {'ignored_tests': [{'name': 'ignored'}]}}}
    data = json.dumps({
        'test_branches': ['branch'],
        'error_code': error,
        'test_branch_errors': branch_errors,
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


@pytest.mark.parametrize(
    ('hub', 'dataset_id', 'revision'),
    [
        (HubType.MODELSCOPE, utils.MODELSCOPE_TEST_DATASET_ID, utils.MODELSCOPE_TEST_REVISION),
        (HubType.HUGGINGFACE, utils.HF_TEST_DATASET_ID, utils.HF_TEST_REVISION),
    ],
)
def test_complete_official_report_scores_as_resolved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, hub: str, dataset_id: str, revision: str
) -> None:
    from programbench.eval.eval import EvaluationResult, TestResult

    task = TaskConfig(model='mock', eval_type='mock_llm', dataset_hub=hub)
    adapter = get_benchmark('programbench', task)
    sample = adapter.record_to_sample(utils.load_instances()['ajeetdsouza__zoxide.67ca1bc'])
    archive = tmp_path / 'submission.tar.gz'
    archive.touch()
    monkeypatch.setattr(adapter, '_artifact_path', lambda artifact_id: archive)
    grade = AsyncMock(return_value=EvaluationResult(test_results=[TestResult(name='first', status='passed', extra={})]))
    monkeypatch.setattr(programbench_adapter, 'grade_submission', grade)
    artifact_id = '0' * 32
    score = adapter.match_score(artifact_id, artifact_id, '', TaskState('mock', sample))
    assert score.value == {'resolved': 1.0, 'test_pass_rate': 1.0}
    assert grade.await_args.kwargs['test_hub'] == DatasetHub(
        dataset_id, data_source=hub, revision=revision, cache_dir=task.dataset_dir
    )


@pytest.mark.asyncio
async def test_large_grading_bundle_uploads_bounded_parts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(utils, '_UPLOAD_CHUNK_BYTES', 8192)
    root = tmp_path / 'grading'
    root.mkdir()
    contents = b'fixture' * 3000
    (root / 'test.tar.gz').write_bytes(contents)
    parts = []

    async def upload(directory: Path, target: str) -> None:
        assert target == '/tmp/evalscope-programbench/.upload'
        part, = directory.iterdir()
        assert part.name == f'part-{len(parts):06d}'
        data = part.read_bytes()
        assert len(data) <= 8192
        parts.append(data)

    executor = AsyncMock(return_value=SimpleNamespace(returncode=0))
    env = SimpleNamespace(put_dir=upload, exec=executor)
    await utils._upload_grading_inputs(env, root)
    assert len(parts) > 1
    with tarfile.open(fileobj=io.BytesIO(b''.join(parts))) as archive:
        assert archive.extractfile('./test.tar.gz').read() == contents
    executor.assert_awaited_once()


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
    monkeypatch.setattr(DatasetHub, 'download_file', lambda self, path: str(blob))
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
        task=task, instance=instance, artifact=artifact,
        test_hub=DatasetHub(utils.MODELSCOPE_TEST_DATASET_ID, revision=utils.MODELSCOPE_TEST_REVISION),
        grader_template='ready-grader', grader_python='python3', timeout=60,
        sandbox_timeout=None,
    )
    assert result.score == 1
    assert executor.await_args_list[1].args[0][-1] == 'example.org/acr:converted'
    assert executor.await_args_list[2].args[0][:2] == ['docker', 'tag']
    assert executor.await_args_list[3].kwargs['env']['DOCKER_DEFAULT_PLATFORM'] == 'linux/amd64'
    sandbox.close.assert_awaited_once()

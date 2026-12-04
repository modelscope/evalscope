import asyncio
import io
import random
import subprocess
import tarfile
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from evalscope.api.evaluator import TaskState
from evalscope.api.metric import MetricUnavailableError
from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.nl2repobench import grader, nl2repobench_adapter, utils
from evalscope.utils.doc_utils.readme_generator import generate_readme_from_dict


def test_load_and_score(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    row = {
        'instance_id': utils.INSTANCE,
        'upstream_revision': utils.UPSTREAM_REVISION,
        'expected_test_count': utils.EXPECTED_TESTS,
        'grading_image_digest': utils.IMAGE_DIGEST,
    }
    monkeypatch.setattr(
        nl2repobench_adapter.DatasetHub, 'load', lambda *args, **kwargs: nullcontext([{'instance_id': 'other'}, row])
    )
    adapter = get_benchmark('nl2repobench')
    dataset, _ = adapter.load()
    sample, = dataset['default']
    assert sample.metadata == {'instance_id': 'aiofiles'}
    assert [tool.name for tool in sample.tools] == ['bash']

    artifact = tmp_path / 'submission.tar.gz'
    artifact.touch()
    monkeypatch.setattr(adapter, '_artifact', lambda _: artifact)
    grade = AsyncMock(return_value=utils.GradeReport(
        status='graded', passed=utils.EXPECTED_TESTS - 1, failed=1, skipped=0, collection_errors=1
    ))
    monkeypatch.setattr(nl2repobench_adapter, 'grade_submission', grade)
    identifier = '0' * 32
    task_state = TaskState('mock', sample)
    score = adapter.match_score(identifier, identifier, '', task_state)
    assert score.value == {'test_pass_rate': (utils.EXPECTED_TESTS - 1) / utils.EXPECTED_TESTS, 'resolved': 0.0}
    assert score.metadata['failed'] == 1 and score.metadata['collection_errors'] == 1

    grade.return_value = utils.GradeReport(status='submission_timeout', passed=0, failed=0, skipped=0, collection_errors=0)
    timed_out = adapter.match_score(identifier, identifier, '', task_state)
    assert timed_out.value == {'test_pass_rate': 0.0, 'resolved': 0.0}
    assert timed_out.metadata['status'] == 'submission_timeout'

    grade.side_effect = RuntimeError('grading sandbox unavailable')
    with pytest.raises(MetricUnavailableError, match='grading sandbox unavailable'):
        adapter.match_score(identifier, identifier, '', task_state)


def test_grader_keeps_hidden_tests_and_counts_outer_report(tmp_path: Path) -> None:
    submission = tmp_path / 'submission.tar.gz'
    with tarfile.open(submission, 'w:gz') as archive:
        for name in (
            './src/aiofiles/__init__.py', './tests/test_project.py', 'src/aiofiles/../../outside',
            './src/aiofiles/__pycache__/__init__.cpython-311.pyc', './src/aiofiles/module.pyc',
        ):
            item = tarfile.TarInfo(name)
            item.size = 1
            archive.addfile(item, io.BytesIO(b'\n'))

    workspace = tmp_path / 'workspace'
    assert grader.stage_source(submission, workspace)
    assert not (workspace / 'tests').exists()
    assert not (workspace / 'outside').exists()
    assert list((workspace / 'src/aiofiles').iterdir()) == [workspace / 'src/aiofiles/__init__.py']

    report = tmp_path / 'report.xml'
    report.write_text('''<testsuites><testsuite>
      <testcase classname="test_project" name="ok"><system-out>7 passed</system-out></testcase>
      <testcase classname="test_project" name="bad"/>
      <testcase classname="test_project" name="bad"><error/></testcase>
      <testcase classname="test_project" name="skip"><skipped/></testcase>
      <testcase classname="" name="tests.test_os"><error message="collection failure"/></testcase>
    </testsuite></testsuites>''')
    assert grader.count_tests(report) == {'passed': 1, 'failed': 1, 'skipped': 1, 'collection_errors': 1}


def test_grader_scores_pytest_timeout_as_submission_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / 'tests').mkdir()
    monkeypatch.setattr(grader, '_WORKSPACE', tmp_path)
    monkeypatch.setattr(grader, 'stage_source', lambda archive, workspace: True)

    def run(command: list[str], *, timeout: int, user: str, pass_fds: tuple[int, ...], **kwargs: object) -> None:
        assert timeout == 5
        assert user == 'nonroot'
        assert command[-1] == f'--junitxml=/proc/self/fd/{pass_fds[0]}'
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(grader.subprocess, 'run', run)
    assert grader.grade(tmp_path / 'submission.tar.gz', 5) == {
        'status': 'submission_timeout', 'passed': 0, 'failed': 0, 'skipped': 0, 'collection_errors': 0,
    }


@pytest.mark.parametrize('has_source', [True, False])
def test_collect_workspace_only_archives_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, has_source: bool
) -> None:
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    package = workspace / grader.PACKAGE_PATH
    if has_source:
        package.mkdir(parents=True)
        (package / '__init__.py').write_text('# source package\n')
        (package / 'stale.pyc').write_bytes(b'cached bytecode')
    (workspace / 'large-cache').write_bytes(random.Random(0).randbytes(utils.SUBMISSION_LIMIT + 1))
    monkeypatch.setenv('COPYFILE_DISABLE', '1')  # Match the Linux sandbox archive on macOS.
    monkeypatch.setattr(nl2repobench_adapter, '_WORKSPACE', str(workspace))
    monkeypatch.setattr(nl2repobench_adapter, '_SUBMISSION', str(tmp_path / 'submission.tar.gz'))

    class LocalWorkspace:
        async def exec(self, command: list[str], *, cwd: str, timeout: float) -> subprocess.CompletedProcess:
            return subprocess.run(command, cwd=cwd, timeout=timeout, capture_output=True, check=True)

        async def read_file(self, path: str, *, max_bytes: int) -> bytes:
            blob = Path(path).read_bytes()
            assert len(blob) <= max_bytes
            return blob

    adapter = get_benchmark('nl2repobench')
    monkeypatch.setattr(adapter, '_artifact', lambda identifier: tmp_path / f'{identifier}.tar.gz')
    identifier = asyncio.run(adapter._collect_workspace(LocalWorkspace()))
    with tarfile.open(adapter._artifact(identifier), 'r:gz') as archive:
        sources = [member.name for member in archive if member.isfile()]
    assert sources == (['src/aiofiles/__init__.py'] if has_source else [])


def test_usage_documents_required_sandbox_and_grader() -> None:
    adapter = get_benchmark('nl2repobench')
    readme = generate_readme_from_dict('nl2repobench', {'description': adapter._benchmark_meta.description})
    assert readme.count('\n## Usage\n') == 1
    assert '--sandbox \'{"enabled":true,"engine":"e2b"}\'' in readme
    assert "sandbox={'enabled': True, 'engine': 'e2b'}" in readme
    assert readme.count('e2b-with-docker') == 2

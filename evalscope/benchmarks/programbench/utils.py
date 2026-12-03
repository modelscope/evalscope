"""Stage official tests and execute the pinned evaluator on a cloud sandbox."""

import asyncio
import shutil
import tarfile
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from evalscope.agent.environments.enclave import EnclaveAgentEnvironment
from evalscope.api.dataset import download_dataset_file
from evalscope.api.sandbox import task_sandbox_env_kwargs
from evalscope.api.sandbox.e2b import resolve_e2b_docker_image
from evalscope.constants import HubType

if TYPE_CHECKING:
    from programbench.eval.eval import EvaluationResult

    from evalscope.config import TaskConfig

PROGRAMBENCH_VERSION = '1.2.5'
IMAGE_TAG = 'task_cleanroom_v6'
TEST_DATASET_ID = 'programbench/ProgramBench-Tests'
DATASET_REVISION = '5954a1957b5e0d770ec2c5523506abd212806315'
_FIXTURE_ID = 'testorg__calculator.abc1234'
_GRADING_DIR = '/tmp/evalscope-programbench'
_UPLOAD_CHUNK_BYTES = 8 * 1024 * 1024
_REPORT_LIMIT = 128 * 1024 * 1024
_SUBMISSION_ERRORS = frozenset({'compile_failed', 'copy_executable_failed'})


@lru_cache(maxsize=1)
def load_instances() -> dict[str, dict[str, Any]]:
    """Read the official package metadata without including its synthetic fixture."""
    from programbench.utils.load_data import load_all_instances

    if version('programbench') != PROGRAMBENCH_VERSION:
        raise ValueError(f'ProgramBench requires programbench=={PROGRAMBENCH_VERSION}.')
    return {r['instance_id']: r for r in load_all_instances() if r['instance_id'] != _FIXTURE_ID}


def task_image(instance: dict[str, Any]) -> str:
    """Use a canonical registry reference so the sandbox manager reuses existing templates."""
    return f'docker.io/{instance["image_name"]}:{IMAGE_TAG}'


def _stage_inputs(
    root: Path,
    artifact: Path,
    instance_id: str,
    branches: list[str],
    dataset_id: str,
    cache_dir: str,
) -> None:
    submission_dir = root / 'submissions' / instance_id
    submission_dir.mkdir(parents=True)
    shutil.copyfile(artifact, submission_dir / 'submission.tar.gz')
    tests_dir = root / 'blobs' / instance_id / 'tests'
    tests_dir.mkdir(parents=True)
    for branch in branches:
        path = download_dataset_file(
            dataset_id,
            f'{instance_id}/tests/{branch}.tar.gz',
            data_source=HubType.HUGGINGFACE,
            revision=DATASET_REVISION,
            cache_dir=cache_dir,
        )
        shutil.copyfile(path, tests_dir / f'{branch}.tar.gz')


def parse_grading_report(data: bytes, instance: dict[str, Any]) -> 'EvaluationResult':
    """Apply the evaluator's official test filtering and reject incomplete infrastructure results."""
    from programbench.eval.eval import EvaluationResult
    from programbench.utils.load_data import get_active_branches, get_ignored_tests

    result = EvaluationResult.model_validate_json(data).without_ignored(get_ignored_tests(instance))
    if result.error_code in _SUBMISSION_ERRORS:
        return result
    if result.error_code:
        raise RuntimeError(f'The official evaluator reported {result.error_code}.')
    expected = set(get_active_branches(instance))
    if set(result.test_branches) != expected or result.test_branch_errors or result.n_system_errors or not len(result):
        raise RuntimeError('The official evaluator did not complete all active test branches.')
    return result


async def _upload_grading_inputs(env: EnclaveAgentEnvironment, root: Path) -> None:
    if sum(path.stat().st_size for path in root.rglob('*') if path.is_file()) <= _UPLOAD_CHUNK_BYTES:
        await env.put_dir(root, _GRADING_DIR)
        return

    # Some E2B-compatible endpoints reject a large filesystem upload in a single request.
    with TemporaryFile() as inputs, TemporaryDirectory(prefix='evalscope-programbench-upload-') as directory:

        def pack_inputs() -> None:
            with tarfile.open(fileobj=inputs, mode='w') as archive:
                archive.add(root, arcname='.')
            inputs.seek(0)

        await asyncio.to_thread(pack_inputs)
        part_dir = Path(directory)
        for index, data in enumerate(iter(lambda: inputs.read(_UPLOAD_CHUNK_BYTES), b'')):
            part = part_dir / f'part-{index:06d}'
            part.write_bytes(data)
            await env.put_dir(part_dir, f'{_GRADING_DIR}/.upload')
            part.unlink()

    extracted = await env.exec(
        ['bash', '-o', 'pipefail', '-c', 'cat .upload/part-* | tar -xf - && rm -r -- .upload'],
        cwd=_GRADING_DIR,
        timeout=300,
    )
    if extracted.returncode:
        raise RuntimeError('The grading sandbox could not assemble the uploaded inputs.')


async def grade_submission(
    *,
    task: 'TaskConfig',
    instance: dict[str, Any],
    artifact: Path,
    dataset_id: str,
    cache_dir: str,
    grader_template: str,
    grader_python: str,
    timeout: int,
    sandbox_timeout: int | None,
) -> 'EvaluationResult':
    """Run one official evaluation in a fresh grader and retrieve its JSON result."""
    from programbench.utils.load_data import get_active_branches

    instance_id = instance['instance_id']
    branches = get_active_branches(instance)
    image = task_image(instance)
    options = task_sandbox_env_kwargs(task)
    source = resolve_e2b_docker_image(image, options['manager_config'])
    with TemporaryDirectory(prefix='evalscope-programbench-') as directory:
        root = Path(directory)
        await asyncio.to_thread(_stage_inputs, root, artifact, instance_id, branches, dataset_id, cache_dir)
        env = EnclaveAgentEnvironment(
            **options,
            sandbox_config={
                'template': grader_template,
                'working_dir': '/tmp',
                'user': 'root',
                'allow_internet_access': True,
                'sandbox_timeout': sandbox_timeout or timeout + 600,
            },
        )
        try:
            await env.prepare()
            arch = await env.exec(['docker', 'info', '--format', '{{.Architecture}}'], timeout=30)
            if arch.returncode != 0 or arch.stdout.strip() not in {'x86_64', 'amd64'}:
                raise RuntimeError('The grader template requires a running x86-64 Docker daemon.')
            await _upload_grading_inputs(env, root)
            pulled = await env.exec(['docker', 'pull', '--platform', 'linux/amd64', source], timeout=timeout)
            if pulled.returncode:
                raise RuntimeError(f'The grading sandbox could not pull {source!r}.')
            if source != image:
                tagged = await env.exec(['docker', 'tag', source, image], timeout=30)
                if tagged.returncode:
                    raise RuntimeError('The grading sandbox could not tag the migrated image for the evaluator.')
            evaluator = (
                'from importlib.metadata import version; '
                f'assert version("programbench") == {PROGRAMBENCH_VERSION!r}; '
                'from programbench.cli.main import app; app()'
            )
            result = await env.exec(
                [grader_python, '-c', evaluator, 'eval', 'submissions', '--docker-cpus', '2', '--image-tag', IMAGE_TAG],
                cwd=_GRADING_DIR,
                timeout=timeout,
                env={
                    'PROGRAMBENCH_BLOB_DIR': f'{_GRADING_DIR}/blobs',
                    'DOCKER_DEFAULT_PLATFORM': 'linux/amd64',
                    'PROGRAMBENCH_DOCKER_ORG': 'programbench',
                },
            )
            if result.returncode != 0:
                tail = (result.stderr or result.stdout).strip()[-500:]
                raise RuntimeError(f'The official grading command failed (exit {result.returncode}): {tail}')
            report = f'{_GRADING_DIR}/submissions/{instance_id}/{instance_id}.eval.json'
            data = await env.read_file(report, max_bytes=_REPORT_LIMIT)
            report_path = artifact.with_suffix('').with_suffix('.eval.json')
            staged_report = report_path.with_suffix(f'.{uuid4().hex}.tmp')
            try:
                staged_report.write_bytes(data)
                staged_report.replace(report_path)
            finally:
                staged_report.unlink(missing_ok=True)
            return parse_grading_report(data, instance)
        finally:
            await env.close()

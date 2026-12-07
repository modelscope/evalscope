"""Load the published task through its pinned source and drive its remote grader."""

import io
import shutil
import tarfile
from functools import lru_cache
from hashlib import sha256
from pathlib import Path, PurePosixPath
from shlex import join, quote
from tempfile import TemporaryDirectory
from threading import Lock
from typing import TYPE_CHECKING, Literal
from urllib.error import URLError
from urllib.request import urlopen

from pydantic import BaseModel, ConfigDict, NonNegativeInt

from evalscope.agent.environments.enclave import EnclaveAgentEnvironment
from evalscope.api.sandbox import task_sandbox_env_kwargs

if TYPE_CHECKING:
    from evalscope.config import TaskConfig

DATASET = 'evalscope/NL2RepoBench-Index'
DATASET_REVISION = 'baa9dcd0c6b6bce38f8cafdd6f29879422891fdf'
UPSTREAM_REVISION = '781a1da1ee41fb8edb0bed22f586d69111610edf'
_GRADING_DIR = '/tmp/evalscope-nl2repobench-grader'
_SPEC_LIMIT = 128 * 1024
_ARCHIVE_LIMIT = 8 * 1024 * 1024
_ARCHIVE_LOCK = Lock()
SUBMISSION_LIMIT = 4 * 1024 * 1024
_GRADER_COMMAND_OVERHEAD = 60
_BASE_GRADING_IMAGE = 'evalscope-nl2repobench-base:local'
_GRADER_IMAGE = 'evalscope-nl2repobench-grader:local'


class RepoTask(BaseModel):
    """Pinned grading and source layout for a supported repository."""

    model_config = ConfigDict(frozen=True)

    package: PurePosixPath
    test_target: str
    expected_tests: int
    image_digest: str
    image_id: str
    spec_digest: str
    writable_resources: str | None = None


TASKS = {
    'aiofiles': RepoTask(
        package=PurePosixPath('src/aiofiles'),
        test_target='tests',
        expected_tests=211,
        image_digest='sha256:c2c5990b82801b434d40d0be1fb21ae8b914a2336ff2486ebc7ea622924e4e7a',
        image_id='sha256:af186ff787b294d510edf521a9463d5a9da149c418b6fd03429166b581961a02',
        spec_digest='2b5671ee2dde81f977c03cf7894494a5f7d68241979ab8c39b0ed570938c55d0',
        writable_resources='/workspace/tests/resources',
    ),
    'justext': RepoTask(
        package=PurePosixPath('justext'),
        test_target='tests',
        expected_tests=61,
        image_digest='sha256:8f5f01415624b39a05c64ea288f714f8be74ea4d58c2e0149dc02b148da67082',
        image_id='sha256:1be7cc12eaa4866fdf22af25ed7b168a98f74d490ac1f2d67c8dc7c25442dd52',
        spec_digest='2d0d4c0e0d212d02b41ddbf2229c2cad6caea9ffb06a17a42be97fc378b57d89',
    ),
    'python-slugify': RepoTask(
        package=PurePosixPath('slugify'),
        test_target='test.py',
        expected_tests=82,
        image_digest='sha256:a5124fec018d540e2201a687ee16d5748be5ac9c38981cb7a9e746b0dc76a83c',
        image_id='sha256:71ae12f798ad74ab2ab3e53c49b8342801d1216cdad891d6b1afc1d9036cd17b',
        spec_digest='eb9e3d6e25679c8620c56e3de8634d18bcaf8b7a3ce6e5c1ed27083aaaefaab1',
    ),
}


class GradeReport(BaseModel):
    """Result from the pytest driver in the grading container."""

    status: Literal['graded', 'submission_timeout']
    passed: NonNegativeInt
    failed: NonNegativeInt
    skipped: NonNegativeInt
    collection_errors: NonNegativeInt


@lru_cache(maxsize=1)
def _load_upstream_archive() -> bytes:
    url = f'https://codeload.github.com/multimodal-art-projection/NL2RepoBench/tar.gz/{UPSTREAM_REVISION}'
    with urlopen(url, timeout=25) as response:
        archive = response.read(_ARCHIVE_LIMIT + 1)
    if len(archive) > _ARCHIVE_LIMIT:
        raise ValueError('The pinned NL2RepoBench source archive exceeds the size limit.')
    return archive


@lru_cache(maxsize=len(TASKS))
def load_specification(instance_id: str) -> bytes:
    """Fetch the unmodified task specification from the pinned upstream revision."""
    instance = TASKS[instance_id]
    repository = 'multimodal-art-projection/NL2RepoBench'
    path = f'test_files/{instance_id}/start.md'
    try:
        with urlopen(
            f'https://raw.githubusercontent.com/{repository}/{UPSTREAM_REVISION}/{path}', timeout=12
        ) as source:
            content = source.read(_SPEC_LIMIT + 1)
    except (URLError, TimeoutError):
        with _ARCHIVE_LOCK:
            archive = _load_upstream_archive()
        with tarfile.open(fileobj=io.BytesIO(archive), mode='r:gz') as source:
            member = source.getmember(f'NL2RepoBench-{UPSTREAM_REVISION}/{path}')
            if not member.isfile() or member.size > _SPEC_LIMIT:
                raise ValueError('The pinned archive contains an invalid task specification.')
            with source.extractfile(member) as spec:
                content = spec.read(_SPEC_LIMIT + 1)
    if len(content) > _SPEC_LIMIT or sha256(content).hexdigest() != instance.spec_digest:
        raise ValueError('NL2RepoBench task specification does not match its pinned digest.')
    return content


async def grade_submission(
    task: 'TaskConfig', instance_id: str, artifact: Path, template: str, timeout: int
) -> GradeReport:
    """Run the grading image on a separate x86-64 E2B sandbox."""
    instance = TASKS[instance_id]
    image = f'ghcr.io/multimodal-art-projection/nl2repobench/{instance_id}@{instance.image_digest}'
    exclude = f'-path {quote(instance.writable_resources)} -prune -o ' if instance.writable_resources else ''
    dockerfile = (
        f'FROM {_BASE_GRADING_IMAGE}\n'
        'USER root\n'
        f'RUN find /workspace {exclude}-exec chown root:root {{}} + -exec chmod go-w {{}} +\n'
    )
    env = EnclaveAgentEnvironment(
        **task_sandbox_env_kwargs(task),
        sandbox_config={
            'sandbox_timeout': timeout * 2 + _GRADER_COMMAND_OVERHEAD * 2 + 120,
            **(task.sandbox.default_config if task.sandbox is not None else {}),
            'template': template,
            'working_dir': '/tmp',
            'user': 'root',
            'allow_internet_access': True,
        },
    )
    try:
        await env.prepare()
        docker = await env.exec(['docker', 'info', '--format', '{{.Architecture}}'], timeout=30)
        if docker.returncode or docker.stdout.strip() not in {'x86_64', 'amd64'}:
            raise RuntimeError('The grading template requires a running x86-64 Docker daemon.')
        cached = await env.exec(['docker', 'image', 'inspect', '--format', '{{.Id}}', instance.image_id], timeout=20)
        if cached.returncode or cached.stdout.strip() != instance.image_id:
            pulled = await env.exec(['docker', 'pull', '--platform', 'linux/amd64', image], timeout=timeout)
            if pulled.returncode:
                detail = (pulled.stderr or pulled.stdout).strip()[-500:]
                raise RuntimeError(f'The grading template could not pull the pinned image: {detail}')
        tagged = await env.exec(['docker', 'image', 'tag', instance.image_id, _BASE_GRADING_IMAGE], timeout=20)
        if tagged.returncode:
            raise RuntimeError('The pinned image ID is unavailable in the grading template.')
        built = await env.exec(
            ['docker', 'build', '--network', 'none', '--tag', _GRADER_IMAGE, '-'],
            input=dockerfile,
            timeout=_GRADER_COMMAND_OVERHEAD,
        )
        if built.returncode:
            detail = (built.stderr or built.stdout).strip()[-500:]
            raise RuntimeError(f'The grading template could not protect the hidden test files: {detail}')
        with TemporaryDirectory(prefix='evalscope-nl2repobench-') as directory:
            root = Path(directory)
            shutil.copyfile(artifact, root / 'submission.tar.gz')
            shutil.copyfile(Path(__file__).with_name('grader.py'), root / 'grader.py')
            await env.put_dir(root, _GRADING_DIR)
        report_path = f'{_GRADING_DIR}/report.json'
        command = [
            'docker',
            'run',
            '--rm',
            '--network',
            'none',
            '--cap-drop',
            'ALL',
            '--cap-add',
            'SETUID',
            '--cap-add',
            'SETGID',
            '--cap-add',
            'KILL',
            '--security-opt',
            'no-new-privileges',
            '-v',
            f'{_GRADING_DIR}:/inputs:ro',
            _GRADER_IMAGE,
            'python',
            '/inputs/grader.py',
            '/inputs/submission.tar.gz',
            str(instance.package),
            instance.test_target,
            str(timeout),
        ]
        result = await env.exec(
            ['bash', '-c', f'{join(command)} > {report_path}'], timeout=timeout + _GRADER_COMMAND_OVERHEAD
        )
        if result.returncode:
            raise RuntimeError(f'The NL2RepoBench grader failed (exit {result.returncode}): {result.stderr[-700:]}')
        report = GradeReport.model_validate_json(await env.read_file(report_path, max_bytes=4096))
        if report.passed > instance.expected_tests:
            raise ValueError('The grader reported more passes than expected tests.')
        return report
    finally:
        await env.close()

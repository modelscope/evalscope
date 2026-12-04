"""Load the published task through its pinned source and drive its remote grader."""

import shutil
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from shlex import join
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal
from urllib.request import urlopen

from pydantic import BaseModel, NonNegativeInt

from evalscope.agent.environments.enclave import EnclaveAgentEnvironment
from evalscope.api.sandbox import task_sandbox_env_kwargs

if TYPE_CHECKING:
    from evalscope.config import TaskConfig

INSTANCE = 'aiofiles'
EXPECTED_TESTS = 211
DATASET = 'evalscope/NL2RepoBench-Index'
DATASET_REVISION = 'baa9dcd0c6b6bce38f8cafdd6f29879422891fdf'
UPSTREAM_REVISION = '781a1da1ee41fb8edb0bed22f586d69111610edf'
IMAGE_DIGEST = 'sha256:c2c5990b82801b434d40d0be1fb21ae8b914a2336ff2486ebc7ea622924e4e7a'
GRADING_IMAGE = f'ghcr.io/multimodal-art-projection/nl2repobench/{INSTANCE}@{IMAGE_DIGEST}'
GRADING_IMAGE_ID = 'sha256:af186ff787b294d510edf521a9463d5a9da149c418b6fd03429166b581961a02'
_SPEC_DIGEST = '2b5671ee2dde81f977c03cf7894494a5f7d68241979ab8c39b0ed570938c55d0'
_GRADING_DIR = '/tmp/evalscope-nl2repobench-grader'
_SPEC_LIMIT = 128 * 1024
SUBMISSION_LIMIT = 4 * 1024 * 1024
_GRADER_COMMAND_OVERHEAD = 60
_BASE_GRADING_IMAGE = 'evalscope-nl2repobench-base:local'
_GRADER_IMAGE = 'evalscope-nl2repobench-grader:local'
_GRADER_DOCKERFILE = f"""FROM {_BASE_GRADING_IMAGE}
USER root
RUN chown root:root /workspace /workspace/pyproject.toml && chmod go-w /workspace /workspace/pyproject.toml && \\
    find /workspace/tests -path /workspace/tests/resources -prune -o \\
        -exec chown root:root {{}} + -exec chmod go-w {{}} +
"""


class GradeReport(BaseModel):
    """Result from the pytest driver in the grading container."""

    status: Literal['graded', 'missing_source', 'submission_timeout']
    passed: NonNegativeInt
    failed: NonNegativeInt
    skipped: NonNegativeInt
    collection_errors: NonNegativeInt


@lru_cache(maxsize=1)
def load_specification() -> bytes:
    """Fetch the unmodified task specification from the pinned upstream revision."""
    url = (
        'https://raw.githubusercontent.com/multimodal-art-projection/NL2RepoBench/'
        f'{UPSTREAM_REVISION}/test_files/{INSTANCE}/start.md'
    )
    with urlopen(url, timeout=30) as response:
        content = response.read(_SPEC_LIMIT + 1)
    if len(content) > _SPEC_LIMIT or sha256(content).hexdigest() != _SPEC_DIGEST:
        raise ValueError('NL2RepoBench task specification does not match its pinned digest.')
    return content


async def grade_submission(task: 'TaskConfig', artifact: Path, template: str, timeout: int) -> GradeReport:
    """Run the grading image on a separate x86-64 E2B sandbox."""
    env = EnclaveAgentEnvironment(
        **task_sandbox_env_kwargs(task),
        sandbox_config={
            'template': template,
            'working_dir': '/tmp',
            'user': 'root',
            'allow_internet_access': True,
            'sandbox_timeout': timeout * 2 + _GRADER_COMMAND_OVERHEAD * 2 + 120,
        },
    )
    try:
        await env.prepare()
        docker = await env.exec(['docker', 'info', '--format', '{{.Architecture}}'], timeout=30)
        if docker.returncode or docker.stdout.strip() not in {'x86_64', 'amd64'}:
            raise RuntimeError('The grading template requires a running x86-64 Docker daemon.')
        cached = await env.exec(['docker', 'image', 'inspect', '--format', '{{.Id}}', GRADING_IMAGE_ID], timeout=20)
        if cached.returncode or cached.stdout.strip() != GRADING_IMAGE_ID:
            pulled = await env.exec(['docker', 'pull', '--platform', 'linux/amd64', GRADING_IMAGE], timeout=timeout)
            if pulled.returncode:
                detail = (pulled.stderr or pulled.stdout).strip()[-500:]
                raise RuntimeError(f'The grading template could not pull the pinned image: {detail}')
        tagged = await env.exec(['docker', 'image', 'tag', GRADING_IMAGE_ID, _BASE_GRADING_IMAGE], timeout=20)
        if tagged.returncode:
            raise RuntimeError('The pinned image ID is unavailable in the grading template.')
        built = await env.exec(
            ['docker', 'build', '--network', 'none', '--tag', _GRADER_IMAGE, '-'],
            input=_GRADER_DOCKERFILE,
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
            str(timeout),
        ]
        result = await env.exec(
            ['bash', '-c', f'{join(command)} > {report_path}'], timeout=timeout + _GRADER_COMMAND_OVERHEAD
        )
        if result.returncode:
            raise RuntimeError(f'The NL2RepoBench grader failed (exit {result.returncode}): {result.stderr[-700:]}')
        report = GradeReport.model_validate_json(await env.read_file(report_path, max_bytes=4096))
        if report.passed > EXPECTED_TESTS:
            raise ValueError('The grader reported more passes than expected tests.')
        return report
    finally:
        await env.close()

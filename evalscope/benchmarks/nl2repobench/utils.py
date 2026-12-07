"""Load the published task through its pinned source and drive its remote grader."""

import asyncio
import io
import json
import shutil
import tarfile
from functools import lru_cache
from hashlib import sha256
from pathlib import Path, PurePosixPath
from shlex import join, quote
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING, Literal
from urllib.error import URLError
from urllib.request import urlopen

from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveInt

from evalscope.agent.environments.enclave import EnclaveAgentEnvironment
from evalscope.api.sandbox import task_sandbox_env_kwargs

if TYPE_CHECKING:
    from evalscope.config import TaskConfig

DATASET = 'evalscope/NL2RepoBench-Index'
DATASET_REVISION = 'baa9dcd0c6b6bce38f8cafdd6f29879422891fdf'
UPSTREAM_REVISION = '781a1da1ee41fb8edb0bed22f586d69111610edf'
_GRADING_DIR = '/tmp/evalscope-nl2repobench-grader'
_SPEC_LIMIT = 512 * 1024
_ARCHIVE_LIMIT = 8 * 1024 * 1024
_ARCHIVE_LOCK = Lock()
SUBMISSION_LIMIT = 32 * 1024 * 1024
_GRADER_COMMAND_OVERHEAD = 60
_GRADER_IMAGE = 'evalscope-nl2repobench-grader:local'


class RepoTask(BaseModel):
    """Pinned image and official test configuration for one repository."""

    model_config = ConfigDict(frozen=True)

    expected_tests: PositiveInt
    image_digest: str
    spec_digest: str
    test_files: list[str]
    commands: list[str]
    upstream_name: str | None = None
    import_names: list[str] = []
    required_image_files: list[PurePosixPath] = []
    offline_wheels: list[str] = []
    grading_assets: dict[str, str] = {}
    grading_setup: list[str] = []
    grading_env: dict[str, str] = {}
    desktop: bool = False
    writable_resources: tuple[PurePosixPath, ...] = ()
    writable_directories: tuple[PurePosixPath, ...] = ()


# Generated from test_files/ at UPSTREAM_REVISION and the pinned ModelScope image index.
TASKS = {
    name: RepoTask.model_validate(record)
    for name, record in json.loads(Path(__file__).with_name('tasks.json').read_text()).items()
}


_OFFLINE_WHEELS = json.loads(Path(__file__).with_name('offline_wheels.json').read_text())


class GradeReport(BaseModel):
    """Result from the pytest driver in the grading container."""

    status: Literal['graded', 'empty_submission', 'submission_timeout']
    passed: NonNegativeInt
    failed: NonNegativeInt
    skipped: NonNegativeInt
    collection_errors: NonNegativeInt
    setup_failures: NonNegativeInt = 0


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
    path = f'test_files/{instance.upstream_name or instance_id}/start.md'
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


async def _stage_assets(env: EnclaveAgentEnvironment, instance: RepoTask, timeout: int) -> None:
    files = dict(instance.grading_assets)
    for requirement in instance.offline_wheels:
        source = _OFFLINE_WHEELS[requirement]
        files[source.split('#', 1)[0].rsplit('/', 1)[-1]] = source
    if not files:
        return

    destination = PurePosixPath(_GRADING_DIR) / 'assets'
    commands = [join(['mkdir', '-p', str(destination)])]
    for name, source in files.items():
        url, digest = source.split('#sha256=')
        target = str(destination / name)
        commands.append(
            join(
                ['curl', '--proto', '=https', '-fsSL', '--retry', '2', '--max-filesize', '600000000', '-o', target, url]
            )
        )
        checksum = join(['printf', '%s  %s\\n', digest, target])
        commands.append(f'{checksum} | sha256sum --check --strict')
    result = await env.exec(['bash', '-ec', '\n'.join(commands)], timeout=timeout)
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()[-500:]
        raise RuntimeError(f'Could not fetch and verify the pinned NL2RepoBench grading assets: {detail}')


async def _run_grader(env: EnclaveAgentEnvironment, command: list[str], timeout: int) -> bytes:
    report_path = f'{_GRADING_DIR}/report.json'
    stderr_path = f'{_GRADING_DIR}/stderr.log'
    status_path = f'{_GRADING_DIR}/exit-status'
    pending_status = f'{status_path}.tmp'
    job = (
        f'{join(command)} > {quote(report_path)} 2> {quote(stderr_path)}; '
        f'printf "%s\\n" "$?" > {quote(pending_status)} && mv {quote(pending_status)} {quote(status_path)}'
    )
    launch = f'rm -f {quote(status_path)} && ({join(["nohup", "bash", "-c", job])} </dev/null >/dev/null 2>&1 &)'
    started = await env.exec(['bash', '-c', launch], timeout=20)
    if started.returncode:
        raise RuntimeError(f'Could not start the NL2RepoBench grader: {started.stderr[-700:]}')

    # The exit marker is published after the container has closed its report.
    deadline = monotonic() + timeout + _GRADER_COMMAND_OVERHEAD
    while (remaining := deadline - monotonic()) > 0:
        status = await env.exec(
            ['bash', '-c', f'if test -f {quote(status_path)}; then cat {quote(status_path)}; fi'],
            timeout=min(15, remaining),
        )
        if not status.returncode and status.stdout.strip():
            exit_code = int(status.stdout)
            if exit_code:
                error = await env.exec(['tail', '-c', '700', stderr_path], timeout=15)
                raise RuntimeError(f'The NL2RepoBench grader failed (exit {exit_code}): {error.stdout}')
            return await env.read_file(report_path, max_bytes=4096)
        if (remaining := deadline - monotonic()) > 0:
            await asyncio.sleep(min(5, remaining))
    raise RuntimeError('The grading sandbox did not return the NL2RepoBench exit status in time.')


async def grade_submission(
    task: 'TaskConfig', instance_id: str, artifact: Path, template: str, timeout: int
) -> GradeReport:
    """Run the grading image on a separate x86-64 E2B sandbox."""
    instance = TASKS[instance_id]
    image = f'ghcr.io/multimodal-art-projection/nl2repobench/{instance_id}@{instance.image_digest}'
    workspace = PurePosixPath('/workspace')
    protection = [
        "find /workspace -type f -name '*-pytest-*.pyc' -delete",
        r'find /workspace \( ! -uid 0 -o ! -gid 0 \) -exec chown -h root:root {} +',
        'find /workspace ! -type l -perm /022 -exec chmod go-w {} +',
        'chmod 1777 /workspace',
    ]
    for resource in instance.writable_resources:
        path = workspace / resource
        target = quote(str(path))
        parent = quote(str(path.parent))
        protection.append(
            f'if [ -e {target} ] && [ ! -L {target} ]; then '
            f'chown -R 1000:1000 {target} && chmod -R u+w {target} && '
            f'if [ -f {target} ]; then chmod o+wt {parent}; fi; fi'
        )
    for directory in instance.writable_directories:
        target = quote(str(workspace / directory))
        protection.append(f'test -d {target} && test ! -L {target} && chmod o+wt {target}')
    dockerfile = f'FROM {image}\nUSER root\nRUN {" && ".join(protection)}\n'
    env = EnclaveAgentEnvironment(
        **task_sandbox_env_kwargs(task),
        sandbox_config={
            'sandbox_timeout': timeout * 3 + _GRADER_COMMAND_OVERHEAD * 2 + 120,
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
        cached = await env.exec(['docker', 'image', 'inspect', '--format', '{{.Architecture}}', image], timeout=20)
        if cached.returncode or cached.stdout.strip() != 'amd64':
            pulled = await env.exec(['docker', 'pull', '--platform', 'linux/amd64', image], timeout=timeout)
            if pulled.returncode:
                detail = (pulled.stderr or pulled.stdout).strip()[-500:]
                raise RuntimeError(f'The grading template could not pull the pinned image: {detail}')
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
            (root / 'task.json').write_text(instance.model_dump_json(), encoding='utf-8')
            await env.put_dir(root, _GRADING_DIR)
        await _stage_assets(env, instance, timeout)
        command = [
            'docker',
            'run',
            '--rm',
            '--network',
            'none',
            '--cap-drop',
            'ALL',
            '--cap-add',
            'CHOWN',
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
            '/inputs/task.json',
            instance_id,
            str(timeout),
        ]
        report = GradeReport.model_validate_json(await _run_grader(env, command, timeout))
        if report.passed > instance.expected_tests:
            raise ValueError('The grader reported more passes than expected tests.')
        return report
    finally:
        await env.close()

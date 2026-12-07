"""Run the upstream task commands inside the pinned NL2RepoBench image."""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import site
import subprocess
import sys
import tarfile
from collections.abc import Generator
from importlib.machinery import ModuleSpec, PathFinder
from pathlib import Path, PurePosixPath
from shlex import split
from tempfile import TemporaryFile
from time import monotonic
from traceback import walk_tb
from typing import Any, BinaryIO
from xml.etree import ElementTree

_WORKSPACE = Path('/workspace')
_PYTEST_UID = 1000
_SUBMISSION_CONFTEST_EXIT = 40
_MAX_SOURCE_BYTES = 256 * 1024 * 1024
_MAX_REPORT_BYTES = 16 * 1024 * 1024
_OUTCOMES = ('passed', 'failed', 'skipped', 'collection_errors')
_SUMMARY = re.compile(rb'^=+ (.*?) in \d+(?:\.\d+)?s =+\r?$', re.MULTILINE)
# Match the upstream workspace overlay, which keeps the image's packaging configuration.
_PACKAGING_FILES = frozenset(
    {
        'setup.py',
        'pyproject.toml',
        'setup.cfg',
        'requirements.txt',
        'requirements-dev.txt',
        'requirements-test.txt',
        'tox.ini',
        'pytest.ini',
        'poetry.lock',
        'Pipfile',
        'Pipfile.lock',
        'environment.yml',
        'conda-env.yaml',
        'manifest.in',
        'MANIFEST.in',
    }
)


def stage_source(archive: Path, workspace: Path, test_files: list[str], *, uid: int | None = None) -> None:
    """Overlay ordinary submission files without replacing hidden tests or packaging configuration."""
    workspace = workspace.resolve()
    protected = {PurePosixPath(path) for path in test_files}
    copied = 0
    staged_paths: set[Path] = set()
    source_directories: set[Path] = set()
    with tarfile.open(archive, 'r:gz') as submission:
        for member in submission:
            path = PurePosixPath(member.name)
            if (
                not member.isfile()
                or path.is_absolute()
                or '..' in path.parts
                or path in protected
                or protected.intersection(path.parents)
                or path.name in _PACKAGING_FILES
                or path.name in {'start.md', 'conftest.py', 'test.py'}
                or path.match('test_*.py')
                or path.match('*_test.py')
                or path.suffix in {'.pyc', '.pyo'}
                or set(path.parts).intersection({'.git', '.venv', '__pycache__', '.pytest_cache'})
            ):
                continue
            target = workspace / path
            if target.resolve() != target or target.is_dir():
                raise ValueError(f'Submission path conflicts with the grading image: {path}')
            copied += member.size
            if copied > _MAX_SOURCE_BYTES:
                raise ValueError('The expanded submission exceeds the source size limit.')
            new_parents = [parent for parent in target.parents if not parent.exists()]
            target.parent.mkdir(parents=True, exist_ok=True)
            with submission.extractfile(member) as source, target.open('wb') as output:
                shutil.copyfileobj(source, output)
            staged_paths.update([*new_parents, target])
            source_directories.update(parent for parent in target.parents if workspace in parent.parents)
    if uid is not None:
        # Editable installs need to write metadata under the source directory. Sticky existing
        # directories retain ownership of their original image files, including any hidden tests.
        for directory in source_directories - staged_paths:
            directory.chmod(directory.stat().st_mode | 0o1022)
        for entry in staged_paths:
            os.chown(entry, uid, uid)


def count_tests(report: Path | BinaryIO) -> dict[str, int]:
    """Count pytest outcomes, including separately reported setup and teardown errors."""
    outcomes = dict.fromkeys(_OUTCOMES, 0)
    root = ElementTree.parse(report).getroot()
    for case in root.findall('./testsuite/testcase'):
        error = case.find('error')
        if error is not None and error.get('message') == 'collection failure':
            outcomes['collection_errors'] += 1
        elif case.find('failure') is not None or error is not None:
            outcomes['failed'] += 1
        elif case.find('skipped') is not None:
            outcomes['skipped'] += 1
        else:
            outcomes['passed'] += 1
    return outcomes


def _verified_counts(result: subprocess.CompletedProcess[bytes]) -> dict[str, int]:
    if result.returncode == _SUBMISSION_CONFTEST_EXIT:
        return {**dict.fromkeys(_OUTCOMES, 0), 'collection_errors': 1}
    if result.returncode not in (0, 1, 2) or not 0 < len(result.stdout) <= _MAX_REPORT_BYTES:
        detail = result.stderr[-900:].decode(errors='replace').strip()
        raise RuntimeError(f'Pytest could not return test results (exit {result.returncode}): {detail}')
    summaries = _SUMMARY.findall(result.stderr)
    if not summaries:
        raise RuntimeError('Pytest did not print an outcome summary.')
    terminal_counts = {
        label.rstrip(b's') if label == b'errors' else label: int(value)
        for value, label in re.findall(rb'(\d+) (passed|failed|skipped|xfailed|xpassed|errors?)\b', summaries[-1])
    }
    outcomes = count_tests(io.BytesIO(result.stdout))
    xpassed = terminal_counts.get(b'xpassed', 0)
    xfailed = terminal_counts.get(b'xfailed', 0)
    if (
        not sum(outcomes.values())
        or outcomes['passed'] != terminal_counts.get(b'passed', 0) + xpassed
        or outcomes['skipped'] != terminal_counts.get(b'skipped', 0) + xfailed
        or outcomes['failed'] + outcomes['collection_errors']
        != terminal_counts.get(b'failed', 0) + terminal_counts.get(b'error', 0)
        or (result.returncode == 0) != (not (outcomes['failed'] or outcomes['collection_errors']))
    ):
        raise RuntimeError('Pytest report, terminal counts and exit status disagree.')
    # The upstream score credits pytest's passed outcome only.
    outcomes['passed'] -= xpassed
    outcomes['skipped'] += xpassed
    return outcomes


def _installed_project_modules(instance_id: str) -> str:
    """Use distribution metadata when available, including on older grading images."""
    try:
        from importlib import metadata
    except ImportError:
        try:
            import importlib_metadata as metadata
        except ImportError:
            return ''
    try:
        return metadata.distribution(instance_id).read_text('top_level.txt') or ''
    except metadata.PackageNotFoundError:
        return ''


class _SubmittedProject:
    """Prevent imports of the target project from falling back to its installed reference."""

    def __init__(self, instance_id: str) -> None:
        names = (instance_id, re.sub(r'^python-|-master$', '', instance_id))
        self.names = {name.replace('-', '_') for name in names}
        top_level = _installed_project_modules(instance_id)
        self.names.update(name for name in top_level.splitlines() if name.isidentifier())

    def find_spec(self, fullname: str, path: object = None, target: object = None) -> ModuleSpec | None:
        if fullname not in self.names:
            return None
        roots = [entry for entry in sys.path if Path(entry) == _WORKSPACE or _WORKSPACE in Path(entry).parents]
        spec = PathFinder.find_spec(fullname, roots)
        if spec is not None and spec.origin and Path(spec.origin).stat().st_uid == _PYTEST_UID:
            return spec
        if spec is not None and spec.origin is None and spec.submodule_search_locations:
            return spec
        # Some images cannot build an editable install offline. A complete src-layout package
        # still has an unambiguous import from the submitted tree.
        source = PathFinder.find_spec(fullname, [str(_WORKSPACE / 'src')])
        if source is not None and source.origin and Path(source.origin).stat().st_uid == _PYTEST_UID:
            return source
        raise ModuleNotFoundError(f'No submitted package named {fullname!r}', name=fullname)


def _run_pytest(instance_id: str, args: list[str]) -> int:
    if sys.stdin.buffer.read(1) != b'\n':
        raise RuntimeError('The grading supervisor did not start pytest.')
    site.addsitedir(site.getusersitepackages())
    import pytest
    from _pytest.config import ConftestImportFailure

    sys.stdout = sys.stderr
    sys.path.insert(0, str(_WORKSPACE))
    project = _SubmittedProject(instance_id)
    sys.meta_path.insert(0, project)

    class CollectionOutcome:
        submission_error = False

        @pytest.hookimpl(hookwrapper=True, tryfirst=True)
        def pytest_load_initial_conftests(self) -> Generator[None, Any, None]:
            outcome = yield
            if outcome.excinfo and isinstance(outcome.excinfo[1], ConftestImportFailure):
                self.submission_error = _is_submission_failure(outcome.excinfo[1].cause, project.names)

    observer = CollectionOutcome()
    result = pytest.main([*args, '--color=no', '--junitxml=/dev/stdout'], plugins=[observer])
    # Initial conftest failures exit before the JUnit reporter can start.
    if result == pytest.ExitCode.USAGE_ERROR and observer.submission_error:
        return _SUBMISSION_CONFTEST_EXIT
    return result


def _is_submission_failure(error: BaseException, project_names: set[str]) -> bool:
    if isinstance(error, ImportError) and error.name and error.name.partition('.')[0] in project_names:
        return True
    paths = [Path(frame.f_code.co_filename) for frame, _ in walk_tb(error.__traceback__)]
    if isinstance(error, SyntaxError) and error.filename:
        paths.append(Path(error.filename))
    return any(_WORKSPACE in path.parents and path.is_file() and path.stat().st_uid == _PYTEST_UID for path in paths)


def _pytest_command(command: str, instance_id: str) -> list[str]:
    arguments = split(command)
    if arguments[:3] == ['python', '-m', 'pytest']:
        prefix, args = [], arguments[3:]
    else:
        index = arguments.index('pytest')
        prefix, args = arguments[:index], arguments[index + 1 :]
    return [*prefix, sys.executable, '-IB', __file__, '--pytest', instance_id, *args]


def _drop_privileges() -> None:
    """Run as the grading user on Python versions without Popen's user and group options."""
    os.setgroups([])
    os.setgid(_PYTEST_UID)
    os.setuid(_PYTEST_UID)


def grade(archive: Path, task: dict, instance_id: str, timeout: int) -> dict[str, int | str]:
    """Apply upstream setup commands, then count the outcomes of the hidden pytest run."""
    stage_source(archive, _WORKSPACE, task['test_files'], uid=_PYTEST_UID)
    commands = task['commands']
    deadline = monotonic() + timeout
    environment = dict(
        os.environ,
        HOME='/tmp',
        PYTHONPATH=str(_WORKSPACE),
        PIP_DISABLE_PIP_VERSION_CHECK='1',
        # pip assigns this value to build_isolation, a store_false option.
        PIP_NO_BUILD_ISOLATION='0',
        PIP_NO_INDEX='1',
    )
    identity = (
        {'user': _PYTEST_UID, 'group': _PYTEST_UID, 'extra_groups': ()}
        if sys.version_info >= (3, 9)
        else {'preexec_fn': _drop_privileges}
    )
    timed_out = {'status': 'submission_timeout', **dict.fromkeys(_OUTCOMES, 0)}
    setup_failures = 0
    dependency_error = ''
    for command in commands[:-1]:
        with TemporaryFile() as setup_log:
            try:
                setup = subprocess.run(
                    ['bash', '-c', command],
                    cwd=_WORKSPACE,
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=setup_log,
                    stderr=subprocess.STDOUT,
                    timeout=max(0, deadline - monotonic()),
                    **identity,
                )
            except subprocess.TimeoutExpired:
                return timed_out
            if setup.returncode:
                setup_failures += 1
                setup_log.seek(max(0, setup_log.tell() - 4096))
                detail = setup_log.read().decode(errors='replace')
                dependency_error = next(
                    (line.strip() for line in detail.splitlines() if 'No matching distribution found' in line),
                    dependency_error,
                )

    command = _pytest_command(commands[-1], instance_id)
    with subprocess.Popen(
        command,
        cwd=_WORKSPACE,
        env=environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **identity,
    ) as process:
        # The worker can reopen its anonymous stdout pipe after dropping privileges.
        os.fchmod(process.stdout.fileno(), 0o622)
        try:
            report, terminal = process.communicate(b'\n', timeout=max(0, deadline - monotonic()))
        except subprocess.TimeoutExpired:
            process.kill()
            return timed_out
        result = subprocess.CompletedProcess(command, process.returncode, report, terminal)
    outcomes = _verified_counts(result)
    if dependency_error and outcomes['collection_errors'] and b'ModuleNotFoundError: No module named' in terminal:
        raise RuntimeError(f'The grading image is missing an offline setup dependency: {dependency_error}')
    return {'status': 'graded', 'setup_failures': setup_failures, **outcomes}


if __name__ == '__main__':
    if sys.argv[1] == '--pytest':
        raise SystemExit(_run_pytest(sys.argv[2], sys.argv[3:]))
    configuration = json.loads(Path(sys.argv[2]).read_text())
    print(json.dumps(grade(Path(sys.argv[1]), configuration, sys.argv[3], int(sys.argv[4]))))

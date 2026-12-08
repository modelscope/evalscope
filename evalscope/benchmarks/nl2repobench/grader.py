"""Run the upstream task commands inside the pinned NL2RepoBench image."""

from __future__ import annotations

import json
import os
import pwd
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
from tempfile import TemporaryDirectory, TemporaryFile
from threading import enumerate as active_threads
from time import monotonic, sleep
from traceback import format_exc, walk_tb
from typing import Any

_WORKSPACE = Path('/workspace')
_ASSETS = Path('/inputs/assets')
_DEPENDENCIES = Path('/opt/evalscope-nl2repo-deps')
_PYTEST_UID = 1000
_SUBMISSION_IMPORT_EXIT = 40
_MAX_SOURCE_BYTES = 256 * 1024 * 1024
_MAX_REPORT_BYTES = 1024
_OUTCOMES = ('passed', 'failed', 'skipped', 'collection_errors')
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


def stage_source(archive: Path, workspace: Path, test_files: list[str], *, uid: int | None = None) -> bool:
    """Overlay submission files and report whether any were accepted."""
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
    return bool(staged_paths)


def _verified_counts(result: subprocess.CompletedProcess[bytes]) -> dict[str, int]:
    if result.returncode == _SUBMISSION_IMPORT_EXIT:
        return {**dict.fromkeys(_OUTCOMES, 0), 'collection_errors': 1}
    if result.returncode not in (0, 1, 2) or not 0 < len(result.stdout) <= _MAX_REPORT_BYTES:
        detail = result.stderr[-900:].decode(errors='replace').strip()
        raise RuntimeError(f'Pytest could not return test results (exit {result.returncode}): {detail}')
    outcomes = json.loads(result.stdout)
    if (
        not isinstance(outcomes, dict)
        or outcomes.keys() != set(_OUTCOMES)
        or any(type(value) is not int or value < 0 for value in outcomes.values())
        or not sum(outcomes.values())
        or (result.returncode == 0) != (not (outcomes['failed'] or outcomes['collection_errors']))
    ):
        raise RuntimeError('Pytest outcome counts disagree with the exit status.')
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

    def __init__(self, instance_id: str, import_names: list[str]) -> None:
        names = (instance_id, re.sub(r'^python-|-master$', '', instance_id), *import_names)
        self.names = {name.replace('-', '_') for name in names}
        top_level = _installed_project_modules(instance_id)
        # Editable installs can list the image's test suite as a top-level package.
        self.names.update(
            name for name in top_level.splitlines() if name.isidentifier() and name not in {'test', 'tests'}
        )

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


def _focus_desktop() -> None:
    image_site = os.environ.get('NL2REPO_IMAGE_USER_SITE')
    if image_site:
        site.addsitedir(image_site)
    from Xlib import X, display

    connection = display.Display()
    try:
        root = connection.screen().root
        for _ in range(100):
            for window in root.query_tree().children:
                if window.get_wm_class() and window.get_attributes().map_state == X.IsViewable:
                    # The ANSI US keyboard has no extra ISO key next to left Shift.
                    connection.change_keyboard_mapping(94, [(0,) * 4])
                    window.set_input_focus(X.RevertToParent, X.CurrentTime)
                    connection.sync()
                    if connection.get_input_focus().focus == window:
                        return
            sleep(0.03)
        raise RuntimeError('The virtual desktop could not focus its terminal.')
    finally:
        connection.close()


def _run_desktop(args: list[str]) -> int:
    with TemporaryDirectory(prefix='nl2repobench-desktop-') as directory:
        root = Path(directory)
        command = [
            'xterm',
            '-fa',
            'DejaVu Sans Mono',
            '-geometry',
            '130x40+0+0',
            '-e',
            sys.executable,
            '-IB',
            __file__,
            '--terminal-pytest',
            directory,
            *args,
        ]
        with subprocess.Popen(command, env=dict(os.environ, XDG_SESSION_TYPE='x11'), stdout=sys.stderr) as process:
            _focus_desktop()
            (root / 'ready').touch()
            if process.wait():
                raise RuntimeError('The virtual desktop terminal failed to start.')
        if (root / 'error').is_file():
            raise RuntimeError((root / 'error').read_text()[-900:])
        report = root / 'report'
        if report.is_file():
            with report.open('rb') as stream:
                sys.stdout.buffer.write(stream.read(_MAX_REPORT_BYTES + 1))
        return int((root / 'exit').read_text())


def _run_pytest(
    instance_id: str, args: list[str], import_names: list[str] | None = None, terminal: Path | None = None
) -> int:
    site.addsitedir(site.getusersitepackages())
    image_site = os.environ.get('NL2REPO_IMAGE_USER_SITE')
    if image_site:
        site.addsitedir(image_site)
    if _DEPENDENCIES.is_dir():
        site.addsitedir(str(_DEPENDENCIES))
    if terminal is not None:
        # Enable Xlib's real locks before keyboard-test threads share a display connection.
        from Xlib import threaded

    import pytest
    from _pytest.config import ConftestImportFailure

    if terminal is None:
        report_output = os.fdopen(os.dup(sys.stdout.fileno()), 'w')
        sys.stdout = sys.stderr
        os.dup2(sys.stderr.fileno(), 1)
    else:
        import readline  # Enable normal cursor and line editing for terminal input.

        for _ in range(200):
            if (terminal / 'ready').is_file():
                break
            sleep(0.025)
        else:
            raise RuntimeError('The virtual desktop did not focus its terminal.')
        args = [*args, '-s']
        report_output = (terminal / 'report').open('w')
    sys.path.insert(0, str(_WORKSPACE))
    project = _SubmittedProject(instance_id, import_names or [])
    sys.meta_path.insert(0, project)

    class TestOutcomes:
        submission_error = False
        requires_terminal = False

        def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
            if report.failed:
                counts['failed'] += 1
            elif report.skipped or hasattr(report, 'wasxfail'):
                counts['skipped'] += 1
            elif report.when == 'call':
                counts['passed'] += 1

        def pytest_collectreport(self, report: pytest.CollectReport) -> None:
            if report.failed:
                counts['collection_errors'] += 1
            elif report.skipped:
                counts['skipped'] += 1

        def pytest_exception_interact(self, call: pytest.CallInfo[Any]) -> None:
            error = call.excinfo.value
            if (
                isinstance(error, OSError)
                and str(error).startswith('pytest: reading from stdin while output is captured')
                and not _is_submission_failure(error, project.names)
            ):
                self.requires_terminal = True

        @pytest.hookimpl(hookwrapper=True, tryfirst=True)
        def pytest_load_initial_conftests(self) -> Generator[None, Any, None]:
            outcome = yield
            if outcome.excinfo:
                error = outcome.excinfo[1]
                if isinstance(error, ConftestImportFailure):
                    error = error.cause
                self.submission_error = _is_submission_failure(error, project.names)

    class DesktopOutcomes(TestOutcomes):
        @pytest.hookimpl(hookwrapper=True)
        def pytest_runtest_protocol(self) -> Generator[None, Any, None]:
            before = set(active_threads())
            yield
            # The terminal can receive input before the originating GUI thread finishes.
            deadline = monotonic() + 2
            for thread in set(active_threads()) - before:
                thread.join(timeout=max(0, deadline - monotonic()))

    counts = dict.fromkeys(_OUTCOMES, 0)
    observer = TestOutcomes() if terminal is None else DesktopOutcomes()
    with report_output:
        try:
            result = pytest.main(
                [*args, '--color=no', '-o', 'cache_dir=/tmp/evalscope-nl2repo-pytest-cache'],
                plugins=[observer],
            )
        except ImportError as error:
            errors = (error, error.__cause__, error.__context__)
            if observer.submission_error or any(
                item and _is_submission_failure(item, project.names) for item in errors
            ):
                return _SUBMISSION_IMPORT_EXIT
            raise
        if result == pytest.ExitCode.USAGE_ERROR and observer.submission_error:
            return _SUBMISSION_IMPORT_EXIT
        if observer.requires_terminal:
            raise RuntimeError('An upstream test requires interactive stdin in the grading environment.')
        print(json.dumps(counts), file=report_output)
        return result


def _is_submission_failure(error: BaseException, project_names: set[str]) -> bool:
    if isinstance(error, ImportError) and error.name and error.name.partition('.')[0] in project_names:
        return True
    paths = [Path(frame.f_code.co_filename) for frame, _ in walk_tb(error.__traceback__)]
    if isinstance(error, SyntaxError) and error.filename:
        paths.append(Path(error.filename))
    return any(_WORKSPACE in path.parents and path.is_file() and path.stat().st_uid == _PYTEST_UID for path in paths)


def _pytest_command(
    command: str, instance_id: str, import_names: list[str] | None = None, *, desktop: bool = False
) -> list[str]:
    arguments = split(command)
    if arguments[:3] == ['python', '-m', 'pytest']:
        prefix, args = [], arguments[3:]
    else:
        index = arguments.index('pytest')
        prefix, args = arguments[:index], arguments[index + 1 :]
    mode = '--desktop' if desktop else '--pytest'
    return [*prefix, sys.executable, '-IB', __file__, mode, instance_id, json.dumps(import_names or []), *args]


def _drop_privileges() -> None:
    """Run as the grading user on Python versions without Popen's user and group options."""
    os.setgroups([])
    os.setgid(_PYTEST_UID)
    os.setuid(_PYTEST_UID)


def _image_user_site() -> Path | None:
    try:
        home = Path(pwd.getpwuid(_PYTEST_UID).pw_dir)
    except KeyError:
        return None
    relative_site = Path(site.getusersitepackages()).relative_to(site.getuserbase())
    return home / '.local' / relative_site


def _install_dependencies() -> bool:
    wheels = sorted(_ASSETS.glob('*.whl'))
    if not wheels:
        return False
    result = subprocess.run(
        [
            sys.executable,
            '-Im',
            'pip',
            '--isolated',
            'install',
            '--no-index',
            '--no-deps',
            '--target',
            str(_DEPENDENCIES),
            *map(str, wheels),
        ],
        cwd='/tmp',
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=60,
    )
    if result.returncode:
        raise RuntimeError(f'Could not install the pinned offline dependencies: {result.stdout[-500:].decode()}')
    return True


def _prepare_image(commands: list[str]) -> None:
    if not commands:
        return
    with TemporaryDirectory(prefix='nl2repobench-assets-') as work:
        result = subprocess.run(
            ['bash', '-eu', '-c', '\n'.join(commands)],
            cwd=work,
            env=dict(os.environ, LC_ALL='C'),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=90,
        )
    if result.returncode:
        raise RuntimeError(f'Could not prepare the pinned grading assets: {result.stdout[-650:].decode()}')


def grade(archive: Path, task: dict, instance_id: str, timeout: int) -> dict[str, int | str]:
    """Apply upstream setup commands, then count the outcomes of the hidden pytest run."""
    _prepare_image(task.get('grading_setup', []))
    missing = [path for path in task.get('required_image_files', []) if not (_WORKSPACE / path).is_file()]
    if missing:
        raise RuntimeError(f'The pinned grading image is missing required upstream test files: {", ".join(missing)}')
    has_dependencies = _install_dependencies() if task.get('offline_wheels') else False
    has_submission = stage_source(archive, _WORKSPACE, task['test_files'], uid=_PYTEST_UID)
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
    image_site = _image_user_site()
    if image_site:
        environment['NL2REPO_IMAGE_USER_SITE'] = str(image_site)
        environment['PYTHONPATH'] += os.pathsep + str(image_site)
    if has_dependencies:
        environment['PIP_FIND_LINKS'] = str(_ASSETS)
        environment['PYTHONPATH'] += os.pathsep + str(_DEPENDENCIES)
    environment.update(task.get('grading_env', {}))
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

    command = _pytest_command(commands[-1], instance_id, task.get('import_names'), desktop=task.get('desktop', False))
    with subprocess.Popen(
        command,
        cwd=_WORKSPACE,
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **identity,
    ) as process:
        try:
            report, terminal = process.communicate(timeout=max(0, deadline - monotonic()))
        except subprocess.TimeoutExpired:
            process.kill()
            return timed_out
        result = subprocess.CompletedProcess(command, process.returncode, report, terminal)
    outcomes = _verified_counts(result)
    if dependency_error and outcomes['collection_errors'] and b'ModuleNotFoundError: No module named' in terminal:
        raise RuntimeError(f'The grading image is missing an offline setup dependency: {dependency_error}')
    if not has_submission:
        return {'status': 'empty_submission', 'setup_failures': setup_failures, **outcomes, 'passed': 0}
    return {'status': 'graded', 'setup_failures': setup_failures, **outcomes}


if __name__ == '__main__':
    if sys.argv[1] == '--desktop':
        raise SystemExit(_run_desktop(sys.argv[2:]))
    if sys.argv[1] == '--terminal-pytest':
        terminal = Path(sys.argv[2])
        try:
            code = _run_pytest(sys.argv[3], sys.argv[5:], json.loads(sys.argv[4]), terminal)
            (terminal / 'exit').write_text(str(int(code)))
        except Exception:
            (terminal / 'error').write_text(format_exc())
        raise SystemExit(0)
    if sys.argv[1] == '--pytest':
        raise SystemExit(_run_pytest(sys.argv[2], sys.argv[4:], json.loads(sys.argv[3])))
    configuration = json.loads(Path(sys.argv[2]).read_text())
    print(json.dumps(grade(Path(sys.argv[1]), configuration, sys.argv[3], int(sys.argv[4]))))

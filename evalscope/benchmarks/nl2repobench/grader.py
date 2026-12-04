"""Score a source submission inside its pinned NL2RepoBench task image."""

import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from importlib.machinery import ModuleSpec
from importlib.util import spec_from_file_location
from pathlib import Path, PurePosixPath
from typing import BinaryIO
from xml.etree import ElementTree

_WORKSPACE = Path('/workspace')
_PYTEST_UID = 1000
_MAX_SOURCE_BYTES = 32 * 1024 * 1024
_MAX_REPORT_BYTES = 16 * 1024 * 1024
_OUTCOMES = ('passed', 'failed', 'skipped', 'collection_errors')
_SUMMARY = re.compile(rb'^=+ (.*?) in \d+(?:\.\d+)?s =+\r?$', re.MULTILINE)


def stage_source(archive: Path, workspace: Path, package: PurePosixPath) -> None:
    """Copy only submitted package files, leaving tests and package configuration intact."""
    destination = workspace / package
    if destination.exists() or destination.is_symlink():
        raise RuntimeError('The grading image already contains the target package in its workspace.')

    copied = 0
    with tarfile.open(archive, 'r:gz') as submission:
        for member in submission:
            path = PurePosixPath(member.name)
            if (
                not member.isfile()
                or path.is_absolute()
                or '..' in path.parts
                or package not in path.parents
                or '__pycache__' in path.parts
                or path.suffix in {'.pyc', '.pyo'}
            ):
                continue
            copied += member.size
            if copied > _MAX_SOURCE_BYTES:
                raise ValueError('The expanded submission exceeds the source size limit.')
            target = workspace / path
            target.parent.mkdir(parents=True, exist_ok=True)
            with submission.extractfile(member) as source, target.open('wb') as output:
                shutil.copyfileobj(source, output)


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
    if result.returncode not in (0, 1, 2) or not 0 < len(result.stdout) <= _MAX_REPORT_BYTES:
        detail = result.stderr[-900:].decode(errors='replace').strip()
        raise RuntimeError(f'Pytest could not return test results (exit {result.returncode}): {detail}')
    summaries = _SUMMARY.findall(result.stderr)
    if not summaries:
        raise RuntimeError('Pytest did not print an outcome summary.')
    terminal_counts = {
        label.rstrip(b's') if label == b'errors' else label: int(value)
        for value, label in re.findall(rb'(\d+) (passed|failed|skipped|errors?)\b', summaries[-1])
    }
    outcomes = count_tests(io.BytesIO(result.stdout))
    if (
        not sum(outcomes.values())
        or outcomes['passed'] != terminal_counts.get(b'passed', 0)
        or outcomes['skipped'] != terminal_counts.get(b'skipped', 0)
        or outcomes['failed'] + outcomes['collection_errors']
        != terminal_counts.get(b'failed', 0) + terminal_counts.get(b'error', 0)
        or (result.returncode == 0) != (not (outcomes['failed'] or outcomes['collection_errors']))
    ):
        raise RuntimeError('Pytest report, terminal counts and exit status disagree.')
    return outcomes


class _SubmittedPackage:
    """Resolve the target package from the submission and prevent installed-package fallback."""

    def __init__(self, package: PurePosixPath) -> None:
        self.name = package.name
        self.init = _WORKSPACE / package / '__init__.py'

    def find_spec(self, fullname: str, path: object = None, target: object = None) -> ModuleSpec | None:
        if fullname != self.name:
            return None
        if not self.init.is_file():
            raise ModuleNotFoundError(f'No submitted package named {fullname!r}', name=fullname)
        return spec_from_file_location(fullname, self.init)


def _run_pytest(package: PurePosixPath, test_target: str) -> int:
    if sys.stdin.buffer.read(1) != b'\n':
        raise RuntimeError('The grading supervisor did not start pytest.')
    import pytest

    # Stream JUnit to the parent on stdout and keep pytest's terminal output on stderr.
    sys.stdout = sys.stderr
    sys.path.insert(0, str(_WORKSPACE))
    sys.meta_path.insert(0, _SubmittedPackage(package))
    return pytest.main(['--continue-on-collection-errors', test_target, '--color=no', '--junitxml=/dev/stdout'])


def grade(archive: Path, package: PurePosixPath, test_target: str, timeout: int) -> dict[str, int | str]:
    """Run the image's hidden tests on the submitted package and return its test counts."""
    if not (_WORKSPACE / test_target).exists():
        raise RuntimeError('The grading image is missing the hidden test suite.')
    stage_source(archive, _WORKSPACE, package)
    command = [sys.executable, '-IB', __file__, '--pytest', str(package), test_target]
    with subprocess.Popen(
        command,
        cwd=_WORKSPACE,
        env=dict(os.environ, HOME='/tmp'),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        user=_PYTEST_UID,
        group=_PYTEST_UID,
        extra_groups=(),
    ) as process:
        # The worker can reopen its anonymous stdout pipe after dropping privileges.
        os.fchmod(process.stdout.fileno(), 0o622)
        try:
            report, terminal = process.communicate(b'\n', timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            return {'status': 'submission_timeout', **dict.fromkeys(_OUTCOMES, 0)}
        result = subprocess.CompletedProcess(command, process.returncode, report, terminal)
    return {'status': 'graded', **_verified_counts(result)}


if __name__ == '__main__':
    if sys.argv[1] == '--pytest':
        raise SystemExit(_run_pytest(PurePosixPath(sys.argv[2]), sys.argv[3]))
    print(json.dumps(grade(Path(sys.argv[1]), PurePosixPath(sys.argv[2]), sys.argv[3], int(sys.argv[4]))))

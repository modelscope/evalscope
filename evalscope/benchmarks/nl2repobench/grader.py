"""Score an aiofiles submission inside the pinned NL2RepoBench task image."""

import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory, TemporaryFile
from typing import BinaryIO
from xml.etree import ElementTree

_WORKSPACE = Path('/workspace')
PACKAGE_PATH = PurePosixPath('src/aiofiles')
_MAX_SOURCE_BYTES = 32 * 1024 * 1024
_MAX_REPORT_BYTES = 16 * 1024 * 1024
_OUTCOMES = ('passed', 'failed', 'skipped', 'collection_errors')


def stage_source(archive: Path, workspace: Path) -> bool:
    """Copy only submitted package files, leaving tests and package configuration intact."""
    destination = workspace / PACKAGE_PATH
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
                or PACKAGE_PATH not in path.parents
                or '__pycache__' in path.parts
                or path.suffix in {'.pyc', '.pyo'}
            ):
                continue
            copied += member.size
            if copied > _MAX_SOURCE_BYTES:
                return False
            target = workspace / path
            target.parent.mkdir(parents=True, exist_ok=True)
            with submission.extractfile(member) as source, target.open('wb') as output:
                shutil.copyfileobj(source, output)
    return (destination / '__init__.py').is_file()


def count_tests(report: Path | BinaryIO) -> dict[str, int]:
    """Count distinct test outcomes and collection errors from the outer pytest run."""
    outcomes: dict[tuple[str, str], str] = {}
    root = ElementTree.parse(report).getroot()
    for case in root.findall('./testsuite/testcase'):
        key = (case.attrib['classname'], case.attrib['name'])
        error = case.find('error')
        if error is not None and error.get('message') == 'collection failure':
            outcomes[key] = 'collection_errors'
        elif case.find('failure') is not None or error is not None:
            outcomes[key] = 'failed'
        elif case.find('skipped') is not None:
            outcomes.setdefault(key, 'skipped')
        else:
            outcomes.setdefault(key, 'passed')
    return {state: sum(value == state for value in outcomes.values()) for state in _OUTCOMES}


def grade(archive: Path, timeout: int) -> dict[str, int | str]:
    """Run the image's hidden tests on the submitted package and return its test counts."""
    if not (_WORKSPACE / 'tests').is_dir():
        raise RuntimeError('The grading image is missing the hidden test suite.')
    empty_counts = dict.fromkeys(_OUTCOMES, 0)
    with TemporaryDirectory() as directory, TemporaryFile() as report:
        staging = Path(directory)
        if not stage_source(archive, staging):
            return {'status': 'missing_source', **empty_counts}
        staging.chmod(0o755)
        env = dict(os.environ, PYTHONPATH=str(staging / 'src'), PYTHONDONTWRITEBYTECODE='1')
        # Pytest can write the inherited, unlinked report stream as its own user.
        report_fd = report.fileno()
        os.fchmod(report_fd, 0o622)
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    '-m',
                    'pytest',
                    '--continue-on-collection-errors',
                    'tests',
                    f'--junitxml=/proc/self/fd/{report_fd}',
                ],
                cwd=_WORKSPACE,
                env=env,
                stdout=sys.stderr,
                check=False,
                timeout=timeout,
                user='nonroot',
                group='nonroot',
                extra_groups=(),
                pass_fds=(report_fd,),
            )
        except subprocess.TimeoutExpired:
            return {'status': 'submission_timeout', **empty_counts}
        if result.returncode not in (0, 1, 2) or not 0 < report.seek(0, os.SEEK_END) <= _MAX_REPORT_BYTES:
            raise RuntimeError(f'Pytest could not return test results (exit {result.returncode}).')
        report.seek(0)
        counts = count_tests(report)
    if not sum(counts.values()):
        raise RuntimeError('The pytest report does not contain test outcomes.')
    return {'status': 'graded', **counts}


if __name__ == '__main__':
    print(json.dumps(grade(Path(sys.argv[1]), int(sys.argv[2]))))

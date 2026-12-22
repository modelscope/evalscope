"""Files staged for SWE-bench Pro grading must not depend on the host's newline or encoding."""

import json
from pathlib import Path
from typing import Any

import pytest

from evalscope.api.agent import ExecResult
from evalscope.benchmarks.swe_bench_pro import utils as pro

NON_ASCII = 'naïve 한국어 ✓'
PATCH = f'diff --git a/m.py b/m.py\n--- a/m.py\n+++ b/m.py\n@@ -1 +1 @@\n-x = 1\n+x = "{NON_ASCII}"\n'
METADATA = {
    'instance_id': 'demo',
    'base_commit': 'abc',
    'fail_to_pass': "['test']",
    'pass_to_pass': '[]',
    'test_patch': PATCH,
}


@pytest.fixture(autouse=True)
def windows_text_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Apply the text-mode defaults of a Windows host, so the tests fail on any platform without the fix."""
    original = Path.open

    def windows_open(
        self: Path,
        mode: str = 'r',
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> Any:
        if 'b' not in mode:
            encoding = 'cp1252' if encoding in (None, 'locale') else encoding
            newline = '\r\n' if newline is None and 'r' not in mode else newline
        return original(self, mode, buffering, encoding, errors, newline)

    def read_text(self: Path, encoding: str | None = None, errors: str | None = None) -> str:
        with self.open(encoding=encoding, errors=errors) as file:
            return file.read()

    def write_text(
        self: Path, data: str, encoding: str | None = None, errors: str | None = None, newline: str | None = None
    ) -> int:
        with self.open('w', encoding=encoding, errors=errors, newline=newline) as file:
            return file.write(data)

    monkeypatch.setattr(Path, 'open', windows_open)
    monkeypatch.setattr(Path, 'read_text', read_text)
    monkeypatch.setattr(Path, 'write_text', write_text)


class RecordingEnv:
    """Keep the exact bytes handed to the sandbox."""

    def __init__(self, **kwargs: Any) -> None:
        self.uploads: dict[str, bytes] = {}

    async def prepare(self) -> None:
        pass

    async def put_dir(self, source: str | Path, target: str) -> None:
        self.uploads.update({f'{target}/{p.name}': p.read_bytes() for p in Path(source).iterdir()})

    async def exec(self, command: list[str], **kwargs: Any) -> ExecResult:
        if command[-1].endswith('output.json'):
            tests = [{'name': 'test', 'status': 'PASSED'}, {'name': NON_ASCII, 'status': 'PASSED'}]
            return ExecResult(returncode=0, stdout=json.dumps({'tests': tests}, ensure_ascii=False))
        return ExecResult(returncode=0, stdout=f'{NON_ASCII}\n')

    async def close(self) -> None:
        pass


def test_staged_files_keep_lf_and_utf8(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = RecordingEnv()
    monkeypatch.setattr(pro, 'EnclaveAgentEnvironment', lambda **kwargs: env)
    resources = {
        'run_script': f'# {NON_ASCII}\necho test\n',
        'parser_script': 'print(1)\n',
        'base_dockerfile': 'FROM x\nENV A=1\n',
        'instance_dockerfile': '',
    }

    result = pro.eval_instance(METADATA, PATCH, resources, 'image', task_config=None, log_dir=str(tmp_path))

    assert result['completed'] and result['resolved']
    assert env.uploads['/workspace/patch.diff'] == PATCH.encode('utf-8')
    assert env.uploads['/tests/test_patch.patch'] == PATCH.encode('utf-8')
    assert env.uploads['/workspace/run_script.sh'] == resources['run_script'].encode('utf-8')
    assert not [name for name, content in env.uploads.items() if b'\r' in content]


def test_crlf_inside_a_patch_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = RecordingEnv()
    monkeypatch.setattr(pro, 'EnclaveAgentEnvironment', lambda **kwargs: env)
    patch = 'diff --git a/m.txt b/m.txt\n--- a/m.txt\n+++ b/m.txt\n@@ -1 +1 @@\n-old\r\n+new\r\n'
    resources = dict.fromkeys(('run_script', 'parser_script', 'base_dockerfile', 'instance_dockerfile'), '')

    pro.eval_instance(METADATA, patch, resources, 'image', task_config=None, log_dir=str(tmp_path))

    assert env.uploads['/workspace/patch.diff'] == patch.encode('utf-8')


def test_official_scripts_are_read_as_utf8(tmp_path: Path) -> None:
    # A Windows clone with core.autocrlf enabled checks the scripts out with CRLF.
    content = f'# {NON_ASCII}\r\necho test\r\n'.encode('utf-8')
    for name in (
        'run_scripts/demo/run_script.sh',
        'run_scripts/demo/parser.py',
        'dockerfiles/base_dockerfile/demo/Dockerfile',
        'dockerfiles/instance_dockerfile/demo/Dockerfile',
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    resources = pro.load_instance_resources(str(tmp_path), 'demo')

    assert set(resources.values()) == {f'# {NON_ASCII}\necho test\n'}

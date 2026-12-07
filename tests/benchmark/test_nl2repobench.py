import asyncio
import io
import json
import random
import subprocess
import sys
import tarfile
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from urllib.error import URLError

import pytest

from evalscope.api.evaluator import TaskState
from evalscope.api.evaluator.cache import CacheManager
from evalscope.api.metric import MetricUnavailableError
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.nl2repobench import grader, nl2repobench_adapter, utils
from evalscope.config import TaskConfig
from evalscope.utils.doc_utils.readme_generator import generate_readme_from_dict
from evalscope.utils.io_utils import OutputsStructure


def test_pinned_specification_falls_back_after_download_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    content = b'# example specification\n'
    instance = utils.TASKS['aiofiles'].model_copy(update={'spec_digest': sha256(content).hexdigest()})
    monkeypatch.setitem(utils.TASKS, 'aiofiles', instance)
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode='w:gz') as source:
        member = tarfile.TarInfo(f'NL2RepoBench-{utils.UPSTREAM_REVISION}/test_files/aiofiles/start.md')
        member.size = len(content)
        source.addfile(member, io.BytesIO(content))
    open_url = Mock(side_effect=[URLError('timeout'), io.BytesIO(archive.getvalue()), io.BytesIO(b'wrong specification')])
    monkeypatch.setattr(utils, 'urlopen', open_url)
    try:
        assert utils.load_specification('aiofiles') == content
        assert open_url.call_args.args[0].startswith('https://codeload.github.com/')
        assert open_url.call_args.args[0].endswith(f'/{utils.UPSTREAM_REVISION}')
        utils.load_specification.cache_clear()
        with pytest.raises(ValueError, match='pinned digest'):
            utils.load_specification('aiofiles')
    finally:
        utils.load_specification.cache_clear()
        utils._load_upstream_archive.cache_clear()


@pytest.fixture
def pinned_index(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        {
            'instance_id': name,
            'upstream_revision': utils.UPSTREAM_REVISION,
            'expected_test_count': repo.expected_tests,
            'grading_image_digest': repo.image_digest,
        } for name, repo in reversed(tuple(utils.TASKS.items()))
    ]
    monkeypatch.setattr(
        nl2repobench_adapter.DatasetHub, 'load', lambda *args, **kwargs: nullcontext([{'instance_id': 'other'}, *rows])
    )


def test_load_and_score(pinned_index: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    adapter = get_benchmark('nl2repobench')
    dataset, _ = adapter.load()
    assert len(dataset) == 104
    assert list(dataset.keys()) == list(utils.TASKS)
    assert all(subset[0].metadata['instance_id'] == name for name, subset in dataset.items())
    sample, = dataset['python-slugify']
    expected = utils.TASKS['python-slugify'].expected_tests
    assert 'for python-slugify' in sample.input
    assert [tool.name for tool in sample.tools] == ['bash']

    artifact = tmp_path / 'submission.tar.gz'
    artifact.touch()
    monkeypatch.setattr(adapter, '_artifact', lambda _: artifact)
    grade = AsyncMock(return_value=utils.GradeReport(
        status='graded', passed=expected - 1, failed=1, skipped=0, collection_errors=1
    ))
    monkeypatch.setattr(nl2repobench_adapter, 'grade_submission', grade)
    identifier = '0' * 32
    task_state = TaskState('mock', sample)
    score = adapter.match_score(identifier, identifier, '', task_state)
    assert score.value == {'test_pass_rate': (expected - 1) / expected, 'resolved': 0.0}
    assert grade.call_args.args[1] == 'python-slugify'
    assert score.metadata['failed'] == 1 and score.metadata['collection_errors'] == 1

    grade.return_value = utils.GradeReport(status='submission_timeout', passed=0, failed=0, skipped=0, collection_errors=0)
    timed_out = adapter.match_score(identifier, identifier, '', task_state)
    assert timed_out.value == {'test_pass_rate': 0.0, 'resolved': 0.0}
    assert timed_out.metadata['status'] == 'submission_timeout'

    grade.side_effect = RuntimeError('grading sandbox unavailable')
    with pytest.raises(MetricUnavailableError, match='grading sandbox unavailable'):
        adapter.match_score(identifier, identifier, '', task_state)


@pytest.mark.parametrize('legacy_selector', [False, True])
def test_review_cache_stays_with_selected_repository(
    pinned_index: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, legacy_selector: bool
) -> None:
    monkeypatch.setattr(nl2repobench_adapter.NL2RepoBenchAdapter, '_validate_runtime', Mock())
    full, _ = get_benchmark('nl2repobench', TaskConfig(limit=1, repeats=2)).load()
    cache = CacheManager(OutputsStructure(str(tmp_path)), 'mock-model', 'nl2repobench')
    for name, subset in full.items():
        assert [sample.id for sample in subset] == [0, 1]
        for sample in subset:
            output = ModelOutput.from_content(model='mock-model', content=f'{name}-{sample.id}')
            state = TaskState('mock-model', sample, output=output)
            cache.save_prediction_cache(name, state)
            if name == 'aiofiles':
                cache.save_prediction_cache('default', state)
    cache.close()

    selected_task = 'python-slugify'
    selection = {'extra_params': {'instance_id': selected_task}} if legacy_selector else {'subset_list': [selected_task]}
    config = TaskConfig(limit=1, repeats=2, rerun_review=True, dataset_args={'nl2repobench': selection})
    selected, _ = get_benchmark('nl2repobench', config).load()
    assert list(selected.keys()) == [selected_task]
    restored, remaining = cache.filter_prediction_cache(selected_task, selected[selected_task])
    assert len(remaining) == 0
    assert [state.metadata['instance_id'] for state in restored] == [selected_task] * 2
    assert [state.output.completion for state in restored] == [f'{selected_task}-0', f'{selected_task}-1']


def test_grader_keeps_hidden_tests_and_counts_outer_report(tmp_path: Path) -> None:
    submission = tmp_path / 'submission.tar.gz'
    with tarfile.open(submission, 'w:gz') as archive:
        for name in (
            './src/aiofiles/__init__.py', './tests/test_project.py', './setup.py', 'src/aiofiles/../../outside',
            './src/aiofiles/__pycache__/__init__.cpython-311.pyc', './src/aiofiles/module.pyc',
        ):
            item = tarfile.TarInfo(name)
            item.size = 1
            archive.addfile(item, io.BytesIO(b'\n'))

    workspace = tmp_path / 'workspace'
    grader.stage_source(submission, workspace, utils.TASKS['aiofiles'].test_files)
    assert not (workspace / 'tests').exists()
    assert not (workspace / 'outside').exists()
    assert not (workspace / 'setup.py').exists()
    assert list((workspace / 'src/aiofiles').iterdir()) == [workspace / 'src/aiofiles/__init__.py']

    outcomes = {'passed': 2, 'failed': 1, 'skipped': 1, 'collection_errors': 1}
    result = subprocess.CompletedProcess(['pytest'], 1, stdout=json.dumps(outcomes).encode(), stderr=b'')
    assert grader._verified_counts(result) == outcomes
    result.returncode = 0
    with pytest.raises(RuntimeError, match='disagree'):
        grader._verified_counts(result)


def test_project_import_guard_leaves_hidden_test_package_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(grader, '_installed_project_modules', lambda name: 'icecream\ntests\n')
    project = grader._SubmittedProject('icecream', [])
    assert project.find_spec('tests') is None
    assert project.names == {'icecream'}


def test_grader_refuses_missing_upstream_test(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(grader, '_WORKSPACE', tmp_path)
    task = {'required_image_files': ['test_zdump.py']}
    with pytest.raises(RuntimeError, match='missing required upstream test files: test_zdump.py'):
        grader.grade(tmp_path / 'submission.tar.gz', task, 'pytz', 5)


def test_grading_asset_verification_failure() -> None:
    env = AsyncMock()
    env.exec.return_value = SimpleNamespace(returncode=1, stderr='checksum did not match', stdout='')
    task = utils.TASKS['pytz']
    with pytest.raises(RuntimeError, match='checksum did not match'):
        asyncio.run(utils._stage_assets(env, task, 60))
    assert 'sha256sum --check --strict' in env.exec.call_args.args[0][-1]


@pytest.mark.parametrize('exit_status', ['0\n', '3\n'])
def test_grader_reads_report_after_remote_exit(exit_status: str) -> None:
    env = AsyncMock()
    env.exec.side_effect = [
        SimpleNamespace(returncode=0, stdout='', stderr=''),
        SimpleNamespace(returncode=0, stdout=exit_status),
        SimpleNamespace(stdout='missing test asset'),
    ]
    env.read_file.return_value = b'{"status": "graded"}'
    if int(exit_status):
        with pytest.raises(RuntimeError, match='exit 3.*missing test asset'):
            asyncio.run(utils._run_grader(env, ['docker', 'run'], 10))
        env.read_file.assert_not_awaited()
    else:
        assert asyncio.run(utils._run_grader(env, ['docker', 'run'], 10)) == env.read_file.return_value
        env.read_file.assert_awaited_once()
    assert 'mv ' in env.exec.await_args_list[0].args[0][-1]


@pytest.mark.parametrize(
    ('instance_id', 'prefix', 'target'),
    [
        ('schedule-master', [], 'test_schedule.py'),
        ('math-verify', [], 'tests/test_all.py'),
        ('pyautogui', ['xvfb-run', '-a'], 'tests'),
        ('cerberus', [], 'cerberus/benchmarks/test_overall_performance_2.py'),
    ],
)
def test_pytest_invocations_use_upstream_arguments(instance_id: str, prefix: list[str], target: str) -> None:
    task = utils.TASKS[instance_id]
    command = grader._pytest_command(task.commands[-1], instance_id, desktop=task.desktop)
    assert command[:len(prefix)] == prefix
    assert command[len(prefix) + 3:len(prefix) + 5] == ['--desktop' if task.desktop else '--pytest', instance_id]
    assert target in command


@pytest.mark.parametrize('python_minor', [7, 10])
def test_grader_scores_pytest_timeout_as_submission_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, python_minor: int
) -> None:
    (tmp_path / 'tests').mkdir()
    monkeypatch.setattr(grader, '_WORKSPACE', tmp_path)
    monkeypatch.setattr(grader, 'stage_source', Mock())
    monkeypatch.setattr(grader, 'monotonic', lambda: 0)
    monkeypatch.setattr(grader, 'sys', SimpleNamespace(version_info=(3, python_minor), executable=sys.executable))

    process = Mock()
    process.communicate.side_effect = subprocess.TimeoutExpired('pytest', 5)
    popen = Mock(return_value=nullcontext(process))
    monkeypatch.setattr(grader.subprocess, 'Popen', popen)
    task = {'test_files': ['tests'], 'commands': ['pytest tests']}
    assert grader.grade(tmp_path / 'submission.tar.gz', task, 'aiofiles', 5) == {
        'status': 'submission_timeout', 'passed': 0, 'failed': 0, 'skipped': 0, 'collection_errors': 0,
    }
    if python_minor < 9:
        assert popen.call_args.kwargs['preexec_fn'] is grader._drop_privileges
    else:
        assert popen.call_args.kwargs['user'] == 1000
    assert popen.call_args.kwargs['env']['PIP_NO_BUILD_ISOLATION'] == '0'
    assert popen.call_args.args[0][-1] == 'tests'
    process.communicate.assert_called_once_with(timeout=5)
    process.kill.assert_called_once()


def _test_pytest_worker(workspace: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    script = """
import os
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from evalscope.benchmarks.nl2repobench import grader
os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] = '1'
grader._WORKSPACE = Path.cwd()
raise SystemExit(grader._run_pytest('example-repository', sys.argv[2:], ['submitted_package']))
"""
    source_root = str(Path(grader.__file__).resolve().parents[3])
    return subprocess.run([sys.executable, '-c', script, source_root, *args], cwd=workspace, input=b'\n',
                          capture_output=True)


@pytest.mark.parametrize('module', ['submitted_package', 'unavailable_test_fixture'])
@pytest.mark.parametrize('load_as_plugin', [False, True])
def test_initial_pytest_import_failure_attribution(tmp_path: Path, module: str, load_as_plugin: bool) -> None:
    args = ['-p', module] if load_as_plugin else []
    if not load_as_plugin:
        (tmp_path / 'conftest.py').write_text(f'from {module} import errors\n')
    result = _test_pytest_worker(tmp_path, *args)
    if module == 'submitted_package':
        assert grader._verified_counts(result) == {'passed': 0, 'failed': 0, 'skipped': 0, 'collection_errors': 1}
    else:
        with pytest.raises(RuntimeError, match='unavailable_test_fixture'):
            grader._verified_counts(result)


def test_pytest_worker_counts_quiet_collection_errors_and_xpasses(tmp_path: Path) -> None:
    (tmp_path / 'test_outcomes.py').write_text("""
import pytest

def test_pass():
    pass

@pytest.mark.xfail
def test_xpass():
    pass
""")
    (tmp_path / 'test_bad.py').write_text('raise ValueError("collection error")\n')
    result = _test_pytest_worker(tmp_path, '-qq', '--continue-on-collection-errors')
    assert grader._verified_counts(result) == {'passed': 1, 'failed': 0, 'skipped': 1, 'collection_errors': 1}


def test_pytest_worker_does_not_score_a_test_harness_requiring_stdin(tmp_path: Path) -> None:
    (tmp_path / 'test_outcomes.py').write_text('def test_requires_stdin():\n    input()\n')
    result = _test_pytest_worker(tmp_path)
    with pytest.raises(RuntimeError, match='An upstream test requires interactive stdin'):
        grader._verified_counts(result)


def test_collect_workspace_keeps_repository_layout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    package = workspace / 'src/aiofiles'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('# source package\n')
    (package / 'stale.pyc').write_bytes(b'cached bytecode')
    (workspace / 'module.py').write_text('# project entry point\n')
    (workspace / 'start.md').write_text('task specification')
    (workspace / '.venv').mkdir()
    (workspace / '.venv/large-cache').write_bytes(random.Random(0).randbytes(1024))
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
    assert sorted(sources) == ['./module.py', './src/aiofiles/__init__.py']


def test_inference_applies_native_agent_config(monkeypatch: pytest.MonkeyPatch) -> None:
    defaults = {'sandbox_timeout': 1200, 'env_vars': {'NL2REPO_TEST': 'configured'}}
    config = TaskConfig(
        sandbox={'default_config': defaults},
        agent_config={
            'mode': 'native',
            'kwargs': {'max_tool_calls_per_turn': 1},
            'command_timeout': 45,
            'environment_extra': {'interpreter': ['bash', '-lc'], 'expected_duration': 600},
        },
    )
    adapter = get_benchmark('nl2repobench', config)
    task = utils.TASKS['aiofiles']
    sample = adapter.record_to_sample({
        'instance_id': 'aiofiles',
        'upstream_revision': utils.UPSTREAM_REVISION,
        'expected_test_count': task.expected_tests,
        'grading_image_digest': task.image_digest,
    })
    env = Mock(name='test_environment')
    env.close = AsyncMock()
    create_environment = Mock(return_value=env)
    monkeypatch.setattr(nl2repobench_adapter, 'EnclaveAgentEnvironment', create_environment)
    monkeypatch.setattr(nl2repobench_adapter, 'load_specification', lambda _: b'start.md')
    monkeypatch.setattr(adapter, '_prepare_workspace', AsyncMock())
    run_loop = Mock(side_effect=RuntimeError('observe the agent strategy'))
    monkeypatch.setattr(nl2repobench_adapter, 'run_agent_loop', run_loop)
    with pytest.raises(RuntimeError, match='observe the agent strategy'):
        adapter._on_inference(Mock(), sample)
    assert run_loop.call_args.kwargs['strategy']._max_tool_calls_per_turn == 1
    assert run_loop.call_args.kwargs['all_tools'][0].parameters.properties['timeout'].default == 45
    assert create_environment.call_args.kwargs['sandbox_config'] == {
        **defaults,
        'template': 'base',
        'working_dir': '/tmp',
        'user': 'user',
        'allow_internet_access': False,
    }
    assert create_environment.call_args.kwargs['interpreter'] == ['bash', '-lc']
    assert create_environment.call_args.kwargs['expected_duration'] == 600
    env.close.assert_awaited_once()


@pytest.mark.parametrize('sandbox_timeout', [None, 1200])
def test_grader_applies_task_sandbox_defaults(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sandbox_timeout: int | None
) -> None:
    defaults = {'env_vars': {'NL2REPO_TEST': 'configured'}}
    if sandbox_timeout is not None:
        defaults['sandbox_timeout'] = sandbox_timeout
    config = TaskConfig(sandbox={'default_config': defaults})
    env = Mock(
        prepare=AsyncMock(side_effect=RuntimeError('observe the grader configuration')),
        close=AsyncMock(),
    )
    create_environment = Mock(return_value=env)
    monkeypatch.setattr(utils, 'EnclaveAgentEnvironment', create_environment)

    with pytest.raises(RuntimeError, match='observe the grader configuration'):
        asyncio.run(utils.grade_submission(config, 'aiofiles', tmp_path / 'submission.tar.gz', 'docker-template', 600))

    assert create_environment.call_args.kwargs['sandbox_config'] == {
        'env_vars': defaults['env_vars'],
        'sandbox_timeout': 2040 if sandbox_timeout is None else sandbox_timeout,
        'template': 'docker-template',
        'working_dir': '/tmp',
        'user': 'root',
        'allow_internet_access': True,
    }
    env.close.assert_awaited_once()


@pytest.mark.parametrize(
    ('defaults', 'environment_extra', 'error'),
    [
        ({'memory_mb': 8192, 'cpu_count': 4, 'disk_size_mb': 16384}, {}, 'cpu_count, disk_size_mb, memory_mb'),
        ({'image': 'python:3.11', 'network_enabled': True}, {}, 'image, network_enabled'),
        ({}, {'engine': 'docker', 'sandbox_config': {}}, 'engine, sandbox_config'),
        ({}, {'timeout': 120}, 'agent_config.command_timeout'),
    ],
)
def test_runtime_rejects_unsupported_sandbox_overrides(
    monkeypatch: pytest.MonkeyPatch, defaults: dict, environment_extra: dict, error: str
) -> None:
    config = TaskConfig(
        sandbox={'default_config': defaults},
        agent_config={'mode': 'native', 'environment_extra': environment_extra},
        dataset_args={'nl2repobench': {'extra_params': {'grader_template': 'docker-template'}}},
    )
    adapter = get_benchmark('nl2repobench', config)
    monkeypatch.setattr(nl2repobench_adapter, 'require_e2b_engine', Mock())

    with pytest.raises(ValueError, match=error):
        adapter._validate_runtime()


def test_usage_documents_required_sandbox_and_grader() -> None:
    adapter = get_benchmark('nl2repobench')
    readme = generate_readme_from_dict('nl2repobench', {'description': adapter._benchmark_meta.description})
    assert readme.count('\n## Usage\n') == 1
    assert '--sandbox \'{"enabled":true,"engine":"e2b"}\'' in readme
    assert "sandbox={'enabled': True, 'engine': 'e2b'}" in readme
    assert readme.count('e2b-with-docker') == 2

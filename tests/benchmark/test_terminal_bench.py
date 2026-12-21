import json
import math
import sys
from fnmatch import fnmatch
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel

from evalscope.api.messages.perf_metrics import PerformanceMetrics
from evalscope.api.metric import Score
from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.terminal_bench import terminal_bench_adapter
from evalscope.benchmarks.terminal_bench.terminal_bench_adapter import (
    TerminalBenchScienceV0_1Adapter,
    _phase_timeout_options,
    _TerminalBenchBase,
)
from evalscope.config import TaskConfig
from evalscope.constants import Tags

TRIAL_URI = 'file:///tmp/terminal-bench-trial'


@pytest.fixture
def harbor_dataset(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls = []

    class TaskConfigDouble(BaseModel):
        name: str
        ref: str
        source: str

    class DatasetConfigDouble:

        def __init__(self, **kwargs: Any) -> None:
            self.options = kwargs
            calls.append(kwargs)

        async def get_task_configs(self) -> list[TaskConfigDouble]:
            path = self.options.get('path')
            if path is not None:
                source = 'local'
                tasks = [
                    TaskConfigDouble(
                        name=child.name,
                        ref=f'sha256:local-{child.name}',
                        source=source,
                    ) for child in sorted(Path(path).iterdir()) if child.is_dir()
                ]
            else:
                source = self.options['name']
                revision = self.options.get('ref') or 'latest'
                prefix = source.split('/', 1)[0]
                tasks = [
                    TaskConfigDouble(
                        name=f'{prefix}/{name}',
                        ref=f'sha256:{revision}-{name}',
                        source=source,
                    ) for name in ('cpu-task', 'sidecar-task')
                ]
            patterns = self.options.get('task_names')
            if patterns:
                tasks = [task for task in tasks if any(fnmatch(task.name, pattern) for pattern in patterns)]
                if not tasks:
                    raise ValueError('No tasks matched the filter(s)')
            excluded = self.options.get('exclude_task_names')
            if excluded:
                tasks = [task for task in tasks if not any(fnmatch(task.name, pattern) for pattern in excluded)]
            return tasks

    module = ModuleType('harbor.models.job.config')
    module.DatasetConfig = DatasetConfigDouble
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(terminal_bench_adapter, 'check_import', lambda *args, **kwargs: True)
    monkeypatch.setattr(terminal_bench_adapter, 'version', lambda package: '0.28.0')
    monkeypatch.setattr(terminal_bench_adapter, '_validate_environment_requirements', lambda environment: None)
    return calls


@pytest.fixture
def modelscope_snapshot(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, list[dict[str, Any]]]:
    root = tmp_path / 'snapshot'
    for name in ('cpu-task', 'sidecar-task', 'gpu-task'):
        task_dir = root / 'tasks' / name
        task_dir.mkdir(parents=True)
        (task_dir / 'task.toml').write_text(f'[task]\nname = "terminal-bench/{name}"\n')
    hub_calls: list[dict[str, Any]] = []

    class DatasetHubDouble:

        def __init__(self, **kwargs: Any) -> None:
            hub_calls.append(kwargs)

        def download_snapshot(self) -> str:
            return str(root)

    monkeypatch.setattr(terminal_bench_adapter, 'DatasetHub', DatasetHubDouble)
    return root, hub_calls


@pytest.mark.parametrize(
    ('name', 'source', 'revision', 'max_turns'),
    [
        ('terminal_bench_v4', 'terminal-bench/terminal-bench', '4.0.0', None),
        ('terminal_bench_v2', 'terminal-bench/terminal-bench-2', None, 200),
        ('terminal_bench_v2_1', 'terminal-bench/terminal-bench-2-1', None, 200),
        ('terminal_bench_science_v0_1', 'terminal-bench-science/terminal-bench-science', '0.1.0', None),
    ],
)
def test_terminal_bench_load_preserves_revision_and_task_digests(
    harbor_dataset: list[dict[str, Any]], name: str, source: str, revision: str | None, max_turns: int | None
) -> None:
    adapter = get_benchmark(name, config=TaskConfig(datasets=[name], model='mock', eval_type='mock_llm'))

    dataset = adapter.load_dataset()['test']

    assert harbor_dataset[0]['name'] == source
    assert harbor_dataset[0]['ref'] == revision
    assert len(dataset) == 2
    assert dataset[0].metadata['ref'] == f'sha256:{revision or "latest"}-cpu-task'
    assert dataset[0].metadata['source'] == source
    assert adapter.max_turns == max_turns
    assert adapter.benchmark_meta.tags == [Tags.CODING]
    if name == 'terminal_bench_science_v0_1':
        assert 'exclude_task_names' in harbor_dataset[0]
    else:
        assert 'exclude_task_names' not in harbor_dataset[0]


def test_terminal_bench_v4_task_filter_precedes_limit_and_repeats(
    harbor_dataset: list[dict[str, Any]],
) -> None:
    config = TaskConfig(
        datasets=['terminal_bench_v4'],
        model='mock',
        eval_type='mock_llm',
        dataset_args={'terminal_bench_v4': {'extra_params': {'task_names': ['terminal-bench/sidecar-*']}}},
        limit=1,
        repeats=2,
    )
    adapter = get_benchmark('terminal_bench_v4', config=config)

    dataset = adapter.load_dataset()['test']

    assert harbor_dataset[0]['task_names'] == ['terminal-bench/sidecar-*']
    assert len(dataset) == 2
    assert {sample.metadata['name'] for sample in dataset} == {'terminal-bench/sidecar-task'}
    assert [sample.id for sample in dataset] == [0, 1]
    assert dataset[0].group_id == dataset[1].group_id
    dataset[0].metadata['result'] = {'reward': 1}
    assert 'result' not in dataset[1].metadata


def test_terminal_bench_v4_unmatched_task_filter_fails(harbor_dataset: list[dict[str, Any]]) -> None:
    config = TaskConfig(
        datasets=['terminal_bench_v4'],
        model='mock',
        eval_type='mock_llm',
        dataset_args={'terminal_bench_v4': {'extra_params': {'task_names': ['terminal-bench/misspelled']}}},
    )
    adapter = get_benchmark('terminal_bench_v4', config=config)

    with pytest.raises(ValueError, match='No tasks matched'):
        adapter.load_dataset()


@pytest.mark.parametrize('harbor_version', ['0.13.2', '1.0.0', '1.1.0'])
def test_terminal_bench_v4_rejects_unsupported_harbor_before_dataset_io(
    harbor_dataset: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch, harbor_version: str
) -> None:
    monkeypatch.setattr(terminal_bench_adapter, 'version', lambda package: harbor_version)

    with pytest.raises(ImportError, match=r'Harbor>=0\.14\.0,<1\.0\.0') as error:
        get_benchmark('terminal_bench_v4')

    assert f'found {harbor_version}' in str(error.value)
    assert "pip install --upgrade 'evalscope[terminal_bench]'" in str(error.value)
    assert harbor_dataset == []


@pytest.mark.parametrize('harbor_version', ['0.14.0', '0.24.0'])
def test_terminal_bench_v4_accepts_supported_harbor(
    harbor_dataset: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch, harbor_version: str
) -> None:
    monkeypatch.setattr(terminal_bench_adapter, 'version', lambda package: harbor_version)

    adapter = get_benchmark('terminal_bench_v4')

    assert adapter.name == 'terminal_bench_v4'
    assert harbor_dataset == []


def test_terminal_bench_v4_1_loads_modelscope_snapshot_into_local_dataset(
    harbor_dataset: list[dict[str, Any]], modelscope_snapshot: tuple[Path, list[dict[str, Any]]]
) -> None:
    root, hub_calls = modelscope_snapshot
    adapter = get_benchmark(
        'terminal_bench_v4_1',
        config=TaskConfig(datasets=['terminal_bench_v4_1'], model='mock', eval_type='mock_llm'),
    )

    dataset = adapter.load_dataset()['test']

    assert hub_calls[0]['data_id_or_path'] == 'evalscope/terminal-bench'
    assert hub_calls[0]['revision'] == 'v4.1.0'
    assert harbor_dataset[0]['path'] == root / 'tasks'
    assert len(dataset) == 3
    assert {sample.metadata['name'] for sample in dataset} == {'cpu-task', 'sidecar-task', 'gpu-task'}


def test_terminal_bench_v4_1_excludes_task_names(
    harbor_dataset: list[dict[str, Any]], modelscope_snapshot: tuple[Path, list[dict[str, Any]]]
) -> None:
    config = TaskConfig(
        datasets=['terminal_bench_v4_1'],
        model='mock',
        eval_type='mock_llm',
        dataset_args={'terminal_bench_v4_1': {'extra_params': {'exclude_task_names': ['gpu-*']}}},
    )
    adapter = get_benchmark('terminal_bench_v4_1', config=config)

    dataset = adapter.load_dataset()['test']

    assert harbor_dataset[0]['exclude_task_names'] == ['gpu-*']
    assert {sample.metadata['name'] for sample in dataset} == {'cpu-task', 'sidecar-task'}


def test_terminal_bench_v4_1_requires_tasks_directory(
    harbor_dataset: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    empty_root = tmp_path / 'empty'
    empty_root.mkdir()

    class DatasetHubDouble:

        def __init__(self, **kwargs: Any) -> None:
            pass

        def download_snapshot(self) -> str:
            return str(empty_root)

    monkeypatch.setattr(terminal_bench_adapter, 'DatasetHub', DatasetHubDouble)
    adapter = get_benchmark(
        'terminal_bench_v4_1',
        config=TaskConfig(datasets=['terminal_bench_v4_1'], model='mock', eval_type='mock_llm'),
    )

    with pytest.raises(FileNotFoundError, match='tasks directory'):
        adapter.load_dataset()


@pytest.mark.parametrize('harbor_version', ['0.27.1', '1.0.0'])
def test_terminal_bench_v4_1_rejects_unsupported_harbor_before_dataset_io(
    harbor_dataset: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch, harbor_version: str
) -> None:
    monkeypatch.setattr(terminal_bench_adapter, 'version', lambda package: harbor_version)

    with pytest.raises(ImportError, match=r'Harbor>=0\.28\.0,<1\.0\.0') as error:
        get_benchmark('terminal_bench_v4_1')

    assert f'found {harbor_version}' in str(error.value)
    assert harbor_dataset == []


def test_terminal_bench_v4_1_rejects_e2b_prebuilt_template_before_dataset_io(
    harbor_dataset: list[dict[str, Any]],
) -> None:
    name = 'terminal_bench_v4_1'
    config = TaskConfig(
        datasets=[name],
        dataset_args={
            name: {
                'extra_params': {
                    'environment_type': 'e2b',
                    'environment_kwargs': {'kwargs': {'prebuilt_template_id': 'agent-template'}},
                },
            },
        },
    )

    with pytest.raises(ValueError, match=r'environment_kwargs\.kwargs\.prebuilt_template_id'):
        get_benchmark(name, config=config)

    assert harbor_dataset == []


def test_terminal_bench_environment_kwargs_reach_harbor_environment_config(
    harbor_dataset: list[dict[str, Any]], modelscope_snapshot: tuple[Path, list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    class ConfigDouble(BaseModel):
        pass

    class EnvironmentConfigDouble(BaseModel):
        type: str
        kwargs: dict = {}

    class TaskConfigDouble(BaseModel):
        name: str
        ref: str

    class TrialConfigDouble(BaseModel):
        task: BaseModel
        trials_dir: Path
        agent: BaseModel
        verifier: BaseModel
        environment: BaseModel

    class TrialDouble:

        @classmethod
        async def create(cls, config: TrialConfigDouble) -> 'TrialDouble':
            captured.append(config.environment.model_dump())
            trial = cls()
            trial.agent = SimpleNamespace(_llm=None)
            return trial

        async def run(self) -> Any:
            return SimpleNamespace(
                model_dump=lambda **kwargs: {
                    'trial_uri': TRIAL_URI,
                    'verifier_result': {
                        'rewards': {
                            'reward': 1
                        }
                    },
                }
            )

    config_module = ModuleType('harbor.models.trial.config')
    config_module.AgentConfig = ConfigDouble
    config_module.EnvironmentConfig = EnvironmentConfigDouble
    config_module.VerifierConfig = ConfigDouble
    config_module.TaskConfig = TaskConfigDouble
    config_module.TrialConfig = TrialConfigDouble
    trial_module = ModuleType('harbor.trial.trial')
    trial_module.Trial = TrialDouble
    utils_module = ModuleType('evalscope.benchmarks.terminal_bench.utils')
    utils_module.HarborLLM = ConfigDouble
    for module in (config_module, trial_module, utils_module):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    config = TaskConfig(
        datasets=['terminal_bench_v4_1'],
        model='mock',
        eval_type='mock_llm',
        dataset_args={
            'terminal_bench_v4_1': {
                'extra_params': {
                    'agent_name': 'oracle',
                    'environment_type': 'e2b',
                    'environment_kwargs': {
                        'kwargs': {
                            'docker_host': True
                        }
                    },
                }
            }
        },
    )
    adapter = get_benchmark('terminal_bench_v4_1', config=config)
    sample = adapter.load_dataset()['test'][0]

    adapter._on_inference(SimpleNamespace(name='mock'), sample)

    assert captured[0]['type'] == 'e2b'
    assert captured[0]['kwargs'] == {'docker_host': True}


def test_terminal_bench_v4_1_preserves_separate_e2b_verifier_image(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip('harbor', minversion='0.28.0')
    pytest.importorskip('e2b')
    from harbor.environments.e2b import E2BEnvironment
    from harbor.models.task.verifier_mode import resolve_verifier_environment_definition
    from harbor.trial.trial import Trial

    agent_image = f'example/agent@sha256:{"a" * 64}'
    verifier_image = f'example/verifier@sha256:{"b" * 64}'
    snapshot = tmp_path / 'snapshot'
    task = snapshot / 'tasks' / 'image-probe'
    (task / 'tests').mkdir(parents=True)
    (task / 'tests' / 'test.sh').write_text('#!/bin/sh\n')
    (task / 'instruction.md').write_text('Check separate verifier image selection.\n')
    (task / 'task.toml').write_text(
        f'[environment]\ndocker_image = "{agent_image}"\n'
        '[verifier]\nenvironment_mode = "separate"\n'
        f'[verifier.environment]\ndocker_image = "{verifier_image}"\n'
    )

    async def check_verifier(trial: Trial) -> SimpleNamespace:
        definition = resolve_verifier_environment_definition(trial.task.config, trial.task.paths)
        assert definition is not None
        plan = trial._network_plan(env_config=definition.config)
        async with trial._separate_verifier_env(definition, key='trial', plan=plan) as verifier:
            agent = trial.agent_environment
            assert isinstance(agent, E2BEnvironment)
            assert isinstance(verifier, E2BEnvironment)
            assert agent.task_env_config.docker_image == agent_image
            assert verifier.task_env_config.docker_image == verifier_image
            assert verifier.options.prebuilt_template_id is None
            assert verifier.template_ref != agent.template_ref
        return SimpleNamespace(model_dump=lambda **kwargs: {'trial_uri': TRIAL_URI})

    monkeypatch.setattr(E2BEnvironment, 'start', AsyncMock())
    monkeypatch.setattr(E2BEnvironment, 'stop', AsyncMock())
    monkeypatch.setattr(Trial, 'run', check_verifier)

    name = 'terminal_bench_v4_1'
    config = TaskConfig(
        datasets=[name],
        model='mock',
        eval_type='mock_llm',
        work_dir=str(tmp_path / 'output'),
        dataset_args={
            name: {
                'local_path': str(snapshot),
                'extra_params': {'agent_name': 'oracle', 'environment_type': 'e2b'},
            },
        },
    )
    adapter = get_benchmark(name, config=config)
    sample = adapter.load_dataset()['test'][0]

    adapter._on_inference(SimpleNamespace(name='mock'), sample)


@pytest.mark.parametrize('failed_trial', [False, True])
def test_terminal_bench_v4_mock_trial_runs_through_scoring_and_report(
    harbor_dataset: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failed_trial: bool
) -> None:
    from evalscope.run import run_task

    class ConfigDouble(BaseModel):
        pass

    class TaskConfigDouble(BaseModel):
        name: str
        ref: str

    class TrialConfigDouble(BaseModel):
        task: BaseModel
        trials_dir: Path
        agent: BaseModel
        verifier: BaseModel
        environment: BaseModel

    class TrialDouble:

        @classmethod
        async def create(cls, config: TrialConfigDouble) -> 'TrialDouble':
            trial = cls()
            trial.agent = SimpleNamespace(_llm=None)
            return trial

        async def run(self) -> Any:
            result = {
                'trial_uri': TRIAL_URI,
                'verifier_result': {'rewards': {'reward': 1}},
            }
            if failed_trial:
                result['exception_info'] = {'exception_type': 'EnvironmentStartTimeoutError', 'message': 'timeout'}
            return SimpleNamespace(model_dump=lambda **kwargs: result)

    class HarborLLMDouble:

        def __init__(self, model: Any) -> None:
            self.perf_metrics = []

    modules = {}
    config_module = ModuleType('harbor.models.trial.config')
    for name in ('AgentConfig', 'EnvironmentConfig', 'VerifierConfig'):
        setattr(config_module, name, ConfigDouble)
    config_module.TaskConfig = TaskConfigDouble
    config_module.TrialConfig = TrialConfigDouble
    modules[config_module.__name__] = config_module
    trial_module = ModuleType('harbor.trial.trial')
    trial_module.Trial = TrialDouble
    modules[trial_module.__name__] = trial_module
    utils_module = ModuleType('evalscope.benchmarks.terminal_bench.utils')
    utils_module.HarborLLM = HarborLLMDouble
    modules[utils_module.__name__] = utils_module
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    reports = run_task(
        TaskConfig(
            model='mock',
            eval_type='mock_llm',
            datasets=['terminal_bench_v4'],
            limit=1,
            eval_batch_size=1,
            work_dir=str(tmp_path),
            no_timestamp=True,
            collect_perf=False,
            ignore_errors=failed_trial,
        )
    )
    report = reports['terminal_bench_v4']

    assert report.dataset_pretty_name == 'Terminal-Bench-4.0'
    assert report.execution_summary.requested == 1
    assert report.execution_summary.errored == int(failed_trial)
    assert report.num == (0 if failed_trial else 1)
    assert report.score == (None if failed_trial else 1.0)
    snapshots = list(tmp_path.glob('configs/*.yaml'))
    assert snapshots
    snapshot = snapshots[0].read_text()
    assert 'dataset_revision: 4.0.0' in snapshot
    assert 'evaluation_version: v1.0' in snapshot


def _score(result: dict[str, Any]) -> Score:
    adapter = object.__new__(_TerminalBenchBase)
    task_state = SimpleNamespace(metadata={'result': result})
    return adapter.match_score('raw', 'filtered', 'target', task_state)


@pytest.mark.parametrize('reward', [0, 1])
def test_terminal_bench_scores_valid_binary_reward(reward: int) -> None:
    result = {
        'trial_uri': TRIAL_URI,
        'verifier_result': {
            'rewards': {
                'reward': reward
            }
        },
    }

    score = _score(result)

    assert score.value == {'acc': float(reward)}
    assert score.metadata == result


@pytest.mark.parametrize(
    ('verifier_result', 'expected_context'),
    [
        (None, 'verifier_result'),
        ({}, 'rewards'),
        ({'rewards': None}, 'rewards'),
        ({'rewards': {}}, 'reward'),
    ],
)
def test_terminal_bench_rejects_missing_reward(verifier_result: Any, expected_context: str) -> None:
    result = {
        'trial_uri': TRIAL_URI,
        'verifier_result': verifier_result,
    }

    with pytest.raises(RuntimeError) as exc_info:
        _score(result)

    assert TRIAL_URI in str(exc_info.value)
    assert expected_context in str(exc_info.value)


@pytest.mark.parametrize(
    'reward',
    [
        pytest.param(None, id='null'),
        pytest.param('1', id='string'),
        pytest.param(True, id='bool'),
        pytest.param(math.nan, id='nan'),
        pytest.param(math.inf, id='infinity'),
        pytest.param(-0.1, id='below-range'),
        pytest.param(1.1, id='above-range'),
    ],
)
def test_terminal_bench_rejects_invalid_reward(reward: Any) -> None:
    result = {
        'trial_uri': TRIAL_URI,
        'verifier_result': {
            'rewards': {
                'reward': reward
            }
        },
    }

    with pytest.raises(RuntimeError) as exc_info:
        _score(result)

    assert TRIAL_URI in str(exc_info.value)
    assert 'invalid reward' in str(exc_info.value)


def test_terminal_bench_rejects_trial_exception_even_with_reward() -> None:
    result = {
        'trial_uri': TRIAL_URI,
        'exception_info': {
            'exception_type': 'RewardFileNotFoundError',
            'message': 'reward.json is missing',
        },
        'verifier_result': {
            'rewards': {
                'reward': 0
            }
        },
    }

    with pytest.raises(RuntimeError) as exc_info:
        _score(result)

    error = str(exc_info.value)
    assert TRIAL_URI in error
    assert 'RewardFileNotFoundError' in error
    assert 'reward.json is missing' in error


def test_terminal_bench_absolute_timeout_disables_global_multiplier_for_that_phase() -> None:
    assert _phase_timeout_options(10_800, None, 'agent') == (10_800.0, 1.0)


def test_terminal_bench_rejects_conflicting_phase_timeout_options() -> None:
    with pytest.raises(ValueError, match='agent_timeout_sec'):
        _phase_timeout_options(10_800, 2.0, 'agent')


def test_terminal_bench_trace_preserves_request_perf_metrics(tmp_path) -> None:
    trial_dir = tmp_path / 'trial'
    trajectory_dir = trial_dir / 'agent'
    trajectory_dir.mkdir(parents=True)
    (trajectory_dir / 'trajectory.json').write_text(
        json.dumps({
            'agent': {
                'name': 'terminus-2',
                'model_name': 'test-model',
            },
            'steps': [{
                'source': 'agent',
                'message': 'answer',
                'step_id': 0,
            }],
        })
    )
    adapter = object.__new__(_TerminalBenchBase)
    adapter.environment_type = 'docker'

    _, messages = adapter._load_harbor_trace(
        {'trial_uri': f'file://{trial_dir}'},
        [PerformanceMetrics(latency=1.0, input_tokens=3, output_tokens=2)],
    )

    assert messages[0].perf_metrics.latency == 1.0
    assert messages[0].perf_metrics.input_tokens == 3


def test_terminal_bench_science_v0_1_metadata_and_task_filters(
    harbor_dataset: list[dict[str, Any]],
) -> None:
    config = TaskConfig(
        datasets=['terminal_bench_science_v0_1'],
        model='mock',
        eval_type='mock_llm',
        dataset_args={
            'terminal_bench_science_v0_1': {
                'extra_params': {
                    'task_names': ['terminal-bench-science/*'],
                    'exclude_task_names': ['terminal-bench-science/sidecar-*'],
                }
            }
        },
        limit=1,
        repeats=2,
    )
    adapter = get_benchmark('terminal_bench_science_v0_1', config=config)

    assert adapter.benchmark_meta.pretty_name == 'Terminal-Bench-Science-0.1'
    assert adapter.benchmark_meta.tags == [Tags.CODING]
    assert adapter.benchmark_meta.dataset_id == (
        'https://hub.harborframework.com/datasets/terminal-bench-science/terminal-bench-science/0.1.0'
    )
    assert adapter.benchmark_meta.dataset_revision == '0.1.0'
    assert adapter.hub_dataset_name == 'terminal-bench-science/terminal-bench-science'
    assert adapter.environment_type == 'docker'
    assert adapter.agent_name == 'terminus-2'
    assert adapter.max_turns is None

    dataset = adapter.load_dataset()['test']

    assert harbor_dataset[0]['name'] == 'terminal-bench-science/terminal-bench-science'
    assert harbor_dataset[0]['ref'] == '0.1.0'
    assert harbor_dataset[0]['task_names'] == ['terminal-bench-science/*']
    assert harbor_dataset[0]['exclude_task_names'] == ['terminal-bench-science/sidecar-*']
    assert len(dataset) == 2
    assert {sample.metadata['name'] for sample in dataset} == {'terminal-bench-science/cpu-task'}
    assert dataset[0].group_id == dataset[1].group_id


def test_terminal_bench_science_v0_1_unmatched_task_filter_fails(
    harbor_dataset: list[dict[str, Any]],
) -> None:
    config = TaskConfig(
        datasets=['terminal_bench_science_v0_1'],
        model='mock',
        eval_type='mock_llm',
        dataset_args={
            'terminal_bench_science_v0_1': {
                'extra_params': {'task_names': ['terminal-bench-science/does-not-exist']}
            }
        },
    )
    adapter = get_benchmark('terminal_bench_science_v0_1', config=config)

    with pytest.raises(ValueError, match='No tasks matched'):
        adapter.load_dataset()


@pytest.mark.parametrize('harbor_version', ['0.14.0', '0.27.1', '1.0.0', '1.1.0'])
def test_terminal_bench_science_v0_1_rejects_unsupported_harbor_before_dataset_io(
    harbor_dataset: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch, harbor_version: str
) -> None:
    monkeypatch.setattr(terminal_bench_adapter, 'version', lambda package: harbor_version)

    with pytest.raises(ImportError, match=r'Harbor>=0\.28\.0,<1\.0\.0') as error:
        get_benchmark('terminal_bench_science_v0_1')

    assert f'found {harbor_version}' in str(error.value)
    assert "pip install --upgrade 'evalscope[terminal_bench]'" in str(error.value)
    assert harbor_dataset == []


@pytest.mark.parametrize('harbor_version', ['0.28.0', '0.30.0'])
def test_terminal_bench_science_v0_1_accepts_supported_harbor(
    harbor_dataset: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch, harbor_version: str
) -> None:
    monkeypatch.setattr(terminal_bench_adapter, 'version', lambda package: harbor_version)

    adapter = get_benchmark('terminal_bench_science_v0_1')

    assert adapter.name == 'terminal_bench_science_v0_1'
    assert harbor_dataset == []


def test_terminal_bench_science_v0_1_rejects_e2b_prebuilt_template_before_dataset_io(
    harbor_dataset: list[dict[str, Any]],
) -> None:
    name = 'terminal_bench_science_v0_1'
    config = TaskConfig(
        datasets=[name],
        dataset_args={
            name: {
                'extra_params': {
                    'environment_type': 'e2b',
                    'environment_kwargs': {'kwargs': {'prebuilt_template_id': 'agent-template'}},
                },
            },
        },
    )

    with pytest.raises(ValueError, match=r'environment_kwargs\.kwargs\.prebuilt_template_id'):
        get_benchmark(name, config=config)

    assert harbor_dataset == []


@pytest.mark.parametrize(
    ('environment_type', 'environment_kwargs'),
    [
        ('e2b', {'kwargs': {'docker_host': True}}),
        ('e2b', {'kwargs': {'prebuilt_template_id': None}}),
        ('docker', {'kwargs': {'prebuilt_template_id': 'ignored'}}),
        ('modal', {'kwargs': {'prebuilt_template_id': 'ignored'}}),
        ('daytona', {'kwargs': {'prebuilt_template_id': 'ignored'}}),
    ],
)
def test_terminal_bench_science_v0_1_allows_e2b_without_prebuilt_template_and_other_backends(
    harbor_dataset: list[dict[str, Any]], environment_type: str, environment_kwargs: dict[str, Any]
) -> None:
    name = 'terminal_bench_science_v0_1'
    config = TaskConfig(
        datasets=[name],
        dataset_args={
            name: {
                'extra_params': {
                    'environment_type': environment_type,
                    'environment_kwargs': environment_kwargs,
                },
            },
        },
    )

    adapter = get_benchmark(name, config=config)

    assert adapter.environment_type == environment_type
    assert harbor_dataset == []


def test_terminal_bench_science_v0_1_preserves_separate_e2b_verifier_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip('harbor', minversion='0.28.0')
    pytest.importorskip('e2b')
    from harbor.environments.e2b import E2BEnvironment
    from harbor.models.task.verifier_mode import resolve_verifier_environment_definition
    from harbor.models.trial.config import TaskConfig as HarborTaskConfig
    from harbor.trial.trial import Trial

    task = tmp_path / 'science-probe'
    (task / 'environment').mkdir(parents=True)
    (task / 'tests').mkdir(parents=True)
    (task / 'environment' / 'Dockerfile').write_text('FROM python:3.12-slim\n')
    (task / 'tests' / 'Dockerfile').write_text('FROM python:3.12-slim\nRUN echo verifier\n')
    (task / 'tests' / 'test.sh').write_text('#!/bin/sh\n')
    (task / 'instruction.md').write_text('Check separate verifier environment on E2B.\n')
    (task / 'task.toml').write_text(
        '[environment]\ncpus = 1\nmemory_mb = 2048\nstorage_mb = 10240\n'
        '[verifier]\nenvironment_mode = "separate"\n'
    )

    class DatasetConfigDouble:

        def __init__(self, **kwargs: Any) -> None:
            pass

        async def get_task_configs(self) -> list[HarborTaskConfig]:
            return [HarborTaskConfig(path=task, source='terminal-bench-science/terminal-bench-science')]

    async def check_verifier(trial: Trial) -> SimpleNamespace:
        definition = resolve_verifier_environment_definition(trial.task.config, trial.task.paths)
        assert definition is not None
        plan = trial._network_plan(env_config=definition.config)
        async with trial._separate_verifier_env(definition, key='trial', plan=plan) as verifier:
            agent = trial.agent_environment
            assert isinstance(agent, E2BEnvironment)
            assert isinstance(verifier, E2BEnvironment)
            assert verifier.options.prebuilt_template_id is None
            assert verifier.environment_dir == task / 'tests'
            assert verifier.template_ref != agent.template_ref
        return SimpleNamespace(model_dump=lambda **kwargs: {'trial_uri': TRIAL_URI})

    monkeypatch.setattr('harbor.models.job.config.DatasetConfig', DatasetConfigDouble)
    monkeypatch.setattr(E2BEnvironment, 'start', AsyncMock())
    monkeypatch.setattr(E2BEnvironment, 'stop', AsyncMock())
    monkeypatch.setattr(Trial, 'run', check_verifier)

    name = 'terminal_bench_science_v0_1'
    config = TaskConfig(
        datasets=[name],
        model='mock',
        eval_type='mock_llm',
        work_dir=str(tmp_path / 'output'),
        dataset_args={
            name: {
                'extra_params': {'agent_name': 'oracle', 'environment_type': 'e2b'},
            },
        },
    )
    adapter = get_benchmark(name, config=config)
    sample = adapter.load_dataset()['test'][0]

    adapter._on_inference(SimpleNamespace(name='mock'), sample)


@pytest.mark.parametrize(
    ('environment_type', 'environment_kwargs'),
    [
        ('docker', {'override_cpus': 2}),
        ('e2b', {'kwargs': {'docker_host': True}}),
        ('modal', {'override_memory_mb': 4096}),
        ('daytona', {'delete': True}),
    ],
)
def test_terminal_bench_science_v0_1_forwards_backends_and_environment_kwargs(
    harbor_dataset: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    environment_type: str,
    environment_kwargs: dict[str, Any],
) -> None:
    captured: list[dict[str, Any]] = []

    class ConfigDouble(BaseModel):
        pass

    class EnvironmentConfigDouble(BaseModel):
        type: str
        kwargs: dict = {}
        override_cpus: int | None = None
        override_memory_mb: int | None = None
        delete: bool | None = None

    class TaskConfigDouble(BaseModel):
        name: str
        ref: str

    class TrialConfigDouble(BaseModel):
        task: BaseModel
        trials_dir: Path
        agent: BaseModel
        verifier: BaseModel
        environment: BaseModel

    class TrialDouble:

        @classmethod
        async def create(cls, config: TrialConfigDouble) -> 'TrialDouble':
            captured.append(config.environment.model_dump(exclude_none=True))
            trial = cls()
            trial.agent = SimpleNamespace(_llm=None)
            return trial

        async def run(self) -> Any:
            return SimpleNamespace(
                model_dump=lambda **kwargs: {
                    'trial_uri': TRIAL_URI,
                    'verifier_result': {'rewards': {'reward': 1}},
                }
            )

    config_module = ModuleType('harbor.models.trial.config')
    config_module.AgentConfig = ConfigDouble
    config_module.EnvironmentConfig = EnvironmentConfigDouble
    config_module.VerifierConfig = ConfigDouble
    config_module.TaskConfig = TaskConfigDouble
    config_module.TrialConfig = TrialConfigDouble
    trial_module = ModuleType('harbor.trial.trial')
    trial_module.Trial = TrialDouble
    utils_module = ModuleType('evalscope.benchmarks.terminal_bench.utils')
    utils_module.HarborLLM = ConfigDouble
    for module in (config_module, trial_module, utils_module):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    name = 'terminal_bench_science_v0_1'
    config = TaskConfig(
        datasets=[name],
        model='mock',
        eval_type='mock_llm',
        dataset_args={
            name: {
                'extra_params': {
                    'agent_name': 'oracle',
                    'environment_type': environment_type,
                    'environment_kwargs': environment_kwargs,
                }
            }
        },
    )
    adapter = get_benchmark(name, config=config)
    sample = adapter.load_dataset()['test'][0]

    adapter._on_inference(SimpleNamespace(name='mock'), sample)

    assert captured[0]['type'] == environment_type
    for key, value in environment_kwargs.items():
        assert captured[0][key] == value


@pytest.mark.parametrize('failed_trial', [False, True])
def test_terminal_bench_science_v0_1_mock_trial_runs_through_scoring_trace_and_report(
    harbor_dataset: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failed_trial: bool
) -> None:
    from evalscope.run import run_task

    trial_dir = tmp_path / 'mock-trial'
    trajectory_dir = trial_dir / 'agent'
    trajectory_dir.mkdir(parents=True)
    (trajectory_dir / 'trajectory.json').write_text(
        json.dumps({
            'agent': {'name': 'terminus-2', 'model_name': 'mock'},
            'steps': [{'source': 'agent', 'message': 'solved', 'step_id': 1}],
            'final_metrics': {'total_prompt_tokens': 10, 'total_completion_tokens': 5},
        })
    )

    class ConfigDouble(BaseModel):
        pass

    class TaskConfigDouble(BaseModel):
        name: str
        ref: str

    class TrialConfigDouble(BaseModel):
        task: BaseModel
        trials_dir: Path
        agent: BaseModel
        verifier: BaseModel
        environment: BaseModel

    class TrialDouble:

        @classmethod
        async def create(cls, config: TrialConfigDouble) -> 'TrialDouble':
            trial = cls()
            trial.agent = SimpleNamespace(_llm=None)
            return trial

        async def run(self) -> Any:
            result: dict[str, Any] = {
                'trial_uri': f'file://{trial_dir}',
                'verifier_result': {'rewards': {'reward': 1}},
            }
            if failed_trial:
                result['exception_info'] = {'exception_type': 'EnvironmentStartTimeoutError', 'message': 'timeout'}
            return SimpleNamespace(model_dump=lambda **kwargs: result)

    class HarborLLMDouble:

        def __init__(self, model: Any) -> None:
            self.perf_metrics = [PerformanceMetrics(latency=0.5, input_tokens=10, output_tokens=5)]

    config_module = ModuleType('harbor.models.trial.config')
    for attr in ('AgentConfig', 'EnvironmentConfig', 'VerifierConfig'):
        setattr(config_module, attr, ConfigDouble)
    config_module.TaskConfig = TaskConfigDouble
    config_module.TrialConfig = TrialConfigDouble
    trial_module = ModuleType('harbor.trial.trial')
    trial_module.Trial = TrialDouble
    utils_module = ModuleType('evalscope.benchmarks.terminal_bench.utils')
    utils_module.HarborLLM = HarborLLMDouble
    for module in (config_module, trial_module, utils_module):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    reports = run_task(
        TaskConfig(
            model='mock',
            eval_type='mock_llm',
            datasets=['terminal_bench_science_v0_1'],
            limit=1,
            eval_batch_size=1,
            work_dir=str(tmp_path),
            no_timestamp=True,
            collect_perf=False,
            ignore_errors=failed_trial,
        )
    )
    report = reports['terminal_bench_science_v0_1']

    assert report.dataset_pretty_name == 'Terminal-Bench-Science-0.1'
    assert report.execution_summary.requested == 1
    assert report.execution_summary.errored == int(failed_trial)
    assert report.num == (0 if failed_trial else 1)
    assert report.score == (None if failed_trial else 1.0)
    snapshots = list(tmp_path.glob('configs/*.yaml'))
    assert snapshots
    snapshot = snapshots[0].read_text()
    assert 'dataset_revision: 0.1.0' in snapshot
    assert 'evaluation_version: v1.0' in snapshot
    predictions = list(tmp_path.glob('predictions/**/*.jsonl'))
    assert predictions
    prediction_record = json.loads(predictions[0].read_text().splitlines()[0])
    assert prediction_record['agent_trace']['framework'] == 'terminus-2'
    assert prediction_record['agent_trace']['environment'] == 'docker'
    assert len(prediction_record['agent_trace']['events']) == 2


def test_terminal_bench_existing_variants_keep_unchanged_defaults_and_bounds(
    harbor_dataset: list[dict[str, Any]],
) -> None:
    expected = {
        'terminal_bench_v2': (None, None, 200, 'docker', 'terminus-2'),
        'terminal_bench_v2_1': (None, None, 200, 'docker', 'terminus-2'),
        'terminal_bench_v4': ('0.14.0', '1.0.0', None, 'docker', 'terminus-2'),
        'terminal_bench_v4_1': ('0.28.0', '1.0.0', None, 'docker', 'terminus-2'),
    }
    for name, (min_ver, max_ver, max_turns, env_type, agent_name) in expected.items():
        adapter = get_benchmark(name)
        assert adapter.min_harbor_version == min_ver
        assert adapter.max_harbor_version == max_ver
        assert adapter.max_turns == max_turns
        assert adapter.environment_type == env_type
        assert adapter.agent_name == agent_name
        assert adapter.benchmark_meta.tags == [Tags.CODING]


def _score_science(result: dict[str, Any]) -> Score:
    adapter = object.__new__(TerminalBenchScienceV0_1Adapter)
    task_state = SimpleNamespace(metadata={'result': result})
    return adapter.match_score('raw', 'filtered', 'target', task_state)


@pytest.mark.parametrize(
    ('exception_type', 'reward'),
    [
        ('AgentTimeoutError', 0),
        ('AgentTimeoutError', 1),
        ('NonZeroAgentExitCodeError', 0),
    ],
)
def test_terminal_bench_science_v0_1_honors_explicit_reward_valid_true(
    exception_type: str, reward: int
) -> None:
    result = {
        'trial_uri': TRIAL_URI,
        'reward_valid': True,
        'exception_info': {
            'exception_type': exception_type,
            'exception_message': f'{exception_type} occurred',
        },
        'verifier_result': {'rewards': {'reward': reward}},
    }

    score = _score_science(result)

    assert score.value == {'acc': float(reward)}
    assert score.metadata == result

    # Existing Terminal-Bench adapters keep their legacy behavior unchanged.
    with pytest.raises(RuntimeError, match=exception_type):
        _score(result)


@pytest.mark.parametrize(
    'verifier_result',
    [
        pytest.param(None, id='missing-verifier-result'),
        pytest.param({}, id='missing-rewards'),
        pytest.param({'rewards': None}, id='null-rewards'),
        pytest.param({'rewards': {}}, id='missing-reward-key'),
        pytest.param({'rewards': {'reward': None}}, id='null-reward'),
        pytest.param({'rewards': {'reward': '0'}}, id='string-reward'),
        pytest.param({'rewards': {'reward': True}}, id='bool-reward'),
        pytest.param({'rewards': {'reward': math.nan}}, id='nan-reward'),
        pytest.param({'rewards': {'reward': math.inf}}, id='inf-reward'),
        pytest.param({'rewards': {'reward': -0.1}}, id='below-range'),
        pytest.param({'rewards': {'reward': 1.1}}, id='above-range'),
    ],
)
def test_terminal_bench_science_v0_1_enforces_reward_validation_when_reward_valid_true(
    verifier_result: Any,
) -> None:
    result = {
        'trial_uri': TRIAL_URI,
        'reward_valid': True,
        'exception_info': {
            'exception_type': 'AgentTimeoutError',
            'exception_message': 'agent timed out',
        },
        'verifier_result': verifier_result,
    }

    with pytest.raises(RuntimeError) as exc_info:
        _score_science(result)

    assert TRIAL_URI in str(exc_info.value)


@pytest.mark.parametrize(
    ('result', 'expected_substring'),
    [
        pytest.param(
            {
                'trial_uri': TRIAL_URI,
                'reward_valid': False,
                'exception_info': {
                    'exception_type': 'EnvironmentStartTimeoutError',
                    'exception_message': 'sandbox start timed out',
                },
                'verifier_result': {'rewards': {'reward': 0}},
            },
            'EnvironmentStartTimeoutError',
            id='infra-error-with-reward',
        ),
        pytest.param(
            {
                'trial_uri': TRIAL_URI,
                'reward_valid': False,
                'exception_info': {
                    'exception_type': 'VerifierTimeoutError',
                    'exception_message': 'verifier timed out',
                },
                'verifier_result': None,
            },
            'VerifierTimeoutError',
            id='verifier-timeout',
        ),
        pytest.param(
            {
                'trial_uri': TRIAL_URI,
                'reward_valid': False,
                'exception_info': None,
                'verifier_result': {'rewards': {'reward': 1}},
            },
            'reward_valid is false',
            id='false-flag-without-top-level-exception',
        ),
        pytest.param(
            {
                'trial_uri': TRIAL_URI,
                'reward_valid': 'true',
                'verifier_result': {'rewards': {'reward': 1}},
            },
            'reward_valid must be a boolean',
            id='non-bool-string',
        ),
        pytest.param(
            {
                'trial_uri': TRIAL_URI,
                'reward_valid': 1,
                'verifier_result': {'rewards': {'reward': 1}},
            },
            'reward_valid must be a boolean',
            id='non-bool-int',
        ),
    ],
)
def test_terminal_bench_science_v0_1_rejects_false_or_invalid_reward_valid(
    result: dict[str, Any], expected_substring: str
) -> None:
    with pytest.raises(RuntimeError) as exc_info:
        _score_science(result)

    error = str(exc_info.value)
    assert TRIAL_URI in error
    assert expected_substring in error


@pytest.mark.parametrize('legacy_flag', [None, 'omit'])
def test_terminal_bench_science_v0_1_preserves_legacy_fallback_without_reward_valid(
    legacy_flag: Any,
) -> None:
    ok_result: dict[str, Any] = {
        'trial_uri': TRIAL_URI,
        'verifier_result': {'rewards': {'reward': 1}},
    }
    exc_result: dict[str, Any] = {
        'trial_uri': TRIAL_URI,
        'exception_info': {
            'exception_type': 'AgentTimeoutError',
            'exception_message': 'timed out',
        },
        'verifier_result': {'rewards': {'reward': 0}},
    }
    if legacy_flag is None:
        ok_result['reward_valid'] = None
        exc_result['reward_valid'] = None

    assert _score_science(ok_result).value == {'acc': 1.0}
    with pytest.raises(RuntimeError, match='AgentTimeoutError'):
        _score_science(exc_result)


def test_terminal_bench_science_v0_1_scores_real_harbor_trial_result_reward_valid() -> None:
    pytest.importorskip('harbor', minversion='0.30.0')
    from datetime import UTC, datetime

    from harbor.models.task.id import PackageTaskId
    from harbor.models.trial.config import AgentConfig, EnvironmentConfig, TrialConfig
    from harbor.models.trial.config import TaskConfig as HarborTaskConfig
    from harbor.models.trial.result import AgentInfo, ExceptionInfo, TrialResult
    from harbor.models.verifier.result import VerifierResult

    trial_config = TrialConfig(
        task=HarborTaskConfig(name='terminal-bench-science/symbolic-regression'),
        agent=AgentConfig(name='oracle'),
        environment=EnvironmentConfig(type='docker'),
    )
    common = dict(
        task_name='terminal-bench-science/symbolic-regression',
        trial_name='symbolic-regression__test',
        trial_uri=TRIAL_URI,
        task_id=PackageTaskId(org='terminal-bench-science', name='symbolic-regression', ref='sha256:abc'),
        task_checksum='deadbeef',
        config=trial_config,
        agent_info=AgentInfo(name='oracle', version='0.1.0'),
    )
    now = datetime.now(UTC)

    ok_result = TrialResult(
        **common,
        verifier_result=VerifierResult(rewards={'reward': 1.0}),
    ).model_dump(mode='json')
    timeout_result = TrialResult(
        **common,
        verifier_result=VerifierResult(rewards={'reward': 0.0}),
        exception_info=ExceptionInfo(
            exception_type='AgentTimeoutError',
            exception_message='Agent timed out after 0.01s',
            exception_traceback='traceback',
            occurred_at=now,
        ),
    ).model_dump(mode='json')
    infra_result = TrialResult(
        **common,
        verifier_result=VerifierResult(rewards={'reward': 0.0}),
        exception_info=ExceptionInfo(
            exception_type='EnvironmentStartTimeoutError',
            exception_message='Environment start timed out',
            exception_traceback='traceback',
            occurred_at=now,
        ),
    ).model_dump(mode='json')

    assert ok_result['reward_valid'] is True
    assert timeout_result['reward_valid'] is True
    assert infra_result['reward_valid'] is False

    assert _score_science(ok_result).value == {'acc': 1.0}
    assert _score_science(timeout_result).value == {'acc': 0.0}
    with pytest.raises(RuntimeError, match='EnvironmentStartTimeoutError'):
        _score_science(infra_result)


def test_terminal_bench_science_v0_1_mixed_success_and_timeout_through_report(
    harbor_dataset: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from evalscope.run import run_task

    class ConfigDouble(BaseModel):
        pass

    class TaskConfigDouble(BaseModel):
        name: str
        ref: str

    class TrialConfigDouble(BaseModel):
        task: BaseModel
        trials_dir: Path
        agent: BaseModel
        verifier: BaseModel
        environment: BaseModel

    trial_results_by_task = {
        'terminal-bench-science/cpu-task': {
            'trial_uri': f'{TRIAL_URI}-success',
            'reward_valid': True,
            'exception_info': None,
            'verifier_result': {'rewards': {'reward': 1}},
        },
        'terminal-bench-science/sidecar-task': {
            'trial_uri': f'{TRIAL_URI}-timeout',
            'reward_valid': True,
            'exception_info': {
                'exception_type': 'AgentTimeoutError',
                'exception_message': 'Agent execution timed out after 0.01 seconds',
            },
            'verifier_result': {'rewards': {'reward': 0}},
        },
    }

    class TrialDouble:

        def __init__(self, task_name: str) -> None:
            self._task_name = task_name
            self.agent = SimpleNamespace(_llm=None)

        @classmethod
        async def create(cls, config: TrialConfigDouble) -> 'TrialDouble':
            return cls(config.task.name)

        async def run(self) -> Any:
            payload = trial_results_by_task[self._task_name]
            return SimpleNamespace(model_dump=lambda **kwargs: payload)

    class HarborLLMDouble:

        def __init__(self, model: Any) -> None:
            self.perf_metrics = []

    config_module = ModuleType('harbor.models.trial.config')
    for attr in ('AgentConfig', 'EnvironmentConfig', 'VerifierConfig'):
        setattr(config_module, attr, ConfigDouble)
    config_module.TaskConfig = TaskConfigDouble
    config_module.TrialConfig = TrialConfigDouble
    trial_module = ModuleType('harbor.trial.trial')
    trial_module.Trial = TrialDouble
    utils_module = ModuleType('evalscope.benchmarks.terminal_bench.utils')
    utils_module.HarborLLM = HarborLLMDouble
    for module in (config_module, trial_module, utils_module):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    reports = run_task(
        TaskConfig(
            model='mock',
            eval_type='mock_llm',
            datasets=['terminal_bench_science_v0_1'],
            eval_batch_size=1,
            work_dir=str(tmp_path / 'default_error_policy'),
            no_timestamp=True,
            collect_perf=False,
            ignore_errors=False,
        )
    )
    report = reports['terminal_bench_science_v0_1']

    assert report.dataset_pretty_name == 'Terminal-Bench-Science-0.1'
    assert report.execution_summary.requested == 2
    assert report.execution_summary.errored == 0
    assert report.num == 2
    assert report.score == pytest.approx(0.5)

    # Also verify an infrastructure failure (reward_valid=False) stays excluded
    # alongside a valid success and a graded timeout when ignore_errors=True.
    queued_results = iter([
        trial_results_by_task['terminal-bench-science/cpu-task'],
        trial_results_by_task['terminal-bench-science/sidecar-task'],
        {
            'trial_uri': f'{TRIAL_URI}-infra',
            'reward_valid': False,
            'exception_info': {
                'exception_type': 'EnvironmentStartTimeoutError',
                'exception_message': 'sandbox start timed out',
            },
            'verifier_result': {'rewards': {'reward': 0}},
        },
    ])

    class QueuedTrialDouble(TrialDouble):

        async def run(self) -> Any:
            payload = next(queued_results)
            return SimpleNamespace(model_dump=lambda **kwargs: payload)

    trial_module.Trial = QueuedTrialDouble

    reports_with_infra = run_task(
        TaskConfig(
            model='mock',
            eval_type='mock_llm',
            datasets=['terminal_bench_science_v0_1'],
            dataset_args={
                'terminal_bench_science_v0_1': {
                    'extra_params': {'task_names': ['terminal-bench-science/cpu-task']},
                }
            },
            repeats=3,
            eval_batch_size=1,
            work_dir=str(tmp_path / 'with_infra_error'),
            no_timestamp=True,
            collect_perf=False,
            ignore_errors=True,
        )
    )
    report_with_infra = reports_with_infra['terminal_bench_science_v0_1']

    assert report_with_infra.execution_summary.requested == 3
    assert report_with_infra.execution_summary.errored == 1
    assert report_with_infra.num == 2
    assert report_with_infra.score == pytest.approx(0.5)

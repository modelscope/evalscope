# Copyright (c) Alibaba, Inc. and its affiliates.
"""Running with plugins: TaskConfig / perf Arguments, run records, spawned workers, cache identity
across plugin upgrades, and end-to-end runs of the example plugin in ``examples/plugins``."""

import json
import os
import pickle
import shutil
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
from typing import Iterator

import pytest

from evalscope import plugins
from evalscope.api.registry import MODEL_APIS
from evalscope.config import TaskConfig, parse_task_config
from evalscope.perf.arguments import Arguments as PerfArguments
from evalscope.run import run_task
from evalscope.utils.io_utils import yaml_to_dict

from .conftest import full_plugin_source


def test_task_config_loads_plugins_and_records_versions(fake_plugins, tmp_path: Path) -> None:
    prefix = fake_plugins.prefix
    fake_plugins.install('company-audit', full_plugin_source(prefix), distribution='company-audit', version='0.4.2')

    config = TaskConfig(
        plugins='company-audit', model='dummy', eval_type=f'{prefix}_model_api', datasets=[f'{prefix}_benchmark']
    )
    config.dump_yaml(str(tmp_path))

    snapshot = yaml_to_dict(str(tmp_path / 'task_config.yaml'))
    assert snapshot['plugins'] == ['company-audit']
    [record] = snapshot['plugin_packages']
    assert record['name'] == 'company-audit'
    assert record['distribution'] == 'company-audit'
    assert record['version'] == '0.4.2'
    assert record['registrations']['model_api'] == [f'{prefix}_model_api']
    # The recorded snapshot can be re-run as a config; the generated record is not an input field.
    assert parse_task_config(snapshot).plugins == ['company-audit']


def test_task_config_resolves_agent_runner_registered_by_plugin(fake_plugins) -> None:
    prefix = fake_plugins.prefix
    fake_plugins.install(
        'runner-plugin',
        f"""
from evalscope.agent.external.runners.base import AgentRunner
from evalscope.api.registry import register_runner


@register_runner('{prefix}-runner')
class FakeRunner(AgentRunner):
    async def setup(self, env):
        return None

    async def run(self, *args, **kwargs):
        return None
""",
    )

    # Nothing preloads the plugin: agent_config is validated against the runner registry, so the
    # plugin must load before the field validators run.
    config = TaskConfig(
        plugins=['runner-plugin'],
        model='dummy',
        eval_type='mock_llm',
        datasets=['gsm8k'],
        agent_config={'mode': 'external', 'framework': f'{prefix}-runner'},
    )

    assert config.agent_config.framework == f'{prefix}-runner'
    assert [info.name for info in plugins.loaded_plugins()] == ['runner-plugin']


def test_perf_arguments_resolve_dataset_registered_by_plugin(fake_plugins) -> None:
    prefix = fake_plugins.prefix
    fake_plugins.install(
        'dataset-plugin',
        f"""
from evalscope.perf.plugin.datasets.base import DatasetPluginBase
from evalscope.perf.plugin.registry import register_dataset


@register_dataset('{prefix}_dataset')
class ModelInRequestDataset(DatasetPluginBase):
    requires_model = False

    def build_messages(self):
        yield {{'model': 'from-request', 'messages': []}}
""",
    )

    # Without --model, validation asks the plugin's dataset whether a model is required.
    args = PerfArguments(plugins=['dataset-plugin'], dataset=f'{prefix}_dataset', url='http://127.0.0.1:8000/v1')

    assert args.model is None


def test_task_config_without_plugins_records_nothing(tmp_path: Path) -> None:
    TaskConfig(model='dummy', eval_type='mock_llm', datasets=['gsm8k']).dump_yaml(str(tmp_path))

    snapshot = yaml_to_dict(str(tmp_path / 'task_config.yaml'))
    assert snapshot['plugins'] == []
    assert 'plugin_packages' not in snapshot


def test_perf_arguments_load_plugins_and_record_versions(fake_plugins) -> None:
    prefix = fake_plugins.prefix
    fake_plugins.install('company-audit', full_plugin_source(prefix), distribution='company-audit', version='0.4.2')

    args = PerfArguments(
        plugins=['company-audit'], model='dummy', api=f'{prefix}_perf_api', url='http://127.0.0.1:8000/v1/chat'
    )
    record = args.to_dict()

    assert record['plugins'] == ['company-audit']
    assert record['plugin_packages'][0]['version'] == '0.4.2'
    assert record['plugin_packages'][0]['registrations']['perf_api'] == [f'{prefix}_perf_api']
    assert 'plugin_packages' not in PerfArguments(model='dummy', url='http://127.0.0.1:8000/v1').to_dict()
    # A recorded benchmark_args.json can be replayed as input.
    assert PerfArguments(**record).plugins == ['company-audit']


def test_unpickled_config_reloads_plugins_in_a_fresh_worker(fake_plugins, monkeypatch: pytest.MonkeyPatch) -> None:
    prefix = fake_plugins.prefix
    fake_plugins.install('company-audit', full_plugin_source(prefix))
    config = TaskConfig(
        plugins=['company-audit'], model='dummy', eval_type=f'{prefix}_model_api', datasets=['gsm8k'], dry_run=True
    )
    payload = pickle.dumps(config)

    # Simulate a spawned worker: nothing is loaded and unpickling skips TaskConfig validation.
    tracked = plugins._tracked_registries()
    for kind, mapping in tracked:
        for key in [key for key in dict.keys(mapping) if key.startswith(prefix)]:
            dict.__delitem__(mapping, key)
    monkeypatch.setattr(plugins, '_loaded', {})
    for name in [name for name in list(__import__('sys').modules) if name.startswith(prefix)]:
        __import__('sys').modules.pop(name)
    assert f'{prefix}_model_api' not in MODEL_APIS

    run_task(pickle.loads(payload))

    assert f'{prefix}_model_api' in MODEL_APIS
    assert [info.name for info in plugins.loaded_plugins()] == ['company-audit']


# --- Plugin upgrades and the evaluation cache

VERSIONED_PLUGIN = 'versioned'
VERSIONED_DISTRIBUTION = 'versioned-plugin'

# The model API answers ANSWER; version 1.0 is right and version 2.0 is wrong.
PLUGIN_SOURCE = """
import os

from evalscope.api.benchmark import BenchmarkMeta, DefaultDataAdapter
from evalscope.api.dataset import Sample
from evalscope.api.model import ModelAPI, ModelOutput
from evalscope.api.registry import register_benchmark, register_model_api

ANSWER = '{answer}'


@register_model_api('versioned_api')
class VersionedAPI(ModelAPI):
    def generate(self, input, tools, tool_choice, config):
        return ModelOutput.from_content(model=self.model_name, content=ANSWER)


@register_benchmark(
    BenchmarkMeta(
        name='versioned_bench',
        pretty_name='Versioned Bench',
        description='A one-question benchmark shipped by a test plugin.',
        evaluation_version='v1.0',
        dataset_id=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'versioned_data'),
        subset_list=['default'],
        metric_list=['acc'],
        eval_split='test',
        prompt_template='{{question}}',
    )
)
class VersionedAdapter(DefaultDataAdapter):
    def record_to_sample(self, record):
        return Sample(input=record['question'], target=record['answer'])
"""

RUN_SCRIPT = """
import json, sys
from evalscope import TaskConfig, run_task

work_dir, use_cache = sys.argv[1], sys.argv[2] or None
try:
    result = run_task(TaskConfig(
        plugins=['versioned'], eval_type='versioned_api', model='versioned-model',
        datasets=['versioned_bench'], work_dir=work_dir, no_timestamp=True, use_cache=use_cache,
    ))
except ValueError as e:
    print(json.dumps({'error': str(e)}))
else:
    print(json.dumps({'score': result['versioned_bench'].metrics[0].score}))
"""


def _install_versioned(root: Path, version: str, answer: str) -> None:
    """Install (or upgrade) the plugin distribution under ``root``."""
    for dist_info in root.glob('versioned_plugin-*.dist-info'):
        shutil.rmtree(dist_info)
    (root / 'versioned_plugin_module.py').write_text(PLUGIN_SOURCE.format(answer=answer), encoding='utf-8')
    dist_info = root / f'versioned_plugin-{version}.dist-info'
    dist_info.mkdir()
    (dist_info / 'METADATA').write_text(
        f'Metadata-Version: 2.1\nName: {VERSIONED_DISTRIBUTION}\nVersion: {version}\n', encoding='utf-8'
    )
    (dist_info / 'entry_points.txt').write_text(
        f'[evalscope.plugins]\n{VERSIONED_PLUGIN} = versioned_plugin_module\n', encoding='utf-8'
    )


def _run_versioned(root: Path, work_dir: Path, use_cache: bool = False) -> dict:
    """Run one evaluation in a fresh interpreter, as a teammate would after upgrading."""
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join([str(root), os.environ.get('PYTHONPATH', '')])}
    result = subprocess.run(
        [sys.executable, '-c', textwrap.dedent(RUN_SCRIPT), str(work_dir), str(work_dir) if use_cache else ''],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


def _recorded_plugin_version(work_dir: Path) -> str:
    snapshot = yaml_to_dict(str(work_dir / 'configs' / 'task_config.yaml'))
    [record] = snapshot['plugin_packages']
    return record['version']


def test_plugin_upgrade_requires_fresh_predictions(tmp_path: Path) -> None:
    root = tmp_path / 'site'
    (root / 'versioned_data').mkdir(parents=True)
    (root / 'versioned_data' / 'test.jsonl').write_text(
        json.dumps({'question': 'What is 2 + 2?', 'answer': '4'}) + '\n', encoding='utf-8'
    )
    cached_run, fresh_run = tmp_path / 'v1-run', tmp_path / 'v2-run'

    _install_versioned(root, '1.0.0', answer='4')
    assert _run_versioned(root, cached_run) == {'score': 1.0}
    assert _recorded_plugin_version(cached_run) == '1.0.0'

    _install_versioned(root, '2.0.0', answer='5')
    resumed = _run_versioned(root, cached_run, use_cache=True)

    # Resuming 1.0 predictions under 2.0 is refused, and the run keeps recording 1.0.
    assert 'error' in resumed, f'1.0.0 predictions were reused under 2.0.0: {resumed}'
    assert 'Cannot reuse cache for versioned_bench' in resumed['error']
    assert _recorded_plugin_version(cached_run) == '1.0.0'

    assert _run_versioned(root, fresh_run) == {'score': 0.0}
    assert _recorded_plugin_version(fresh_run) == '2.0.0'


# --- End-to-end runs of the example plugin against its local toy endpoint

EXAMPLE_ROOT = Path(__file__).resolve().parents[2] / 'examples' / 'plugins' / 'evalscope_example_plugin'
EXAMPLE_PLUGIN = 'example-under-test'


@pytest.fixture
def example_plugin(fake_plugins, monkeypatch: pytest.MonkeyPatch) -> str:
    """Make the example importable from the source tree and declare it as an installed plugin."""
    monkeypatch.syspath_prepend(str(EXAMPLE_ROOT))
    fake_plugins.declare(EXAMPLE_PLUGIN, 'evalscope_example_plugin', distribution='evalscope-example-plugin', version='0.1.0')
    for name in ('http_proxy', 'https_proxy', 'all_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'):
        monkeypatch.delenv(name, raising=False)
    return EXAMPLE_PLUGIN


@pytest.fixture
def arith_endpoint(example_plugin: str) -> Iterator[str]:
    import importlib.util
    from http.server import ThreadingHTTPServer

    # Load the server file on its own: importing it through the package would run the plugin's
    # registrations before ``load_plugins`` does, hiding them from the run record.
    spec = importlib.util.spec_from_file_location('_example_arith_server', EXAMPLE_ROOT / 'evalscope_example_plugin' / 'server.py')
    server_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server_module)

    server = ThreadingHTTPServer(('127.0.0.1', 0), server_module.ArithHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_address[1]}/v1'
    finally:
        server.shutdown()
        server.server_close()


def test_example_plugin_runs_an_evaluation(example_plugin: str, arith_endpoint: str, tmp_path: Path) -> None:
    from evalscope.run import run_task

    result = run_task(
        TaskConfig(
            plugins=[example_plugin],
            eval_type='example_arith_api',
            model='arith-demo',
            api_url=arith_endpoint,
            datasets=['example_arith'],
            limit=5,
            work_dir=str(tmp_path),
            no_timestamp=True,
        )
    )

    report = result['example_arith']
    assert report.metrics[0].name.startswith('example_numeric_match')
    assert report.metrics[0].score == 1.0
    predictions = (tmp_path / 'predictions' / 'arith-demo' / 'example_arith_default.jsonl').read_text().splitlines()
    first = json.loads(predictions[0])
    assert json.loads(first['model_output']['metadata']['raw_response'])['text'].startswith('The answer is')
    snapshot = yaml_to_dict(str(tmp_path / 'configs' / 'task_config.yaml'))
    assert snapshot['plugin_packages'][0]['distribution'] == 'evalscope-example-plugin'
    assert snapshot['plugin_packages'][0]['version'] == '0.1.0'


def test_example_plugin_runs_a_perf_benchmark(example_plugin: str, arith_endpoint: str, tmp_path: Path) -> None:
    from evalscope.perf.main import run_perf_benchmark

    results = run_perf_benchmark(
        PerfArguments(
            plugins=[example_plugin],
            api='example_arith',
            dataset='example_arith_prompts',
            model='arith-demo',
            url=f'{arith_endpoint}/arith',
            parallel=[1],
            number=[4],
            outputs_dir=str(tmp_path),
            no_test_connection=True,
        )
    )

    [run] = results.values()
    assert run['metrics'].succeed_requests == 4
    [args_file] = list(tmp_path.rglob('benchmark_args.json'))
    record = json.loads(args_file.read_text())
    assert record['plugin_packages'][0]['registrations']['perf_api'] == ['example_arith']

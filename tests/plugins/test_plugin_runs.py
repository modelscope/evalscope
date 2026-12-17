# Copyright (c) Alibaba, Inc. and its affiliates.
"""Running with plugins loaded at process startup: run records, cache identity across plugin
upgrades, and end-to-end runs of the example plugin in ``examples/plugins``."""

import json
import os
import shutil
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
from typing import Iterator

import pytest

from evalscope import plugins
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig, parse_task_config
from evalscope.evaluation_versioning import (
    ResolvedBenchmarkDependency,
    ResolvedBenchmarkSpec,
    _registry_references,
    build_benchmark_identity,
)
from evalscope.plugins import load_plugins, plugin_identities_used_by
from evalscope.run import run_task
from evalscope.utils.io_utils import yaml_to_dict

from .conftest import full_plugin_source


def _config(**overrides: object) -> TaskConfig:
    return TaskConfig(**{'model': 'dummy', 'eval_type': 'mock_llm', 'datasets': ['gsm8k'], **overrides})


def _spec(config: TaskConfig) -> ResolvedBenchmarkSpec:
    return ResolvedBenchmarkSpec.from_adapter(get_benchmark(config.datasets[0], config), config)


def _fingerprint(config: TaskConfig) -> str:
    return build_benchmark_identity(_spec(config), 'v1.0', config).fingerprint


def _keyed_plugins(config: TaskConfig) -> list:
    return [plugin['name'] for plugin in plugin_identities_used_by(_registry_references(_spec(config), config))]


def test_run_records_the_loaded_plugins(fake_plugins, tmp_path: Path) -> None:
    prefix = fake_plugins.prefix
    fake_plugins.install('company-audit', full_plugin_source(prefix), distribution='company-audit', version='0.4.2')
    load_plugins(['company-audit'])

    _config(eval_type=f'{prefix}_model_api', datasets=[f'{prefix}_benchmark']).dump_yaml(str(tmp_path))

    snapshot = yaml_to_dict(str(tmp_path / 'task_config.yaml'))
    [record] = snapshot['plugin_packages']
    assert record['name'] == 'company-audit'
    assert record['distribution'] == 'company-audit'
    assert record['version'] == '0.4.2'
    assert record['registrations']['model_api'] == [f'{prefix}_model_api']
    # The recorded snapshot can be re-run as a config; the generated record is not an input field.
    assert parse_task_config(snapshot).eval_type == f'{prefix}_model_api'


def test_run_without_plugins_records_none(fake_plugins, tmp_path: Path) -> None:
    _config().dump_yaml(str(tmp_path))

    snapshot = yaml_to_dict(str(tmp_path / 'task_config.yaml'))
    assert 'plugin_packages' not in snapshot
    assert _keyed_plugins(_config()) == []


@pytest.mark.parametrize('use', ['eval_type', 'judge', 'datasets', 'metric_list'])
def test_cache_identity_keys_only_the_plugins_a_run_uses(
    fake_plugins, monkeypatch: pytest.MonkeyPatch, use: str
) -> None:
    prefix = fake_plugins.prefix
    fake_plugins.install('company-audit', full_plugin_source(prefix), version='0.4.2')
    unrelated = _config()
    without_plugin = _fingerprint(unrelated)

    load_plugins(['company-audit'])

    # A run that uses nothing from the plugin keeps its identity, so its cache stays usable.
    assert _fingerprint(unrelated) == without_plugin
    uses_plugin = {
        'eval_type': _config(eval_type=f'{prefix}_model_api'),
        'judge': _config(judge={'models': [{'model_id': 'judge', 'eval_type': f'{prefix}_model_api'}]}),
        'datasets': _config(datasets=[f'{prefix}_benchmark']),
        'metric_list': _config(dataset_args={'gsm8k': {'metric_list': [{f'{prefix}_metric': {}}]}}),
    }[use]
    assert _keyed_plugins(uses_plugin) == ['company-audit']

    # Only the run that uses the plugin is invalidated by an upgrade.
    before_upgrade = _fingerprint(uses_plugin)
    upgraded = plugins._loaded['company-audit'].model_copy(update={'version': '0.5.0'})
    monkeypatch.setitem(plugins._loaded, 'company-audit', upgraded)
    assert _fingerprint(uses_plugin) != before_upgrade
    assert _fingerprint(unrelated) == without_plugin


def test_cache_identity_ignores_plugin_names_the_run_does_not_look_up(fake_plugins) -> None:
    # Each name also appears in the run's config: as a field name, the model name, a dataset
    # name or an unselected kind. None of them is a lookup in the registry the plugin wrote to.
    fake_plugins.install(
        'unrelated',
        """
from evalscope.api.registry import register_agent_tool, register_filter, register_metric, register_model_api
from evalscope.api.tool import ToolInfo


@register_agent_tool('model', ToolInfo(name='model', description='An unrelated tool.'))
async def model_tool(*args, **kwargs):
    return None


register_metric('limit')(object)
register_model_api('dummy')(object)
register_filter('gsm8k')(object)
""",
    )
    config = _config(agent_config={'mode': 'native', 'tools': ['bash']})
    without_plugin = _fingerprint(config)

    [plugin] = load_plugins(['unrelated'])

    assert plugin.registrations['agent_tool'] == ['model']
    assert _keyed_plugins(config) == []
    assert _fingerprint(config) == without_plugin
    # The same tool is keyed once the run selects it.
    assert _keyed_plugins(_config(agent_config={'mode': 'native', 'tools': ['model']})) == ['unrelated']


def test_cache_identity_keys_components_selected_by_benchmark_defaults(fake_plugins) -> None:
    # The benchmark comes from one plugin and its default metric from another; the task config
    # names only the benchmark.
    prefix = fake_plugins.prefix
    source = full_plugin_source(prefix)
    metric = f"@register_metric(name='{prefix}_metric')"
    fake_plugins.install('bench', source.replace(metric, f"@register_metric(name='{prefix}_unused')"))
    fake_plugins.install(
        'metric', f"from evalscope.api.registry import register_metric\nregister_metric('{prefix}_metric')(object)\n"
    )
    load_plugins(['metric', 'bench'])

    assert _keyed_plugins(_config(datasets=[f'{prefix}_benchmark'])) == ['bench', 'metric']


def test_cache_identity_keys_plugins_used_by_member_benchmarks(fake_plugins) -> None:
    prefix = fake_plugins.prefix
    fake_plugins.install('company-audit', full_plugin_source(prefix))
    load_plugins(['company-audit'])
    config = _config()
    member = _spec(_config(datasets=[f'{prefix}_benchmark']))
    composite = _spec(config).model_copy(
        update={'dependencies': {member.name: ResolvedBenchmarkDependency(evaluation_version='v1.0', benchmark=member)}}
    )

    assert plugin_identities_used_by(_registry_references(composite, config))[0]['name'] == 'company-audit'


def test_cache_identity_references_use_tracked_registry_kinds() -> None:
    config = _config(agent_config={'mode': 'native'})
    tracked = {kind for kind, _ in plugins._tracked_registries()}
    references = set(_registry_references(_spec(config), config))

    assert references <= tracked
    # A new registry must be added to the references or listed here as not affecting the cache.
    # ``agent_tool_info`` mirrors ``agent_tool``; trace providers only feed the analysis report.
    assert tracked - references == {'agent_tool_info', 'trace_signal_provider'}


def test_cache_identity_does_not_depend_on_plugin_order(fake_plugins) -> None:
    prefix = fake_plugins.prefix
    for name in ('beta', 'alpha'):
        fake_plugins.install(
            name, f"from evalscope.api.registry import register_filter\nregister_filter('{prefix}_{name}')(object)\n"
        )
    load_plugins(['beta', 'alpha'])

    config = _config(dataset_args={'gsm8k': {'filters': {f'{prefix}_beta': None, f'{prefix}_alpha': None}}})
    assert _keyed_plugins(config) == ['alpha', 'beta']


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
    load_plugins(['runner-plugin'])

    config = _config(agent_config={'mode': 'external', 'framework': f'{prefix}-runner'})

    assert config.agent_config.framework == f'{prefix}-runner'
    assert _keyed_plugins(config) == ['runner-plugin']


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
from evalscope.plugins import load_plugins

work_dir, use_cache = sys.argv[1], sys.argv[2] or None
BEFORE_LOADING
load_plugins(['versioned'])
try:
    result = run_task(TaskConfig(
        eval_type='versioned_api', model='versioned-model',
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


def _run_versioned(root: Path, work_dir: Path, before_loading: str, use_cache: bool = False) -> dict:
    """Run one evaluation in a fresh interpreter, as a teammate would after upgrading.

    ``before_loading`` is a statement the script runs right before ``load_plugins``.
    """
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join([str(root), os.environ.get('PYTHONPATH', '')])}
    script = textwrap.dedent(RUN_SCRIPT).replace('BEFORE_LOADING', before_loading)
    result = subprocess.run(
        [sys.executable, '-c', script, str(work_dir), str(work_dir) if use_cache else ''],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


def _recorded_plugin(work_dir: Path) -> dict:
    snapshot = yaml_to_dict(str(work_dir / 'configs' / 'task_config.yaml'))
    [record] = snapshot['plugin_packages']
    return record


def _recorded_plugin_version(work_dir: Path) -> str:
    return _recorded_plugin(work_dir)['version']


# A script may import the plugin's module itself before enabling the plugin. Python then does not
# run the module again, and the plugin must still own what it registered.
@pytest.mark.parametrize(
    'before_loading',
    ['', 'import versioned_plugin_module'],
    ids=['plugin_loaded_first', 'module_imported_first'],
)
def test_plugin_upgrade_requires_fresh_predictions(tmp_path: Path, before_loading: str) -> None:
    root = tmp_path / 'site'
    (root / 'versioned_data').mkdir(parents=True)
    (root / 'versioned_data' / 'test.jsonl').write_text(
        json.dumps({'question': 'What is 2 + 2?', 'answer': '4'}) + '\n', encoding='utf-8'
    )
    cached_run, fresh_run = tmp_path / 'v1-run', tmp_path / 'v2-run'

    _install_versioned(root, '1.0.0', answer='4')
    assert _run_versioned(root, cached_run, before_loading) == {'score': 1.0}
    assert _recorded_plugin_version(cached_run) == '1.0.0'
    assert _recorded_plugin(cached_run)['registrations'] == {
        'benchmark': ['versioned_bench'],
        'model_api': ['versioned_api'],
    }

    _install_versioned(root, '2.0.0', answer='5')
    resumed = _run_versioned(root, cached_run, before_loading, use_cache=True)

    # Resuming 1.0 predictions under 2.0 is refused, and the run keeps recording 1.0.
    assert 'error' in resumed, f'1.0.0 predictions were reused under 2.0.0: {resumed}'
    assert 'Cannot reuse cache for versioned_bench' in resumed['error']
    assert _recorded_plugin_version(cached_run) == '1.0.0'

    assert _run_versioned(root, fresh_run, before_loading) == {'score': 0.0}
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
    from http.server import ThreadingHTTPServer

    # Starting the toy endpoint in-process imports the plugin's package, which registers its
    # components before ``load_plugins`` runs. The run record and cache identity still name them.
    from evalscope_example_plugin.server import ArithHandler

    server = ThreadingHTTPServer(('127.0.0.1', 0), ArithHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_address[1]}/v1'
    finally:
        server.shutdown()
        server.server_close()


def _example_config(endpoint: str, work_dir: Path) -> TaskConfig:
    return TaskConfig(
        eval_type='example_arith_api',
        model='arith-demo',
        api_url=endpoint,
        datasets=['example_arith'],
        limit=5,
        work_dir=str(work_dir),
        no_timestamp=True,
    )


def test_example_plugin_runs_an_evaluation(example_plugin: str, arith_endpoint: str, tmp_path: Path) -> None:
    load_plugins([example_plugin])
    result = run_task(_example_config(arith_endpoint, tmp_path))

    report = result['example_arith']
    assert report.metrics[0].name.startswith('example_numeric_match')
    assert report.metrics[0].score == 1.0
    predictions = (tmp_path / 'predictions' / 'arith-demo' / 'example_arith_default.jsonl').read_text().splitlines()
    first = json.loads(predictions[0])
    assert json.loads(first['model_output']['metadata']['raw_response'])['text'].startswith('The answer is')
    snapshot = yaml_to_dict(str(tmp_path / 'configs' / 'task_config.yaml'))
    assert snapshot['plugin_packages'][0]['distribution'] == 'evalscope-example-plugin'
    assert snapshot['plugin_packages'][0]['version'] == '0.1.0'
    assert snapshot['plugin_packages'][0]['registrations'] == {
        'benchmark': ['example_arith'],
        'metric': ['example_numeric_match'],
        'model_api': ['example_arith_api'],
    }


def test_later_runs_in_the_process_record_the_loaded_plugin(
    example_plugin: str, arith_endpoint: str, tmp_path: Path
) -> None:
    # Registrations cannot be undone, so a second run in the same process still uses the plugin's
    # benchmark; its record and cache identity must say so.
    load_plugins([example_plugin])
    first, second = tmp_path / 'first', tmp_path / 'second'
    run_task(_example_config(arith_endpoint, first))
    run_task(_example_config(arith_endpoint, second))

    snapshots = [yaml_to_dict(str(run / 'configs' / 'task_config.yaml')) for run in (first, second)]
    for snapshot in snapshots:
        assert [record['version'] for record in snapshot['plugin_packages']] == ['0.1.0']
    fingerprints = [snapshot['evaluation_identity']['benchmarks']['example_arith']['fingerprint'] for snapshot in snapshots]
    assert fingerprints[0] == fingerprints[1]

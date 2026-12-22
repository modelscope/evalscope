# Copyright (c) Alibaba, Inc. and its affiliates.
"""Opt-in loading of plugins declared in the ``evalscope.plugins`` entry point group."""

import argparse
import importlib
import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest

from evalscope import plugins
from evalscope.api import registry
from evalscope.api.registry import (
    AGENT_TOOL_INFO_REGISTRY,
    AGENT_TOOL_REGISTRY,
    BENCHMARK_REGISTRY,
    METRIC_REGISTRY,
    MODEL_APIS,
    TRACE_SIGNAL_PROVIDER_REGISTRY,
)
from evalscope.arguments import check_eval_type
from evalscope.plugins import (
    PluginConflictError,
    PluginLoadError,
    PluginNotFoundError,
    add_plugin_argument,
    available_plugins,
    load_plugins,
    plugin_identities_used_by,
)

from .conftest import full_plugin_source


def test_installed_plugin_is_imported_only_when_enabled(fake_plugins) -> None:
    prefix = fake_plugins.prefix
    module = fake_plugins.install('company-audit', full_plugin_source(prefix), distribution='company-audit', version='0.4.2')

    installed = {info.name: info for info in available_plugins()}
    assert installed['company-audit'].distribution == 'company-audit'
    assert installed['company-audit'].version == '0.4.2'
    assert module not in sys.modules
    assert f'{prefix}_model_api' not in MODEL_APIS

    [info] = load_plugins(['company-audit'])

    assert module in sys.modules
    assert info.distribution == 'company-audit' and info.version == '0.4.2' and info.module == module
    assert info.registrations == {
        'benchmark': [f'{prefix}_benchmark'],
        'model_api': [f'{prefix}_model_api'],
        'metric': [f'{prefix}_metric'],
    }
    assert f'{prefix}_model_api' in MODEL_APIS
    assert f'{prefix}_metric' in METRIC_REGISTRY
    assert BENCHMARK_REGISTRY.is_registered(f'{prefix}_benchmark')


def test_other_installed_plugins_stay_unloaded(fake_plugins) -> None:
    enabled = fake_plugins.install('enabled', 'ENABLED = True\n')
    skipped = fake_plugins.install('skipped', 'raise RuntimeError("must not be imported")\n')

    load_plugins(['enabled'])

    assert enabled in sys.modules
    assert skipped not in sys.modules
    assert [info.name for info in plugins.loaded_plugins()] == ['enabled']


def test_loading_is_idempotent_and_thread_safe(fake_plugins) -> None:
    prefix = fake_plugins.prefix
    # Re-running the registrations would raise, so a second import would surface as a conflict.
    fake_plugins.install('once', f"from evalscope.api.registry import register_model_api\nregister_model_api('{prefix}_once')(object)\n")
    errors = []

    def load() -> None:
        try:
            load_plugins(['once'])
        except Exception as e:  # pragma: no cover - reported through the assertion below
            errors.append(e)

    threads = [threading.Thread(target=load) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert load_plugins(['once', 'once'])[0].registrations == {'model_api': [f'{prefix}_once']}


def test_unknown_plugin_lists_installed_ones(fake_plugins) -> None:
    fake_plugins.install('company-audit', 'X = 1\n')

    with pytest.raises(PluginNotFoundError, match="Plugin 'missing' is not installed.*company-audit"):
        load_plugins(['missing'])


def test_import_failure_is_reported_and_rolled_back(fake_plugins) -> None:
    prefix = fake_plugins.prefix
    module = fake_plugins.install(
        'broken',
        f"""
from evalscope.api.registry import register_model_api

register_model_api('{prefix}_partial')(object)
raise RuntimeError('missing provider SDK')
""",
        distribution='broken-plugin',
        version='9.9.9',
    )

    with pytest.raises(PluginLoadError) as excinfo:
        load_plugins(['broken'])

    message = str(excinfo.value)
    assert "plugin 'broken' (broken-plugin 9.9.9" in message
    assert 'RuntimeError: missing provider SDK' in message
    assert not isinstance(excinfo.value, PluginConflictError)
    assert f'{prefix}_partial' not in MODEL_APIS
    assert module not in sys.modules
    assert plugins.loaded_plugins() == []


TOOL_PLUGIN = """
from evalscope.api.registry import register_agent_tool, register_trace_signal_provider
from evalscope.api.tool import ToolInfo


@register_agent_tool('{name}_tool', info=ToolInfo(name='{name}_tool', description='A fake tool.'))
async def run(call, env):
    return None


@register_trace_signal_provider('{name}_bench')
class FakeTraceSignalProvider:
    pass
"""


def test_every_registry_in_the_registry_module_is_tracked() -> None:
    tracked = dict(plugins._tracked_registries())
    expected = [value for value in vars(registry).values() if isinstance(value, registry.Registry)]
    expected.append(AGENT_TOOL_INFO_REGISTRY)
    assert sorted(map(id, tracked.values())) == sorted(map(id, expected))
    assert tracked['agent_tool_info'] is AGENT_TOOL_INFO_REGISTRY
    assert tracked['trace_signal_provider'] is TRACE_SIGNAL_PROVIDER_REGISTRY


def test_preimported_tool_schema_belongs_to_its_handler_even_with_a_same_named_model(fake_plugins) -> None:
    name = fake_plugins.prefix
    fake_plugins.install('model', _model_api_source(f'{name}_tool'))
    load_plugins('model')
    module = fake_plugins.install('tools', TOOL_PLUGIN.replace('{name}', name))
    importlib.import_module(module)

    [tools] = load_plugins('tools')
    assert tools.registrations['agent_tool_info'] == [f'{name}_tool']


def test_agent_tool_info_and_trace_providers_are_recorded_and_rolled_back(fake_plugins) -> None:
    ok, broken = fake_plugins.module_name('ok'), fake_plugins.module_name('broken')
    fake_plugins.install('tools-ok', TOOL_PLUGIN.replace('{name}', ok))
    fake_plugins.install('tools-broken', TOOL_PLUGIN.replace('{name}', broken) + "raise RuntimeError('boom')\n")

    [info] = load_plugins(['tools-ok'])
    assert info.registrations == {
        'agent_tool': [f'{ok}_tool'],
        'agent_tool_info': [f'{ok}_tool'],
        'trace_signal_provider': [f'{ok}_bench'],
    }

    with pytest.raises(PluginLoadError, match='boom'):
        load_plugins(['tools-broken'])
    assert f'{broken}_tool' not in AGENT_TOOL_REGISTRY
    assert f'{broken}_tool' not in AGENT_TOOL_INFO_REGISTRY
    assert f'{broken}_bench' not in TRACE_SIGNAL_PROVIDER_REGISTRY
    assert f'{ok}_tool' in AGENT_TOOL_INFO_REGISTRY


@pytest.mark.parametrize(
    'source, expected',
    [
        ("from evalscope.api.registry import register_model_api\nregister_model_api('openai_api')(object)\n",
         "Model API 'openai_api' is already registered"),
        ("from evalscope.api.registry import register_metric\nregister_metric(name='acc')(object)\n",
         "Metric 'acc' is already registered"),
    ],
    ids=['model-api', 'metric'],
)
def test_name_conflict_with_builtin_is_rejected(fake_plugins, source: str, expected: str) -> None:
    fake_plugins.install('clashing', source, distribution='clashing-plugin', version='1.0.0')

    with pytest.raises(PluginConflictError, match=expected) as excinfo:
        load_plugins(['clashing'])

    assert "plugin 'clashing' (clashing-plugin 1.0.0" in str(excinfo.value)
    assert MODEL_APIS['openai_api'].__module__.startswith('evalscope.')
    assert METRIC_REGISTRY['acc'].__module__.startswith('evalscope.')


def test_benchmark_conflict_with_builtin_is_rejected(fake_plugins) -> None:
    fake_plugins.install(
        'clashing',
        """
from evalscope.api.benchmark import BenchmarkMeta, DefaultDataAdapter
from evalscope.api.registry import register_benchmark

@register_benchmark(BenchmarkMeta(name='gsm8k', dataset_id='unused'))
class Shadow(DefaultDataAdapter):
    pass
""",
    )

    with pytest.raises(PluginConflictError, match='Benchmark gsm8k already registered'):
        load_plugins(['clashing'])


def test_failed_plugin_keeps_builtin_benchmark_it_imported(fake_plugins, tmp_path: Path) -> None:
    fake_plugins.install(
        'imports-gsm8k',
        """
from evalscope.benchmarks.gsm8k.gsm8k_adapter import GSM8KAdapter  # registers the built-in gsm8k

raise RuntimeError('plugin setup failed')
""",
    )
    # A fresh interpreter, so that the plugin import is what materializes gsm8k.
    script = textwrap.dedent(
        """
        from evalscope import plugins
        from evalscope.api.registry import BENCHMARK_REGISTRY, get_benchmark

        assert not BENCHMARK_REGISTRY.is_materialized('gsm8k')
        try:
            plugins.load_plugins(['imports-gsm8k'])
        except plugins.PluginLoadError as e:
            assert 'plugin setup failed' in str(e), e
        else:
            raise AssertionError('the plugin should fail to load')

        adapter = get_benchmark('gsm8k')
        sample = adapter.record_to_sample({'question': 'What is 2 + 3?', 'answer': '2 + 3 = 5\\n#### 5'})
        assert sample.target == '5', sample.target
        print('builtin benchmark usable')
        """
    )
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join([str(tmp_path), os.environ.get('PYTHONPATH', '')])}

    result = subprocess.run([sys.executable, '-c', script], cwd=tmp_path, env=env, capture_output=True, text=True)

    assert result.returncode == 0, result.stderr[-4000:]
    assert 'builtin benchmark usable' in result.stdout


def test_name_conflict_between_plugins_is_rejected(fake_plugins) -> None:
    prefix = fake_plugins.prefix
    source = f"from evalscope.api.registry import register_model_api\nregister_model_api('{prefix}_shared')(type('P', (), {{}}))\n"
    fake_plugins.install('first', source, distribution='first-plugin')
    fake_plugins.install('second', source, distribution='second-plugin')

    load_plugins(['first'])
    with pytest.raises(PluginConflictError, match=f"Model API '{prefix}_shared' is already registered"):
        load_plugins(['second'])

    assert MODEL_APIS[f'{prefix}_shared'].__module__ == fake_plugins.module_name('first')


def test_entry_point_name_provided_twice_is_ambiguous(fake_plugins) -> None:
    fake_plugins.install('dup', 'X = 1\n', distribution='dist-a')
    fake_plugins.install('dup', 'X = 2\n', distribution='dist-b', module=fake_plugins.module_name('other'))

    with pytest.raises(PluginLoadError, match="'dup' is provided by more than one distribution"):
        load_plugins(['dup'])


def test_plugin_flag_accepts_repeats_and_lists() -> None:
    parser = argparse.ArgumentParser()
    add_plugin_argument(parser)

    assert parser.parse_args([]).plugins is None
    assert parser.parse_args(['--plugin', 'a', '--plugin', 'b', 'c']).plugins == ['a', 'b', 'c']


def test_eval_type_accepts_model_api_registered_by_enabled_plugin(fake_plugins) -> None:
    prefix = fake_plugins.prefix
    fake_plugins.install('company-audit', full_plugin_source(prefix))

    with pytest.raises(ValueError, match='invalid choice'):
        check_eval_type(f'{prefix}_model_api')
    load_plugins(['company-audit'])
    check_eval_type(f'{prefix}_model_api')
    check_eval_type('openai_api')
    check_eval_type(None)


@pytest.mark.parametrize(
    'names, message',
    [
        ([''], 'non-empty strings'),
        (['  '], 'non-empty strings'),
        ([1], 'non-empty strings'),
        (1, 'a string or a list of strings'),
        ({'company-audit': True}, 'a string or a list of strings'),
    ],
)
def test_invalid_plugin_names_are_rejected(names, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_plugins(names)


# --- Names registered before ``load_plugins`` ran

MODEL_API_MODULE = """
from evalscope.api.registry import register_model_api


@register_model_api('{name}')
class FakeModelAPI:
    pass
"""


def _model_api_source(name: str) -> str:
    return MODEL_API_MODULE.replace('{name}', name)


def _write_package(root: Path, package: str, modules: dict, *, namespace: bool = False) -> None:
    """Write a package with the given submodules; a namespace package has no ``__init__``."""
    (root / package).mkdir()
    if not namespace:
        (root / package / '__init__.py').write_text('', encoding='utf-8')
    for name, source in modules.items():
        (root / package / f'{name}.py').write_text(source, encoding='utf-8')
    importlib.invalidate_caches()


def test_module_imported_before_loading_keeps_its_registrations(fake_plugins) -> None:
    prefix = fake_plugins.prefix
    module = fake_plugins.install('company-audit', full_plugin_source(prefix))
    # Python runs the module only once, so ``load_plugins`` sees no new registration.
    importlib.import_module(module)

    [info] = load_plugins(['company-audit'])

    assert info.registrations == {
        'benchmark': [f'{prefix}_benchmark'],
        'model_api': [f'{prefix}_model_api'],
        'metric': [f'{prefix}_metric'],
    }


def test_submodule_imported_before_loading_keeps_its_registrations(fake_plugins) -> None:
    package = fake_plugins.module_name('package')
    early, late = f'{package}_early', f'{package}_late'
    _write_package(
        fake_plugins.root,
        package,
        {'early': _model_api_source(early), 'late': _model_api_source(late), 'plugin': 'from . import early, late\n'},
    )
    fake_plugins.declare('packaged', f'{package}.plugin', distribution='packaged-plugin', version='1.0.0')
    importlib.import_module(f'{package}.early')

    [info] = load_plugins(['packaged'])

    assert info.registrations == {'model_api': [early, late]}


def test_plugin_imported_by_another_plugin_keeps_its_registrations(fake_plugins) -> None:
    inner_api, outer_api = fake_plugins.module_name('inner_api'), fake_plugins.module_name('outer_api')
    inner_module = fake_plugins.install('inner', _model_api_source(inner_api), distribution='inner-plugin')
    fake_plugins.install('outer', f'import {inner_module}\n' + _model_api_source(outer_api), distribution='outer-plugin')

    outer, inner = load_plugins(['outer', 'inner'])

    # The outer import registered both names, and the inner plugin still owns its own: a run that
    # selects it is keyed on the versions of both plugins.
    assert outer.registrations == {'model_api': sorted([inner_api, outer_api])}
    assert inner.registrations == {'model_api': [inner_api]}
    assert [plugin['name'] for plugin in plugin_identities_used_by({'model_api': {inner_api}})] == ['inner', 'outer']
    assert [plugin['name'] for plugin in plugin_identities_used_by({'model_api': {outer_api}})] == ['outer']


def test_names_registered_outside_the_plugin_package_are_not_claimed(fake_plugins) -> None:
    prefix = fake_plugins.prefix
    # A registration made by the caller's own module, which is not a plugin.
    script = fake_plugins.module_name('script')
    (fake_plugins.root / f'{script}.py').write_text(_model_api_source(f'{script}_api'), encoding='utf-8')
    # Two plugins that share a namespace package and nothing else.
    namespace = fake_plugins.module_name('namespace')
    one, two = f'{namespace}_one', f'{namespace}_two'
    _write_package(
        fake_plugins.root, namespace, {'one': _model_api_source(one), 'two': _model_api_source(two)}, namespace=True
    )
    fake_plugins.declare('one', f'{namespace}.one', distribution='one-plugin', version='1.0.0')
    fake_plugins.declare('two', f'{namespace}.two', distribution='two-plugin', version='1.0.0')
    fake_plugins.install('company-audit', full_plugin_source(prefix))
    importlib.import_module(script)
    importlib.import_module(f'{namespace}.two')

    audit, first = load_plugins(['company-audit', 'one'])

    assert audit.registrations == {
        'benchmark': [f'{prefix}_benchmark'],
        'model_api': [f'{prefix}_model_api'],
        'metric': [f'{prefix}_metric'],
    }
    assert first.registrations == {'model_api': [one]}
    [second] = load_plugins(['two'])
    assert second.registrations == {'model_api': [two]}
    assert plugin_identities_used_by({'model_api': {f'{script}_api'}}) == []


def test_failed_load_keeps_names_registered_before_it(fake_plugins) -> None:
    package = fake_plugins.module_name('package')
    early, partial = f'{package}_early', f'{package}_partial'
    _write_package(
        fake_plugins.root,
        package,
        {
            'early': _model_api_source(early),
            'plugin': 'from . import early\n' + _model_api_source(partial) + "raise RuntimeError('boom')\n",
        },
    )
    fake_plugins.declare('packaged', f'{package}.plugin', distribution='packaged-plugin', version='1.0.0')
    importlib.import_module(f'{package}.early')

    with pytest.raises(PluginLoadError, match='boom'):
        load_plugins(['packaged'])

    # Only what the failed import registered is undone: the caller's earlier import stays usable.
    assert early in MODEL_APIS
    assert partial not in MODEL_APIS

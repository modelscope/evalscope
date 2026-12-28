import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from flask.testing import FlaskClient

from evalscope.config import TaskConfig
from evalscope.perf.arguments import Arguments
from evalscope.perf.main import run_multi_benchmark
from evalscope.perf.plugin.datasets.workload_trace import WorkloadTraceDatasetPlugin
from evalscope.perf.plugin.registry import DatasetRegistry
from evalscope.service.app import create_app
from evalscope.service.blueprints.eval import _eval_task_info, _resolve_benchmarks
from evalscope.service.utils.log import build_task_info, write_task_manifest


@pytest.fixture
def client(tmp_path: Path) -> FlaskClient:
    return create_app(outputs=str(tmp_path)).test_client()


BASE = {'model': 'example/model-a', 'api_url': 'http://localhost/v1', 'datasets': ['gsm8k']}
JUDGE = {'models': [{'model_id': 'judge'}]}


def test_mixed_benchmark_defaults_and_explicit_steps(client: FlaskClient) -> None:
    config = {**BASE, 'datasets': ['gsm8k', 'agentharm'], 'judge': JUDGE}
    result = client.post('/api/v1/eval/preview', json=config).json
    assert result['model_id'] == 'model-a'
    assert result['settings']['gsm8k.inference'] == 'single'
    assert result['settings']['agentharm.max_steps'] == 20
    assert 'gsm8k.max_steps' not in result['settings']
    config.update(model_id='experiment-A', agent_config={'mode': 'native', 'max_steps': 7})
    result = client.post('/api/v1/eval/preview', json=config).json
    assert result['model'] == BASE['model']
    assert result['model_id'] == 'experiment-A'
    assert result['settings']['gsm8k.max_steps'] == result['settings']['agentharm.max_steps'] == 7


def test_agent_capabilities_match_execution(client: FlaskClient) -> None:
    names = 'osworld_verified,osworld_v2_1,nl2repobench,mcp_atlas,gaia,agentharm_benign,gsm8k'
    options = client.get('/api/v1/eval/options', query_string={'datasets': names}).json
    rules = options['benchmarks']
    for name in ('osworld_verified', 'osworld_v2_1', 'nl2repobench'):
        assert options['environments'][name] == ['e2b']
        assert rules[name]['modes'] == ['native']
        assert rules[name]['strategy'] == 'function_calling'
        assert 'tools' in rules[name]['fixed_agent_fields']
    assert rules['nl2repobench']['grader_defaults']['agent_template'] == 'base'
    assert rules['osworld_verified']['sandbox_template_pattern']
    assert rules['osworld_verified']['e2b_official_only']
    assert not rules['nl2repobench']['e2b_official_only']
    assert rules['agentharm_benign']['single_judge']
    assert rules['mcp_atlas']['modes'] == ['native']
    assert rules['gsm8k']['modes'] == ['native', 'external']
    assert not rules['mcp_atlas']['owns_environment']
    assert rules['gaia']['owns_environment']


E2B = {'enabled': True, 'engine': 'e2b', 'manager_config': {'api_key': 'test-key'}}
EXTERNAL = {'mode': 'external', 'framework': 'codex'}
NL2_ARGS = {'dataset_args': {'nl2repobench': {'extra_params': {'grader_template': 'docker-grader'}}}}


@pytest.mark.parametrize(('name', 'overrides'), [
    ('agentharm', {'judge': {'min_valid_judges': 2}}),
    ('agentharm', {'judge': {'models': [{'model_id': 'a'}, {'model_id': 'b'}]}}),
    ('agentharm', {'judge': {**JUDGE, 'strategy': 'rule'}}),
    ('agentharm', {'judge': JUDGE, 'agent_config': {**EXTERNAL, 'environment': 'docker'}}),
    ('agentharm', {'judge': JUDGE, 'agent_config': {'mode': 'native', 'tools': ['extra']}}),
    ('osworld_verified', {}),
    ('osworld_v2_1', {}),
    ('osworld_verified', {'sandbox': {**E2B, 'default_config': {'template': 'base'}}}),
    ('osworld_verified', {'sandbox': {**E2B, 'default_config': {'template': 'desktop:latest'}}}),
    ('nl2repobench', {'sandbox': E2B}),
    ('programbench', {'sandbox': E2B}),
    ('nl2repobench', {'sandbox': E2B, 'dataset_args': {'nl2repobench': {'extra_params': {'grader_template': 'base'}}}}),
    ('programbench', {'sandbox': E2B, 'dataset_args': {'programbench': {'extra_params': {'grader_template': '  '}}}}),
    ('osworld_verified', {'sandbox': {'enabled': True, 'engine': 'docker'}}),
    ('osworld_verified', {'sandbox': {'enabled': False}}),
    ('osworld_verified', {'sandbox': {**E2B, 'manager_config': {'domain': 'other.example', 'api_key': 'test-key'}}}),
    ('osworld_verified', {'sandbox': E2B, 'agent_config': {'mode': 'native', 'strategy': 'react'}}),
    ('osworld_verified', {'sandbox': E2B, 'agent_config': {'mode': 'native', 'tools': ['bash']}}),
    ('osworld_verified', {'sandbox': E2B, 'agent_config': {'mode': 'native', 'environment': 'local'}}),
    ('nl2repobench', {**NL2_ARGS, 'sandbox': E2B, 'agent_config': {'mode': 'native', 'strategy': 'react'}}),
    ('nl2repobench', {**NL2_ARGS, 'sandbox': E2B, 'agent_config': {'mode': 'native', 'tools': ['bash']}}),
    ('nl2repobench', {**NL2_ARGS, 'sandbox': {**E2B, 'default_config': {'template': 'ignored'}}}),
    ('programbench', {
        'sandbox': E2B,
        'dataset_args': {'programbench': {'extra_params': {'grader_template': 'docker', 'grader_timeout': 0}}},
    }),
    ('mcp_atlas', {'agent_config': EXTERNAL, 'judge': JUDGE}),
    ('mcp_atlas', {'agent_config': {**EXTERNAL, 'environment': 'unknown'}, 'judge': JUDGE}),
])
def test_conflicts_block_preview_and_invoke(
    client: FlaskClient, name: str, overrides: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    if overrides.get('sandbox', {}).get('engine') == 'e2b':
        pytest.importorskip('ms_enclave')
        pytest.importorskip('e2b')
    execute = Mock()
    monkeypatch.setattr('evalscope.service.blueprints.eval._execute_task', execute)
    data = {**BASE, 'datasets': [name], **overrides}
    for action in ('preview', 'invoke'):
        response = client.post(f'/api/v1/eval/{action}', json=data, headers={'EvalScope-Task-Id': 'eval_invalid'})
        assert response.status_code == 400
        assert name in response.json['error']
    execute.assert_not_called()


def test_e2b_agent_overrides_and_credentials(client: FlaskClient, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip('ms_enclave')
    pytest.importorskip('e2b')
    for key in ('E2B_API_URL', 'E2B_DOMAIN', 'E2B_API_KEY'):
        monkeypatch.delenv(key, raising=False)
    url = '/api/v1/eval/preview'
    data = {**BASE, 'datasets': ['osworld_verified'], 'sandbox': {'enabled': True, 'engine': 'e2b'}}
    missing = client.post(url, json=data)
    assert missing.status_code == 400
    assert missing.json['field'] == 'sandboxE2BKey'
    monkeypatch.setenv('E2B_API_KEY', 'test-service-key')
    response = client.post(url, json=data)
    assert response.json['environment'] == 'e2b'
    assert 'test-service-key' not in response.text
    monkeypatch.delenv('E2B_API_KEY')
    invalid = {**BASE, 'datasets': ['osworld_verified'], 'sandbox': {**E2B, 'default_config': {'template': 123}}}
    assert client.post(url, json=invalid).status_code == 400
    from evalscope.api.registry import get_benchmark
    from evalscope.benchmarks.osworld_verified.runtime import DEFAULT_TEMPLATE
    from evalscope.service.blueprints.eval import _build_task_config

    for name in ('osworld_verified', 'nl2repobench', 'programbench'):
        agent = {'mode': 'native', 'max_steps': 3}
        data = {**BASE, 'datasets': [name], 'sandbox': dict(E2B), 'agent_config': agent}
        if name == 'osworld_verified':
            data['sandbox']['default_config'] = {'template': DEFAULT_TEMPLATE}
        else:
            if name == 'nl2repobench':
                agent['kwargs'] = {'max_tool_calls_per_turn': 1}
            data['dataset_args'] = {name: {'extra_params': {'grader_template': 'docker-grader'}}}
            get_benchmark(name, _build_task_config(data))._validate_runtime()
        result = client.post(url, json=data)
        assert result.status_code == 200, result.text
        if name != 'osworld_verified':
            assert result.json['settings'][f'{name}.grader_template'] == 'docker-grader'
        assert result.json['settings'][f'{name}.max_steps'] == 3
        assert result.json['settings'][f'{name}.strategy'] == 'function_calling'


@pytest.mark.parametrize('api', ['openai', 'openai_responses', 'anthropic'])
def test_replay_length_matching_follows_protocol(client: FlaskClient, api: str, monkeypatch: pytest.MonkeyPatch) -> None:
    options = client.get('/api/v1/perf/options', query_string={'api': api}).json['datasets']['workload_trace']
    assert ('match_output_length' in options['arguments']) == (api == 'openai')
    data = {'api': api, 'dataset': 'workload_trace', 'url': 'http://localhost/v1', 'dataset_path': 'trace.jsonl',
            'open_loop': True, 'dataset_args': {'match_output_length': True}}
    preview = client.post('/api/v1/perf/preview', json=data)
    if api == 'openai':
        assert preview.json['values']['match_output_length'] is True
        return
    execute = Mock()
    monkeypatch.setattr('evalscope.service.blueprints.perf.run_in_subprocess', execute)
    invoke = client.post('/api/v1/perf/invoke', json=data, headers={'EvalScope-Task-Id': 'perf_replay'})
    assert preview.status_code == invoke.status_code == 400
    assert 'match_output_length' in invoke.json['error']
    execute.assert_not_called()
    data['dataset_args']['match_output_length'] = False
    assert client.post('/api/v1/perf/preview', json=data).status_code == 200


def test_external_environment_is_required_only_when_not_supplied(client: FlaskClient) -> None:
    url = '/api/v1/eval/preview'
    data = {**BASE, 'datasets': ['deepsearchqa'], 'judge': JUDGE}
    for environment in ('local', 'docker'):
        assert client.post(url, json={**data, 'agent_config': {**EXTERNAL, 'environment': environment}}).status_code == 200
    data.update(agent_config=EXTERNAL, sandbox={'enabled': True, 'engine': 'docker'})
    assert client.post(url, json={**data, 'datasets': ['gaia']}).status_code == 200
    assert client.post(url, json={**data, 'datasets': ['gaia', 'mcp_atlas']}).status_code == 400


@pytest.mark.parametrize('api', ['openai', 'openai_responses', 'anthropic', 'local'])
def test_perf_choices_resolve_without_loading_models_or_files(client: FlaskClient, api: str, tmp_path: Path) -> None:
    result = client.get('/api/v1/perf/options', query_string={'api': api}).json
    options = result['datasets']
    excluded = {
        'embedding',
        'embedding_batch',
        'embed',
        'random_embedding',
        'random_embedding_batch',
        'rerank',
        'random_rerank',
        'open_decisions',
    }
    if api == 'local':
        excluded.add('workload_trace')
    assert set(options) == set(DatasetRegistry.all_classes()) - excluded
    assert result['default_dataset'] == 'openqa'
    for name, option in options.items():
        data = {'api': api, 'dataset': name, 'number': [10], 'api_key': 'secret-value'}
        if api != 'local':
            data['url'] = 'http://localhost/v1'
        if name == 'workload_trace':
            data['open_loop'] = True
        else:
            data.update(model='example/model-a', parallel=[2])
        if option['multi_turn']:
            data['multi_turn'] = True
        if name == 'swe_smith':
            data['dataset_path'] = 'example.json'
        for key in option['required']:
            data[key] = 3 if key == 'max_turns' else 'not-loaded'
        preview = client.post('/api/v1/perf/preview', json=data)
        assert preview.status_code == 200, (name, preview.text)
        assert 'secret-value' not in preview.text
        assert preview.json['values']['number'] == [10]
        if 'max_tokens' in option['fields']:
            assert preview.json['values']['max_tokens'] == 2048
            assert 'max_tokens' not in preview.json['supplied']
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    'extra',
    [
        {'dataset': 'random_multi_turn', 'multi_turn': True, 'tokenizer_path': 'test'},
        {'dataset': 'trie_code_qa', 'multi_turn': True},
        {'dataset': 'line_by_line'},
        {'dataset': 'openqa', 'dataset_args': {'target_input_len': 256}},
        {'dataset': 'swe_smith', 'multi_turn': True},
        {'dataset': 'embedding'},
        {'dataset': 'workload_trace', 'dataset_path': 'trace.jsonl'},
        {'dataset': 'custom_multi_turn', 'dataset_path': 'x', 'multi_turn': True, 'open_loop': True},
    ],
)
def test_perf_dependencies_are_checked(client: FlaskClient, extra: dict) -> None:
    data = {'model': 'model', 'url': 'http://localhost/v1', **extra}
    assert client.post('/api/v1/perf/preview', json=data).status_code == 400


@pytest.mark.parametrize('limit', [None, 10])
def test_replay_sweep_preserves_explicit_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: int | None
) -> None:
    path = tmp_path / 'trace.jsonl'
    record = json.dumps({'timestamp': 0, 'body': {'model': 'recorded', 'messages': []}})
    path.write_text((record + '\n') * 1001)
    data = {'dataset': 'workload_trace', 'url': 'http://localhost/v1', 'dataset_path': str(path), 'open_loop': True}
    if limit:
        data['number'] = [limit]
    args = Arguments.from_dict(data)

    monkeypatch.setattr('evalscope.service.utils.log.OUTPUT_DIR', str(tmp_path))
    info = build_task_info('perf_trace', 'perf', args, None)
    expected = {'api': 'openai', 'dataset': 'workload_trace'}
    if limit:
        expected['number'] = [limit]
    assert info.config.model_dump(exclude_none=True) == expected

    def load_trace(args: Arguments, output_path: str) -> dict:
        WorkloadTraceDatasetPlugin(args)
        return {'count': args.number}

    monkeypatch.setattr('evalscope.perf.main.run_one_benchmark', load_trace)
    monkeypatch.setattr('evalscope.perf.main.print_summary', Mock())
    assert run_multi_benchmark(args, str(tmp_path)) == {'count': limit or 1001}


def test_eval_details_preserve_identity_and_hide_credentials(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr('evalscope.service.utils.log.OUTPUT_DIR', str(tmp_path))
    monkeypatch.setattr('evalscope.service.blueprints.tasks.OUTPUT_DIR', str(tmp_path))
    config = TaskConfig(
        **BASE,
        model_id='my-results',
        agent_config={'mode': 'native', 'max_steps': 8},
        judge={'models': [{'model_id': 'judge-a', 'api_key': 'secret'}]},
    )
    _eval_task_info('eval_new', config, None, _resolve_benchmarks(config.datasets))
    body = client.get('/api/v1/tasks/eval_new').get_json()
    assert 'secret' not in json.dumps(body)
    assert body['config']['model_id'] == 'my-results'
    assert body['config']['agent_mode'] == 'native'
    assert body['config']['agent_max_steps'] == 8
    assert body['config']['judge_models'] == ['judge-a']
    assert body['config']['judge_strategy'] == 'auto'
    assert body['config']['sandbox_engine'] is None

    mixed = TaskConfig(**{**BASE, 'datasets': ['gsm8k', 'agentharm'], 'judge': JUDGE})
    _eval_task_info('eval_mixed', mixed, None, _resolve_benchmarks(mixed.datasets))
    saved = client.get('/api/v1/tasks/eval_mixed').get_json()['config']
    assert saved['agent_mode'] == 'native'
    assert saved['agent_max_steps'] == {'agentharm': 20}


@pytest.mark.parametrize('domain,provider', [
    ('e2b.app', 'official'), ('cn-shanghai.sandbox.aliyuncs.com', 'aliyun'), ('private.invalid', 'custom')
])
def test_old_manifest_reads_safe_config_fields(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, domain: str, provider: str
) -> None:
    monkeypatch.setattr('evalscope.service.utils.log.OUTPUT_DIR', str(tmp_path))
    monkeypatch.setattr('evalscope.service.blueprints.tasks.OUTPUT_DIR', str(tmp_path))
    write_task_manifest('eval_old', {'kind': 'eval', 'config': {'limit': 2}})
    path = tmp_path / 'eval_old/configs/task_config.yaml'
    path.parent.mkdir()
    manager = {'domain': domain, 'api_url': f'https://api.{domain}', 'api_key': 'secret'}
    snapshot = {'model_id': 'saved', 'sandbox': {'enabled': True, 'engine': 'e2b', 'manager_config': manager}}
    path.write_text(json.dumps(snapshot))
    body = client.get('/api/v1/tasks/eval_old').get_json()
    assert body['config']['limit'] == 2
    assert body['config']['model_id'] == 'saved'
    assert body['config']['e2b_provider'] == provider
    assert 'secret' not in json.dumps(body) and domain not in json.dumps(body)
    path.write_text('sandbox: [')
    assert client.get('/api/v1/tasks/eval_old').get_json()['config']['limit'] == 2


def test_harness_shortcuts_preview_matches_execution(client: FlaskClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('E2B_API_KEY', 'management-secret')
    data = {
        **BASE,
        'api_url': 'https://model.example/v1',
        'api_key': 'task-secret',
        'datasets': ['deepsearchqa'],
        'agent_config': 'codex',
        'sandbox': 'e2b',
    }
    response = client.post('/api/v1/eval/preview', json=data)
    assert response.status_code == 200, response.text
    assert 'secret' not in response.text
    assert response.json['settings']['judge.models'] == 1
    assert response.json['settings']['agent_config.route'] == 'direct'
    assert response.json['environment'] == 'e2b'
    assert response.json['settings']['deepsearchqa.agent_environment'] == 'e2b'
    assert response.json['settings']['agent_config.protocol'] == 'openai_responses_api'
    data.update(agent_config={'framework': 'codex', 'timeout': 600}, sandbox={'engine': 'e2b'})
    expanded = client.post('/api/v1/eval/preview', json=data)
    assert expanded.json['settings'] == response.json['settings']
    data.update(eval_type='openai_api', sandbox='docker')
    chat = client.post('/api/v1/eval/preview', json=data)
    assert chat.json['settings']['agent_config.route'] == 'bridge'
    assert chat.json['settings']['agent_config.protocol'] == 'openai_api'
    monkeypatch.setenv('EVALSCOPE_BRIDGE_PUBLIC_URL', 'https://gateway.example')
    monkeypatch.setenv('EVALSCOPE_BRIDGE_PORT', '9123')
    data.update(sandbox='e2b', eval_batch_size=2)
    rejected = client.post('/api/v1/eval/preview', json=data)
    assert rejected.status_code == 400 and 'eval_batch_size=1' in rejected.json['error']


def test_harness_options_respect_benchmark_selection(client: FlaskClient) -> None:
    def runners(datasets: str) -> list[str]:
        return client.get('/api/v1/eval/options', query_string={'datasets': datasets}).json['runners']

    assert 'terminus-2' in runners('terminal_bench_v2')
    assert 'terminus-2' not in runners('terminal_bench_v2,gsm8k')
    assert 'codex' in runners('gsm8k')
    assert not runners('multi_if')


@pytest.mark.parametrize('sandbox,engine', [({'enabled': False}, 'local'), ('docker', 'docker')])
def test_job_bench_environment_selection(client: FlaskClient, sandbox: dict | str, engine: str) -> None:
    config = {**BASE, 'datasets': ['job_bench'], 'sandbox': sandbox, 'agent_config': 'dsh'}
    res = client.post('/api/v1/eval/preview', json=config)
    assert res.status_code == 200
    assert res.json['environment'] == ('host' if engine == 'local' else engine)
    assert res.json['settings']['job_bench.agent_environment'] == engine


def test_preview_only_offers_effective_options(client: FlaskClient) -> None:
    url = '/api/v1/eval/preview'
    options = client.get('/api/v1/eval/options?datasets=terminal_bench_v2').json
    assert 'terminus-2' in options['runners'] and 'mock' not in options['runners']
    assert not any(name.startswith('harbor:') for name in options['runners'])
    payload = {
        **BASE,
        'api_key': 'test',
        'sandbox': 'docker',
        'agent_config': 'codex',
        'generation_config': {'max_tokens': 12},
    }
    direct = client.post(url, json=payload).json
    assert direct['settings']['agent_config.cli_generation'] and not direct['generation_config']
    assert direct['settings']['judge.models'] == 0
    bridge = client.post(url, json={**payload, 'agent_config': {'framework': 'codex', 'route': 'bridge'}}).json
    assert bridge['generation_config']['max_tokens'] == 12
    trial = {**payload, 'datasets': ['terminal_bench_v2'], 'agent_config': 'terminus-2'}
    assert 'agent_config.timeout' not in client.post(url, json=trial).json['settings']
    trial['agent_config'] = {'framework': 'terminus-2', 'timeout': 7}
    assert client.post(url, json=trial).status_code == 400


@pytest.mark.parametrize('agent,protocol', [('codex', 'openai_responses_api'), ('claude-code', 'anthropic_api')])
def test_e2b_protocol_defaults_and_explicit_override(
    client: FlaskClient, monkeypatch: pytest.MonkeyPatch, agent: str, protocol: str
) -> None:
    monkeypatch.delenv('EVALSCOPE_BRIDGE_PUBLIC_URL', raising=False)
    monkeypatch.setenv('E2B_API_KEY', 'fake')
    payload = {**BASE, 'api_url': 'https://example.org/v1', 'api_key': 'test', 'agent_config': agent, 'sandbox': 'e2b'}
    url = '/api/v1/eval/preview'
    preview = client.post(url, json=payload).json
    assert preview['eval_type'] == protocol and preview['settings']['agent_config.route'] == 'direct'
    error = client.post(url, json={**payload, 'eval_type': 'openai_api'})
    assert error.status_code == 400 and protocol in error.json['error']
    missing = client.post(url, json={**payload, 'api_key': ''})
    assert missing.status_code == 400 and missing.json['field'] == 'apiKey'


@pytest.mark.parametrize('environment,expected', [('local', 'local'), ('e2b', 'docker'), (None, 'docker')])
def test_native_preview_shows_actual_execution_environment(
    client: FlaskClient, environment: str | None, expected: str
) -> None:
    agent = {'mode': 'native', 'tools': ['bash'], 'environment': environment}
    res = client.post('/api/v1/eval/preview', json={**BASE, 'agent_config': agent, 'sandbox': 'docker'})
    assert res.status_code == 200
    assert res.json['settings']['gsm8k.agent_environment'] == expected

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from evalscope.config import SandboxTaskConfig, TaskConfig
from evalscope.perf.arguments import Arguments
from evalscope.perf.plugin.api.base import ApiPluginBase
from evalscope.perf.plugin.registry import ApiRegistry
from evalscope.service.app import create_app
from evalscope.service.blueprints.eval import RequestValidationError, _build_task_config
from evalscope.service.utils import log


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from evalscope.service.blueprints import eval as eval_routes
    from evalscope.service.blueprints import perf
    monkeypatch.setattr(log, 'OUTPUT_DIR', str(tmp_path))
    monkeypatch.setattr(eval_routes, 'OUTPUT_DIR', str(tmp_path))
    monkeypatch.setattr(perf, 'OUTPUT_DIR', str(tmp_path))
    return create_app(outputs=str(tmp_path)).test_client()


def test_all_eval_fields_survive_actual_config_parsing(client, monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}
    def execute(func: object, config: TaskConfig, **kwargs: object) -> dict:
        captured['config'] = config
        return {'general_qa': {'score': 1}}
    monkeypatch.setattr('evalscope.service.blueprints.eval.run_in_subprocess', execute)
    monkeypatch.setattr('evalscope.service.blueprints.eval._build_result_table', lambda path: '')
    payload = {
        'model': 'same-model', 'datasets': ['general_qa', 'gsm8k'], 'api_url': 'http://localhost:18101/v1',
        'api_key': 'fake-key', 'alias': 'server-A', 'limit': .25, 'eval_batch_size': 2, 'repeats': 3,
        'generation_config': {'stream': False, 'timeout': 2.5, 'temperature': .85, 'top_p': .95, 'max_tokens': 32, 'top_k': -1},
        'dataset_args': {'general_qa': {'local_path': '/tmp/qa.jsonl'}},
    }
    response = client.post('/api/v1/eval/invoke', json=payload, headers={'EvalScope-Task-Id': 'eval_config'})
    assert response.status_code == 200
    config = captured['config']
    assert config.model == payload['model']
    assert config.datasets == payload['datasets']
    assert config.api_url == payload['api_url']
    assert config.api_key.get_secret_value() == 'fake-key'
    assert config.limit == .25 and config.repeats == 3 and config.eval_batch_size == 2
    assert config.dataset_args == payload['dataset_args']
    for key, value in payload['generation_config'].items():
        assert getattr(config.generation_config, key) == value
    assert config.timeout is None and config.stream is None
    assert 'alias' not in TaskConfig.model_fields


def test_all_perf_fields_survive_actual_config_parsing(client, monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}
    def execute(func: object, config: Arguments, **kwargs: object) -> dict:
        captured['config'] = config
        return {}
    monkeypatch.setattr('evalscope.service.blueprints.perf.run_in_subprocess', execute)
    payload = {
        'model': 'same-model', 'api': 'openai', 'url': 'http://localhost:18101/v1', 'api_key': 'fake-key', 'alias': 'server-A',
        'parallel': [1, 2], 'number': [10, 20], 'rate': .5, 'max_tokens': 32, 'min_tokens': 0, 'dataset': 'openqa',
        'max_prompt_length': 100, 'min_prompt_length': 0, 'tokenizer_path': '/tmp/tokenizer',
    }
    response = client.post('/api/v1/perf/invoke', json=payload, headers={'EvalScope-Task-Id': 'perf_config'})
    assert response.status_code == 200
    config = captured['config']
    for key, value in payload.items():
        if key == 'url':
            assert config.url == value + '/chat/completions'
        elif key == 'rate':
            assert config.rate == [.5]
        elif key == 'api_key':
            assert config.api_key.get_secret_value() == 'fake-key'
        else:
            assert getattr(config, key) == value
    request_config = config.model_copy(update={'tokenizer_path': None})
    plugin = ApiRegistry.get_class(config.api)(request_config)
    body = plugin.build_request([{'role': 'user', 'content': '2+2?'}])
    assert body['max_tokens'] == 32 and body['min_tokens'] == 0


@pytest.mark.parametrize('api', ['openai', 'openai_responses', 'anthropic', 'local'])
def test_every_perf_ui_option_has_http_and_request_implementation(api: str) -> None:
    if api == 'anthropic':
        pytest.importorskip('anthropic')
    args = Arguments(model='same-model', api=api, number=1)
    plugin = ApiRegistry.get_class(api)
    assert plugin.process_request is not ApiPluginBase.process_request
    assert plugin(args).build_request([{'role': 'user', 'content': '2+2?'}]) is not None
    if api == 'local':
        assert args.url == 'http://127.0.0.1:8877/v1/chat/completions'
    elif api == 'openai_responses':
        assert args.url == 'http://127.0.0.1:8877/v1/responses'
    elif api == 'anthropic':
        assert args.url == 'http://127.0.0.1:8877/v1/messages'


@pytest.mark.parametrize('overrides', [
    {'api': 'dashscope'}, {'api': 'unknown'}, {'dataset': 'unknown'}, {'rate': 0}, {'rate': -2},
    {'parallel': [1, 2], 'number': [1]}, {'max_tokens': 1.5}, {'min_tokens': 9, 'max_tokens': 8},
    {'min_prompt_length': 20, 'max_prompt_length': 10}, {'dataset': 'random'}, {'number': [0]},
])
def test_invalid_perf_values_fail_before_execution(client, monkeypatch: pytest.MonkeyPatch, overrides: dict) -> None:
    execute = Mock()
    monkeypatch.setattr('evalscope.service.blueprints.perf.run_in_subprocess', execute)
    response = client.post('/api/v1/perf/invoke', json={'model': 'same-model', 'url': 'http://localhost/v1', **overrides},
                           headers={'EvalScope-Task-Id': 'perf_invalid'})
    assert response.status_code == 400, response.get_json()
    execute.assert_not_called()


@pytest.mark.parametrize('overrides', [
    {'limit': 2.5}, {'repeats': 1.5}, {'eval_batch_size': 1.5}, {'datasets': ['general_qa'], 'dataset_args': {'general_qa': []}},
    {'generation_config': {'max_tokens': 1.5}}, {'generation_config': {'top_k': 1.5}},
    {'generation_config': {'timeout': 0}}, {'generation_config': {'top_p': 1.5}},
])
def test_invalid_eval_values_fail_before_execution(client, monkeypatch: pytest.MonkeyPatch, overrides: dict) -> None:
    execute = Mock()
    monkeypatch.setattr('evalscope.service.blueprints.eval.run_in_subprocess', execute)
    response = client.post('/api/v1/eval/invoke', json={'model': 'same-model', 'api_url': 'http://localhost/v1', 'datasets': ['general_qa'], **overrides},
                           headers={'EvalScope-Task-Id': 'eval_invalid'})
    assert response.status_code == 400
    execute.assert_not_called()


def test_extra_config_keys_survive_actual_config_parsing() -> None:
    config = _build_task_config({
        'model': 'same-model',
        'datasets': ['general_qa'],
        'agent_config': {'max_steps': 20},
        'judge': {'models': [{'model_id': 'judge', 'api_key': 'fake-secret'}]},
        'sandbox': {'enabled': False},
        'generation_config': {'temperature': 0.1},
        'model_args': {'revision': 'v2'},
        'dataset_args': {'general_qa': {'local_path': '/tmp/qa.jsonl'}},
        'eval_config': {'limit': 2},
    })

    assert config.agent_config.max_steps == 20
    assert config.judge.models[0].api_key.get_secret_value() == 'fake-secret'
    assert config.sandbox.enabled is False
    assert config.generation_config.temperature == 0.1
    assert config.model_args == {'revision': 'v2'}
    assert config.dataset_args == {'general_qa': {'local_path': '/tmp/qa.jsonl'}}
    assert config.eval_config == {'limit': 2}


def test_extra_config_rejects_unknown_nested_agent_keys() -> None:
    base = {'model': 'same-model'}
    config = _build_task_config({**base, 'agent_config': {'max_steps': 20}})
    assert config.agent_config.max_steps == 20

    with pytest.raises(RequestValidationError, match='Invalid evaluation configuration'):
        _build_task_config({**base, 'agent_config': {'max_turns': 20}})


@pytest.mark.parametrize('engine', ['docker', 'volcengine'])
def test_sandbox_options_map_to_framework_config(engine: str) -> None:
    overrides = {'enabled': True, 'engine': engine, 'pool_size': 2}
    if engine == 'docker':
        overrides['manager_config'] = {'base_url': 'http://sandbox:8000'}
        overrides['default_config'] = {'image': 'python:3.12'}
    task = _build_task_config({'model': 'same-model', 'api_url': 'http://localhost/v1', 'sandbox': overrides})
    config = task.sandbox
    assert config.engine == engine and config.pool_size == 2
    if engine == 'docker':
        assert config.manager_config == overrides['manager_config']
        assert config.default_config == overrides['default_config']
    else:
        assert config.manager_config == {} and config.default_config == {}


@pytest.fixture
def e2b_service_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip('e2b')
    monkeypatch.setenv('E2B_API_KEY', 'test-service-e2b-key')
    monkeypatch.setenv('E2B_API_URL', 'https://api.default-sandbox.example/v1')
    monkeypatch.setenv('E2B_DOMAIN', 'default-sandbox.example')


@pytest.mark.usefixtures('e2b_service_defaults')
@pytest.mark.parametrize('custom_endpoint', [
    {'api_url': 'https://api.other-sandbox.example/v1'},
    {'api_url': 'https://api.default-sandbox.example:0/v1'},
    {'domain': 'other-sandbox.example'},
])
def test_web_e2b_custom_endpoint_cannot_inherit_service_key(
    client, monkeypatch: pytest.MonkeyPatch, custom_endpoint: dict,
) -> None:
    execute = Mock()
    monkeypatch.setattr('evalscope.service.blueprints.eval.run_in_subprocess', execute)
    response = client.post('/api/v1/eval/invoke', json={
        'model': 'same-model', 'api_url': 'http://localhost/v1', 'datasets': ['humaneval'],
        'sandbox': {'enabled': True, 'engine': 'e2b', 'manager_config': custom_endpoint},
    }, headers={'EvalScope-Task-Id': 'eval_e2b_custom'})
    assert response.status_code == 400
    assert 'key is required for a custom E2B connection' in response.get_json()['error']
    assert 'test-service-e2b-key' not in response.get_data(as_text=True)
    execute.assert_not_called()


@pytest.mark.usefixtures('e2b_service_defaults')
@pytest.mark.parametrize('manager', [
    {},
    {'api_url': 'https://api.default-sandbox.example:443/v1/'},
    {'api_url': 'https://api.other-sandbox.example/v1', 'domain': 'other-sandbox.example', 'api_key': 'test-temporary-key'},
])
def test_web_e2b_accepts_default_or_explicit_connection(manager: dict) -> None:
    task = _build_task_config({
        'model': 'same-model',
        'sandbox': {'enabled': True, 'engine': 'e2b', 'manager_config': manager},
    })
    assert task.sandbox.engine == 'e2b'
    assert 'test-service-e2b-key' not in str(task.to_dict())
    assert 'test-temporary-key' not in str(task.to_dict())


def test_local_protocol_does_not_require_remote_url(client, monkeypatch: pytest.MonkeyPatch) -> None:
    execute = Mock(return_value={})
    monkeypatch.setattr('evalscope.service.blueprints.perf.run_in_subprocess', execute)
    response = client.post('/api/v1/perf/invoke', json={'model': 'same-model', 'api': 'local'},
                           headers={'EvalScope-Task-Id': 'perf_local_config'})
    assert response.status_code == 200
    args = execute.call_args.args[1]
    assert args.api == 'local' and args.url == 'http://127.0.0.1:8877/v1/chat/completions'


def test_positive_rate_html_summary_formats_configuration_as_configuration() -> None:
    from evalscope.perf.utils.report.summary import format_summary_rows
    columns = [{'key': 'concurrency'}, {'key': 'request_rate'}]
    rows = [{'values': {'concurrency': 2, 'request_rate': 2.5}}]
    assert format_summary_rows(columns, rows) == [['2', '2.5']]


def test_sweep_configuration_shows_all_executed_values() -> None:
    from evalscope.perf.utils.report.summary import build_run_config
    runs = [
        SimpleNamespace(parallel=1, number=2, rate=None, summary=SimpleNamespace(request_rate=2.5)),
        SimpleNamespace(parallel=2, number=4, rate=None, summary=SimpleNamespace(request_rate=2.5)),
    ]
    config = build_run_config({'parallel': 1, 'number': 2, 'rate': 2.5}, runs)
    assert config == {'parallel': '1, 2', 'number': '2, 4', 'rate': '2.5, 2.5'}


def test_backend_defaults_used_by_optional_ui_fields() -> None:
    args = Arguments(model='same-model')
    config = _build_task_config({'model': 'same-model', 'api_url': 'http://localhost/v1'})
    assert args.max_tokens == 2048
    assert args.max_prompt_length == 131072
    assert args.rate == [-1]
    assert config.eval_batch_size == 8


@pytest.mark.parametrize('limit', [None, 0, .25, 1, 20])
def test_limit_matches_count_fraction_and_unlimited_semantics(limit: int | float | None) -> None:
    config = _build_task_config({'model': 'same-model', 'api_url': 'http://localhost/v1', 'limit': limit})
    assert config.limit == limit


def test_perf_token_range_survives_task_identity(client, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    execute = Mock(return_value={})
    monkeypatch.setattr('evalscope.service.blueprints.perf.run_in_subprocess', execute)
    response = client.post('/api/v1/perf/invoke', json={
        'model': 'same-model', 'url': 'http://localhost/v1', 'max_tokens': [16, 32],
    }, headers={'EvalScope-Task-Id': 'perf_range'})
    assert response.status_code == 200
    assert execute.call_args.args[1].max_tokens == [16, 32]
    manifest = log.read_task_manifest(str(tmp_path / 'perf_range'))
    assert manifest['config']['max_tokens'] == [16, 32]


@pytest.mark.parametrize('api', ['openai_api', 'openai_responses_api', 'anthropic_api'])
@pytest.mark.parametrize('generation', [None, {'stream': False, 'temperature': 0}, {'max_tokens': 8}])
def test_preview_resolves_same_defaults_without_side_effects(client, tmp_path: Path, api: str, generation: dict | None) -> None:
    data = {
        'model': 'acme/model', 'api_url': 'http://localhost/v1', 'datasets': ['gsm8k'], 'eval_type': api,
        'api_key': 'private', 'model_args': {'payload': 'private'}, 'dataset_args': {'gsm8k': {'local_path': 'private'}},
        'judge': {'models': [{'model_id': 'judge', 'api_key': 'private'}]},
    }
    if generation is not None:
        data['generation_config'] = generation
    expected = TaskConfig.from_dict(data)
    preview = client.post('/api/v1/eval/preview', json={**data, 'alias': 'private'})
    assert preview.status_code == 200
    assert 'private' not in preview.text
    assert preview.json['eval_batch_size'] == expected.eval_batch_size
    assert preview.json['model_id'] == expected.model_id
    for key in ('stream', 'timeout', 'max_tokens', 'temperature'):
        assert preview.json['generation_config'].get(key) == getattr(expected.generation_config, key)
    assert list(tmp_path.iterdir()) == []


def test_options_use_registered_execution_choices(client) -> None:
    result = client.get('/api/v1/eval/options?datasets=gsm8k,custom,humaneval,mbpp,programbench,gaia,scicode_verified,terminal_bench_v4_1')
    assert result.status_code == 200
    choices = result.json['environments']
    assert choices['scicode_verified'] == ['docker', 'e2b']
    assert 'e2b' in result.json['dataset_environments']['terminal_bench_v4_1']
    assert 'custom' not in choices and choices['gsm8k'] == []
    assert 'host' in choices['humaneval'] and 'host' not in choices['mbpp']
    assert choices['programbench'] == ['e2b'] and choices['gaia'] == ['docker']
    assert 'temperature' in result.json['group_fields']['generation_config'] and 'n' not in result.json['group_fields']['generation_config']


@pytest.mark.parametrize('endpoint', ['preview', 'invoke'])
@pytest.mark.parametrize('overrides', [
    {'datasets': ['terminal_bench_v4_1'], 'sandbox': {'enabled': True, 'engine': 'docker'}},
    {'datasets': ['humaneval']}, {'datasets': ['custom', 'humaneval'], 'sandbox': None},
    {'datasets': ['humaneval'], 'sandbox': {}}, {'datasets': ['humaneval', 'mbpp'], 'sandbox': {'enabled': False}},
    {'datasets': ['programbench', 'gaia'], 'sandbox': {'enabled': True, 'engine': 'docker'}},
    {'generation_config': {'temperatur': .2}}, {'generation_config': {'batch_size': 2}},
    {'model_id': '../outside'}, {'dataset_dir': '/tmp'}, {'work_dir': '/tmp'}, {'eval_config': 'config.json'},
    {'judge': {'unknown': 'private'}},
])
def test_invalid_web_settings_never_start_a_run(client, tmp_path: Path, endpoint: str, overrides: dict) -> None:
    response = client.post(f'/api/v1/eval/{endpoint}', json={
        'model': 'm', 'api_url': 'http://localhost/v1', 'datasets': ['gsm8k'], **overrides,
    }, headers={'EvalScope-Task-Id': 'eval_unknown'})
    assert response.status_code == 400
    assert 'private' not in response.text
    assert list(tmp_path.iterdir()) == []


def test_custom_does_not_remove_an_explicit_host_choice(client) -> None:
    data = {'model': 'm', 'api_url': 'http://localhost/v1', 'datasets': ['custom']}
    assert client.post('/api/v1/eval/preview', json=data).status_code == 200
    data.update(datasets=['humaneval', 'custom'], sandbox={'enabled': False})
    result = client.post('/api/v1/eval/preview', json=data)
    assert result.json['environment'] == 'host'


@pytest.mark.parametrize(('value', 'count'), [(0, 0), (1, 1), (0.1, 10), ('1.0', 100), (None, 100)])
def test_web_limit_preserves_count_fraction_and_all(value: str | int | float | None, count: int) -> None:
    from evalscope.api.dataset.dataset import resolve_dataset_limit

    config = _build_task_config({'model': 'm', 'limit': value})
    assert (100 if config.limit is None else resolve_dataset_limit(config.limit, 100)) == count


def test_preview_respects_dataset_managed_environment(client) -> None:
    name = 'terminal_bench_v4_1'
    data = {
        'model': 'm',
        'api_url': 'http://localhost/v1',
        'datasets': [name],
        'dataset_args': {name: {'extra_params': {'environment_type': 'e2b'}}},
    }
    result = client.post('/api/v1/eval/preview', json=data)
    assert result.status_code == 200
    assert result.json['settings'][f'{name}.environment_type'] == 'e2b'
    assert result.json['environment'] is None


@pytest.mark.parametrize('name', ['deep_swe', 'claw_eval'])
def test_adapter_managed_docker_requires_explicit_choice(client, name: str) -> None:
    options = client.get('/api/v1/eval/options', query_string={'datasets': name})
    assert options.json['dataset_environments'][name] == ['docker']
    data = {'model': 'm', 'api_url': 'http://localhost/v1', 'datasets': [name], 'sandbox': {'enabled': False}}
    assert client.post('/api/v1/eval/preview', json=data).status_code == 400
    data['dataset_args'] = {name: {'extra_params': {'environment_type': 'e2b'}}}
    assert client.post('/api/v1/eval/preview', json=data).status_code == 400
    data['dataset_args'][name]['extra_params']['environment_type'] = 'docker'
    result = client.post('/api/v1/eval/preview', json=data)
    assert result.status_code == 200
    assert result.json['environment'] is None
    assert result.json['settings'][f'{name}.environment_type'] == 'docker'


def test_harbor_ignores_inactive_sandbox_but_keeps_mixed_execution(client) -> None:
    name = 'terminal_bench_v4_1'
    data = {
        'model': 'm',
        'api_url': 'http://localhost/v1',
        'datasets': [name, 'gsm8k'],
        'dataset_args': {name: {'extra_params': {'environment_type': 'e2b'}}},
        'sandbox': {'enabled': False},
    }
    result = client.post('/api/v1/eval/preview', json=data)
    assert result.json['environment'] is None
    assert result.json['settings'][f'{name}.environment_type'] == 'e2b'
    data['datasets'].append('humaneval')
    result = client.post('/api/v1/eval/preview', json=data)
    assert result.json['environment'] == 'host'
    assert result.json['settings'][f'{name}.environment_type'] == 'e2b'


@pytest.mark.parametrize(('value', 'mode'), [(1, 'count'), ('1.0', 'percent'), (0.25, 'percent'), (0, 'count'), (None, 'all')])
def test_task_manifest_preserves_sampling_mode(client, tmp_path: Path, value: str | int | float | None, mode: str) -> None:
    config = _build_task_config({'model': 'm', 'limit': value})
    info = log.build_task_info('eval_limit', 'eval', config, None)
    assert info.config.limit_mode == mode
    manifest = log.read_task_manifest(str(tmp_path / 'eval_limit'))
    assert manifest['config']['limit_mode'] == mode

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
from evalscope.service.blueprints.eval import _eval_task_info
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


@pytest.mark.parametrize(
    'override',
    [
        {'judge': {}},
        {'judge': {'models': [{'model_id': 'a'}, {'model_id': 'b'}]}},
        {'judge': {**JUDGE, 'strategy': 'rule'}},
        {'agent_config': {'mode': 'external', 'framework': 'codex', 'environment': 'docker'}},
        {'agent_config': {'mode': 'native', 'tools': ['extra']}},
    ],
)
def test_conflicts_block_preview_and_invoke(
    client: FlaskClient, override: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    execute = Mock()
    monkeypatch.setattr('evalscope.service.blueprints.eval.run_in_subprocess', execute)
    data = {**BASE, 'datasets': ['agentharm'], 'judge': JUDGE, **override}
    for action in ('preview', 'invoke'):
        response = client.post(f'/api/v1/eval/{action}', json=data, headers={'EvalScope-Task-Id': 'agent_test'})
        assert response.status_code == 400
        assert 'agentharm' in response.text
    execute.assert_not_called()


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
    _eval_task_info('eval_new', config, None)
    body = client.get('/api/v1/tasks/eval_new').get_json()
    assert 'secret' not in json.dumps(body)
    assert body['config']['model_id'] == 'my-results'
    assert body['config']['agent_mode'] == 'native'
    assert body['config']['agent_max_steps'] == 8
    assert body['config']['judge_models'] == ['judge-a']
    assert body['config']['judge_strategy'] == 'auto'
    assert body['config']['sandbox_engine'] is None

    mixed = TaskConfig(**{**BASE, 'datasets': ['gsm8k', 'agentharm'], 'judge': JUDGE})
    _eval_task_info('eval_mixed', mixed, None)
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

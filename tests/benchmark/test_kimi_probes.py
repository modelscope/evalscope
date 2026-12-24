"""Kimi probes must send only the immutable parameter under test."""
import json

import httpx
import pytest

from evalscope.api.model import GenerateConfig, Model
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.models.openai_compatible import OpenAICompatibleAPI


@pytest.mark.parametrize('shared', [False, True])
def test_kimi_requests_isolate_immutable_parameters(shared: bool) -> None:
    seen = []
    defaults = {'top_p': 0.95, 'frequency_penalty': 0, 'presence_penalty': 0, 'n': 1}

    def vendor(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        assert request.headers['x-route'] == 'test'
        assert request.url.params['deployment'] == 'test'
        thinking = (
            body.get('thinking', {}).get('type') == 'enabled'
            or body.get('chat_template_kwargs', {}).get('thinking')
        )
        expected = dict(defaults, temperature=1.0 if thinking else 0.6)
        if any(body.get(k, v) != v for k, v in expected.items()):
            return httpx.Response(400, json={'error': {'message': 'unsupported value'}})
        return httpx.Response(200, json={
            'model': 'kimi', 'object': 'chat.completion', 'created': 1, 'id': 'mock',
            'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': 'OK'}}],
        })

    config = GenerateConfig(extra_headers={'x-route': 'test'}, extra_query={'deployment': 'test'}, retries=0)
    if shared:
        config.temperature = 0.1
        config.top_p = 0.3
        config.extra_body = {'n': 2, 'thinking': {'type': 'enabled'}}
    before = config.model_copy(deep=True)
    adapter = get_benchmark('kimi_verifier', TaskConfig(model='mock', datasets=['kimi_verifier']))
    datasets, _ = adapter.load()
    samples = [sample for mode in ('none', 'kimi', 'opensource') for sample in datasets[mode]]
    with httpx.Client(transport=httpx.MockTransport(vendor)) as client:
        api = OpenAICompatibleAPI('kimi', base_url='https://example.invalid/v1', api_key='mock', http_client=client)
        model = Model(api, config)
        scores = [adapter.calculate_metrics(adapter.run_inference(model, sample, '')) for sample in samples]
    rates = {item.metric_name: item.score for item in adapter.aggregate_scores(scores)}
    assert rates == {'param_default_accept_rate': 1, 'param_immutable_reject_rate': 1, 'inference_error_rate': 0}
    assert len(seen) == len(samples) == 55
    for sample, request in zip(samples, seen):
        mode = sample.metadata['think_mode']
        thinking = sample.metadata['thinking']
        assert request.get('thinking') == ({'type': 'enabled' if thinking else 'disabled'} if mode == 'kimi' else None)
        assert request.get('chat_template_kwargs') == ({'thinking': thinking} if mode == 'opensource' else None)
        name = sample.metadata['param_name']
        actual = {key: request[key] for key in ({'temperature'} | defaults.keys()) & request.keys()}
        assert actual == ({name: sample.metadata['test_value']} if name else {})
    assert model.config == before

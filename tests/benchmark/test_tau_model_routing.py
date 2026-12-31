"""Exercise both Tau adapters without a dataset, a model server or an API key."""

from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from threading import Barrier
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from evalscope.api.dataset import Sample
from evalscope.api.evaluator import InferenceResult
from evalscope.api.model import Model, ModelOutput, get_model
from evalscope.api.model.model import ModelCache
from evalscope.api.model.model_output import ModelUsage
from evalscope.models.mockllm import MockLLM


@pytest.fixture(params=['tau2_bench', 'tau3_bench'])
def generation(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setenv('LITELLM_LOCAL_MODEL_COST_MAP', 'True')
    pytest.importorskip('tau2')
    from tau2.utils import llm_utils

    def native_completion(**kwargs: Any) -> None:
        raise RuntimeError('native generation')

    def reply(self: Model, **kwargs: Any) -> ModelOutput:
        output = ModelOutput.from_content(self.name, f'{self.name}@{self.api.base_url}')
        output.usage = ModelUsage(input_tokens=1, output_tokens=1, total_tokens=2)
        return output

    monkeypatch.setattr(llm_utils, 'completion', native_completion)
    monkeypatch.setattr(ModelCache, '_models', {})
    monkeypatch.setattr('evalscope.api.model.model.get_model_api', lambda _: MockLLM)
    monkeypatch.setattr(Model, 'generate', reply)
    return import_module(f'evalscope.benchmarks.tau_bench.{request.param}.generation')


def _predict(generation: ModuleType, name: str) -> InferenceResult:
    endpoint = f'https://{name}.invalid/v1'
    adapter = SimpleNamespace(
        user_model='simulator', api_base=endpoint, api_key='EMPTY', generation_config={}, max_steps=3
    )
    model = get_model(model=name, eval_type='mock_llm', base_url=endpoint)
    sample = Sample(input='', subset_key='airline', metadata={'id': '1', 'user_scenario': {'instructions': 'Ask'}})
    return generation.predict(model, sample, adapter)


@pytest.mark.parametrize('overlap', [True, False])
def test_predictions_use_their_own_models(
    generation: ModuleType, monkeypatch: pytest.MonkeyPatch, overlap: bool
) -> None:
    from tau2.agent import llm_agent as agent_module
    from tau2.utils import llm_utils

    barrier = Barrier(2, timeout=10) if overlap else None

    def run_task(llm_agent: str, llm_user: str, **kwargs: Any) -> SimpleNamespace:
        if barrier:
            barrier.wait()
        messages = [agent_module.generate(llm_agent, []), llm_utils.generate(model=llm_user, messages=[], user='test')]
        if 'evaluation_type' in kwargs:
            messages.append(llm_utils.generate('nl-judge', []))
        return SimpleNamespace(
            messages=messages,
            reward_info=SimpleNamespace(model_dump=lambda: {'reward': 1}),
            model_dump_json=lambda **_: '{}',
        )

    monkeypatch.setattr(generation, 'run_task', run_task)
    with ThreadPoolExecutor(max_workers=2 if overlap else 1) as pool:
        results = list(pool.map(lambda name: _predict(generation, name), ['alpha', 'beta']))
    for name, result in zip(['alpha', 'beta'], results):
        endpoint = f'https://{name}.invalid/v1'
        expected = [f'{name}@{endpoint}', f'simulator@{endpoint}']
        if 'tau3_bench' in generation.__name__:
            expected.append(f'simulator@{endpoint}')
        assert result.output.model == name
        assert [message.content for message in result.messages] == expected


def test_native_generation_after_failure(generation: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    from tau2.utils import llm_utils

    def fail(**kwargs: Any) -> None:
        raise RuntimeError('episode failed')

    monkeypatch.setattr(generation, 'run_task', fail)
    if 'tau3_bench' in generation.__name__:
        assert 'episode failed' in _predict(generation, 'failed').output.completion
    else:
        with pytest.raises(RuntimeError, match='episode failed'):
            _predict(generation, 'failed')

    with pytest.raises(RuntimeError, match='native generation'):
        llm_utils.generate('standalone', [])

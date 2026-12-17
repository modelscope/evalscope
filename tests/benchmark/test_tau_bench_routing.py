"""Offline routing checks using Sierra's airline and retail environments and scripted models."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from typing import Any

import pytest
from pydantic import ValidationError

from evalscope import TaskConfig
from evalscope.api.evaluator import TaskState
from evalscope.api.model import Model, ModelOutput, get_model
from evalscope.api.model.model import ModelCache
from evalscope.api.registry import get_benchmark
from evalscope.models.mockllm import MockLLM


@pytest.fixture(autouse=True)
def _offline_models(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_input(prompt: str = '') -> str:
        pytest.fail('Tau-bench must not request human input')

    monkeypatch.setenv('LITELLM_LOCAL_MODEL_COST_MAP', 'True')
    pytest.importorskip('tau_bench')
    monkeypatch.setattr('builtins.input', unexpected_input)
    monkeypatch.setattr(ModelCache, '_models', {})
    monkeypatch.setattr('evalscope.api.model.model.get_model_api', lambda _: MockLLM)


def _run(agent: str, user: str, endpoint: str = 'https://example.invalid/v1', *, domain: str = 'airline') -> TaskState:
    params = {'user_model': user, 'api_base': endpoint}
    config = TaskConfig(
        datasets=['tau_bench'],
        dataset_args={'tau_bench': {'subset_list': [domain], 'extra_params': params}},
        limit=1,
    )
    adapter = get_benchmark('tau_bench', config)
    datasets, _ = adapter.load()
    model = get_model(model=agent, eval_type='mock_llm', base_url=endpoint)
    return adapter.run_inference(model, datasets[domain][0], output_dir='')


def _reply(self: Model, input: list, **kwargs: Any) -> ModelOutput:
    content = '###STOP###' if self.name.startswith('user-') and len(input) > 2 else self.name
    return ModelOutput.from_content(self.name, content)


@pytest.mark.parametrize('domain', ['airline', 'retail'])
def test_no_human_input_during_load_or_inference(monkeypatch: pytest.MonkeyPatch, domain: str) -> None:
    monkeypatch.setattr(Model, 'generate', _reply)
    state = _run('agent-a', 'user-a', domain=domain)
    assert 'error' not in state.metadata['task_result']
    assert [msg.content for msg in state.messages[1:]] == ['user-a', 'agent-a', '###STOP###']


def test_collection_member_inference(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from evalscope.collections import DatasetEntry

    monkeypatch.setattr(Model, 'generate', _reply)
    path = tmp_path / 'collection.jsonl'
    config = TaskConfig(
        datasets=['data_collection'],
        dataset_args={
            'data_collection': {'local_path': str(path)},
            'tau_bench': {'extra_params': {'user_model': 'user-a', 'api_base': 'https://example.invalid/v1'}},
        },
    )
    member = get_benchmark('tau_bench', config)
    prompt = member.record_to_sample({'env_name': 'airline', 'task_index': 0})
    entry = DatasetEntry(dataset_name='tau_bench', subset_name='airline', prompt=prompt.model_dump(exclude_none=True))
    path.write_text(entry.model_dump_json() + '\n', encoding='utf-8')

    adapter = get_benchmark('data_collection', config)
    sample = adapter.load_dataset()['default'][0]
    model = get_model(model='agent-a', eval_type='mock_llm')
    state = adapter.run_inference(model, sample, output_dir='')
    assert [msg.content for msg in state.messages[1:]] == ['user-a', 'agent-a', '###STOP###']


def test_invalid_user_config_fails_before_inference(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_generation(*args: Any, **kwargs: Any) -> ModelOutput:
        pytest.fail('Invalid user configuration must fail before any model call')

    monkeypatch.setattr(Model, 'generate', unexpected_generation)
    params = {'user_model': 'user-a', 'generation_config': {'temperature': 'invalid'}}
    config = TaskConfig(
        datasets=['tau_bench'],
        dataset_args={'tau_bench': {'subset_list': ['airline'], 'extra_params': params}},
        limit=1,
    )
    with pytest.raises(ValidationError, match='temperature'):
        get_benchmark('tau_bench', config).load()


@pytest.mark.parametrize('agent,user', [('agent-b', 'user-a'), ('agent-a', 'user-b'), ('agent-b', 'user-b')])
def test_sequential_model_switch(monkeypatch: pytest.MonkeyPatch, agent: str, user: str) -> None:
    calls = []

    def reply(self: Model, **kwargs: Any) -> ModelOutput:
        calls.append(self.name)
        return _reply(self, **kwargs)

    monkeypatch.setattr(Model, 'generate', reply)
    for agent_name, user_name in [('agent-a', 'user-a'), (agent, user)]:
        state = _run(agent_name, user_name)
        assert 'error' not in state.metadata['task_result']
        assert [msg.content for msg in state.messages[1:]] == [user_name, agent_name, '###STOP###']
    assert calls == ['user-a', 'agent-a', 'user-a', user, agent, user]


def test_switch_endpoint_after_user_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    first, second = 'https://first.invalid/v1', 'https://second.invalid/v1'
    calls = []

    def reply(self: Model, input: list, **kwargs: Any) -> ModelOutput:
        calls.append((self.name, self.api.base_url))
        if self.api.base_url == first and self.name == 'user-a' and len(input) > 2:
            raise RuntimeError('user failed')
        return _reply(self, input, **kwargs)

    monkeypatch.setattr(Model, 'generate', reply)
    failed = _run('agent-a', 'user-a', first)
    assert failed.metadata['task_result']['error'] == 'user failed'
    calls.clear()
    recovered = _run('agent-a', 'user-a', second)
    assert 'error' not in recovered.metadata['task_result']
    assert calls == [('user-a', second), ('agent-a', second), ('user-a', second)]


def test_overlapping_episodes_with_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    from tau_bench.agents.tool_calling_agent import ToolCallingAgent
    from tau_bench.envs.user import LLMUserSimulationEnv

    solve = ToolCallingAgent.solve
    generate = LLMUserSimulationEnv.generate_next_message
    barrier = Barrier(2, timeout=10)
    followups = []

    def reply(self: Model, **kwargs: Any) -> ModelOutput:
        if self.name.startswith('agent-'):
            barrier.wait()
            if self.name == 'agent-fail':
                raise RuntimeError('scripted failure')
        elif len(kwargs['input']) > 2:
            followups.append(self.name)
        return _reply(self, **kwargs)

    monkeypatch.setattr(Model, 'generate', reply)
    with ThreadPoolExecutor(max_workers=2) as pool:
        failed = pool.submit(_run, 'agent-fail', 'user-a')
        success = pool.submit(_run, 'agent-b', 'user-b')
        assert failed.result().metadata['task_result']['error'] == 'scripted failure'
        assert [msg.content for msg in success.result().messages[1:]] == ['user-b', 'agent-b', '###STOP###']

    assert followups == ['user-b']
    assert ToolCallingAgent.solve is solve
    assert LLMUserSimulationEnv.generate_next_message is generate

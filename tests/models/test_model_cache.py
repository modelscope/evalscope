from typing import List

import pytest

from evalscope.api.messages import ChatMessage
from evalscope.api.model import GenerateConfig, ModelAPI, ModelOutput, get_model
from evalscope.api.model.model import ModelCache
from evalscope.api.registry import MODEL_APIS
from evalscope.api.tool import ToolChoice, ToolInfo


class FakeOpenAIBackend(ModelAPI):
    def generate(
        self,
        input: List[ChatMessage],
        tools: List[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        return ModelOutput(model=self.model_name, choices=[])


class FakeLiteLLMBackend(ModelAPI):
    def generate(
        self,
        input: List[ChatMessage],
        tools: List[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        return ModelOutput(model=self.model_name, choices=[])


@pytest.fixture
def fake_backends():
    MODEL_APIS['fake_openai_backend'] = FakeOpenAIBackend
    MODEL_APIS['fake_litellm_backend'] = FakeLiteLLMBackend
    ModelCache._models.clear()
    yield
    MODEL_APIS.pop('fake_openai_backend', None)
    MODEL_APIS.pop('fake_litellm_backend', None)
    ModelCache._models.clear()


def test_model_cache_key_includes_eval_type(fake_backends) -> None:
    first = get_model(model='shared-model', eval_type='fake_openai_backend', api_key='key')
    second = get_model(model='shared-model', eval_type='fake_litellm_backend', api_key='key')

    assert first is not second
    assert isinstance(first.api, FakeOpenAIBackend)
    assert isinstance(second.api, FakeLiteLLMBackend)


def test_same_eval_type_returns_memoized_model(fake_backends) -> None:
    first = get_model(model='shared-model', eval_type='fake_openai_backend', api_key='key')
    again = get_model(model='shared-model', eval_type='fake_openai_backend', api_key='key')

    assert again is first


def test_model_without_a_role_can_be_printed() -> None:
    model = get_model(model='example', eval_type='mock_llm')

    assert str(model) == 'Model(name=example, role=None)'
    assert model.role is None


def test_get_model_preserves_role_when_wrapping_an_api() -> None:
    api = FakeOpenAIBackend('example')
    judge = get_model(model=api, eval_type='fake_openai_backend', role='judge')
    other = get_model(model=api, eval_type='fake_openai_backend')

    assert judge.role == 'judge'
    assert other.role is None
    assert judge.api is other.api is api


def test_model_cache_separates_fields_that_share_a_string_prefix(fake_backends):
    first = get_model(model='shared', eval_type='fake_openai_backend', base_url='https://a.test/v1', api_key='key')
    second = get_model(model='shared', eval_type='fake_openai_backend', base_url='https://a.test/v1k', api_key='ey')

    assert first is not second
    assert first.api.base_url == 'https://a.test/v1'
    assert second.api.base_url == 'https://a.test/v1k'


def test_model_cache_does_not_alias_opaque_backend_arguments(fake_backends, monkeypatch):
    def initialize(self, *, model_name, transport, **kwargs):
        ModelAPI.__init__(self, model_name=model_name, **kwargs)
        self.transport = transport

    monkeypatch.setattr(FakeOpenAIBackend, '__init__', initialize)
    first_transport = object()
    second_transport = object()
    first = get_model(model='shared', eval_type='fake_openai_backend', model_args={'transport': first_transport})
    second = get_model(model='shared', eval_type='fake_openai_backend', model_args={'transport': second_transport})

    assert first is not second
    assert first.api.transport is first_transport
    assert second.api.transport is second_transport


def test_model_cache_keeps_secret_generation_headers_distinct(fake_backends):
    def get_fixture(token):
        return get_model(
            'shared',
            eval_type='fake_openai_backend',
            config=GenerateConfig(extra_headers={'Authorization': f'Bearer {token}'}),
        )

    first = get_fixture('fixture-a')
    second = get_fixture('fixture-b')
    assert first is not second
    assert first.config.extra_headers['Authorization'].get_secret_value() == 'Bearer fixture-a'
    assert second.config.extra_headers['Authorization'].get_secret_value() == 'Bearer fixture-b'
    assert get_fixture('fixture-a') is first

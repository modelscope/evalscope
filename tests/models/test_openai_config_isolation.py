from unittest.mock import Mock

from openai.types.chat import ChatCompletion

from evalscope.api.model import GenerateConfig, get_model
from evalscope.constants import EvalType
from evalscope.utils.argument_utils import get_supported_params


def test_openai_does_not_mutate_per_call_generation_config(monkeypatch):
    model = get_model(
        'fixture', EvalType.OPENAI_API, base_url='https://fixture.invalid/v1', api_key='test-key', memoize=False
    )
    model.api._valid_params = get_supported_params(model.api.client.chat.completions.create)
    response = ChatCompletion.model_validate(
        {
            'id': 'fixture',
            'object': 'chat.completion',
            'created': 1,
            'model': 'fixture',
            'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'ready'}, 'finish_reason': 'stop'}],
        }
    )
    create = Mock(return_value=response)
    monkeypatch.setattr(model.api.client.chat.completions, 'create', create)
    config = GenerateConfig(top_k=17, extra_body={'chat_template_kwargs': {'enable_thinking': False}})

    assert model.generate('test', config=config).message.text == 'ready'

    assert create.call_args.kwargs['extra_body'] == {'chat_template_kwargs': {'enable_thinking': False}, 'top_k': 17}
    assert config.extra_body == {'chat_template_kwargs': {'enable_thinking': False}}

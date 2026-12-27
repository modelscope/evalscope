"""Offline request-building coverage for OpenAI chat templates."""

import json
from pathlib import Path

import pytest

from evalscope.perf.arguments import Arguments
from evalscope.perf.plugin.api.openai_api import OpenaiPlugin
from evalscope.perf.plugin.datasets.openqa import OpenqaDatasetPlugin


@pytest.mark.parametrize('use_file', [False, True])
@pytest.mark.parametrize('content', ['Question: %p\nAnswer:', 'Static template text'])
def test_openai_query_template_preserves_chat_prompt(tmp_path: Path, use_file: bool, content: str) -> None:
    question = 'What does "hello" mean?\nGive an example.'
    dataset = tmp_path / 'openqa.jsonl'
    dataset.write_text(json.dumps({'question': question}) + '\n', encoding='utf-8')
    template_messages = [
        {'role': 'system', 'content': 'Answer concisely.'},
        {'role': 'user', 'content': content},
    ]
    template = json.dumps({'messages': template_messages})
    if use_file:
        template_file = tmp_path / 'request.json'
        template_file.write_text(template, encoding='utf-8')
        template = f'@{template_file}'
    args = Arguments(
        api='openai',
        model='test-model',
        dataset='openqa',
        dataset_path=str(dataset),
        apply_chat_template=True,
        query_template=template,
    )
    messages = next(OpenqaDatasetPlugin(args).build_messages())

    request = OpenaiPlugin(args).build_request(messages)

    if '%p' in content:
        assert request['messages'] == [
            template_messages[0],
            {'role': 'user', 'content': f'Question: {question}\nAnswer:'},
        ]
    else:
        assert request['messages'] == messages


def _build(template: dict, messages):
    args = Arguments(api='openai', model='test-model', query_template=json.dumps(template))
    return OpenaiPlugin(args).build_request(messages)


SYSTEM = {'role': 'system', 'content': 'Answer concisely.'}
WRAPPED = {'role': 'user', 'content': 'Question: %p'}


@pytest.mark.parametrize(
    ('template_key', 'extra_key'),
    [('max_tokens', 'max_completion_tokens'), ('max_completion_tokens', 'max_tokens')],
)
def test_extra_args_replace_the_template_output_limit(template_key: str, extra_key: str) -> None:
    args = Arguments(
        api='openai',
        model='test-model',
        query_template=json.dumps({'messages': [WRAPPED], template_key: 128}),
        extra_args={extra_key: 64},
    )

    request = OpenaiPlugin(args).build_request([{'role': 'user', 'content': 'Q1'}])

    assert request[extra_key] == 64
    assert template_key not in request


def test_openai_query_template_applies_to_every_turn() -> None:
    history = [{'role': 'user', 'content': 'Q1'}]
    first = _build({'messages': [SYSTEM, WRAPPED]}, history)
    history += [{'role': 'assistant', 'content': 'A1'}, {'role': 'user', 'content': 'Q2'}]

    second = _build({'messages': [SYSTEM, WRAPPED]}, history)

    assert second['messages'] == first['messages'] + [
        {'role': 'assistant', 'content': 'A1'},
        {'role': 'user', 'content': 'Question: Q2'},
    ]
    assert history[0] == {'role': 'user', 'content': 'Q1'}


def test_openai_query_template_substitutes_model_and_other_fields() -> None:
    template = {'model': '%m', 'stop': ['%m'], 'metadata': {'input': '%p'}, 'messages': [WRAPPED]}

    request = _build(template, [{'role': 'user', 'content': 'keep %m and %p'}])

    assert request['model'] == 'test-model'
    assert request['stop'] == ['test-model']
    assert request['metadata'] == {'input': 'keep %m and %p'}
    assert request['messages'] == [{'role': 'user', 'content': 'Question: keep %m and %p'}]


def test_openai_query_template_without_messages_fills_prompt_field() -> None:
    request = _build({'prompt': '%p'}, 'Q1')

    assert request['prompt'] == 'Q1'
    assert 'messages' not in request


def test_openai_query_template_multimodal_template_content() -> None:
    image = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AA=='}}
    template = {'messages': [{'role': 'user', 'content': [image, {'type': 'text', 'text': 'Question: %p'}]}]}

    request = _build(template, [{'role': 'user', 'content': 'Q1'}])

    assert request['messages'][0]['content'] == [image, {'type': 'text', 'text': 'Question: Q1'}]


@pytest.mark.parametrize(
    'content',
    ['Question: %p\nAnswer:', [{'type': 'text', 'text': 'Question: %p\nAnswer:'}]],
)
def test_openai_query_template_multimodal_dataset_content(content) -> None:
    image = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AA=='}}
    text = {'type': 'text', 'text': 'What is this?'}

    request = _build({'messages': [SYSTEM, {'role': 'user', 'content': content}]},
                     [{'role': 'user', 'content': [image, text]}])

    assert request['messages'] == [
        SYSTEM,
        {
            'role': 'user',
            'content': [{'type': 'text', 'text': 'Question: '}, image, text, {'type': 'text', 'text': '\nAnswer:'}],
        },
    ]

"""Offline request-building coverage for OpenAI Responses API query templates."""

import json
from pathlib import Path

import pytest

from evalscope.perf.arguments import Arguments
from evalscope.perf.plugin.api.openai_responses_api import OpenAIResponsesPlugin
from evalscope.perf.plugin.datasets.openqa import OpenqaDatasetPlugin


def _build(template: dict, messages):
    args = Arguments(api='openai_responses', model='test-model', query_template=json.dumps(template))
    return OpenAIResponsesPlugin(args).build_request(messages)


SYSTEM = {'role': 'system', 'content': 'Answer concisely.'}
WRAPPED = {'role': 'user', 'content': 'Question: %p'}


@pytest.mark.parametrize('use_file', [False, True])
@pytest.mark.parametrize('content', ['Question: %p\nAnswer:', 'Static template text'])
def test_responses_query_template_preserves_input_messages(tmp_path: Path, use_file: bool, content: str) -> None:
    question = 'What does "hello" mean?\nGive an example.'
    dataset = tmp_path / 'openqa.jsonl'
    dataset.write_text(json.dumps({'question': question}) + '\n', encoding='utf-8')
    template_input = [
        {'role': 'system', 'content': 'Answer concisely.'},
        {'role': 'user', 'content': content},
    ]
    template = json.dumps({'input': template_input})
    if use_file:
        template_file = tmp_path / 'request.json'
        template_file.write_text(template, encoding='utf-8')
        template = f'@{template_file}'
    args = Arguments(
        api='openai_responses',
        model='test-model',
        dataset='openqa',
        dataset_path=str(dataset),
        apply_chat_template=True,
        query_template=template,
    )
    messages = next(OpenqaDatasetPlugin(args).build_messages())

    request = OpenAIResponsesPlugin(args).build_request(messages)

    if '%p' in content:
        assert request['input'] == [
            template_input[0],
            {'role': 'user', 'content': f'Question: {question}\nAnswer:'},
        ]
    else:
        assert request['input'] == messages


def test_responses_query_template_string_input() -> None:
    request = _build({'input': 'Question: %p'}, [{'role': 'user', 'content': 'Q1'}])

    assert request['input'] == 'Question: Q1'


def test_responses_query_template_applies_to_every_turn() -> None:
    history = [{'role': 'user', 'content': 'Q1'}]
    first = _build({'input': [SYSTEM, WRAPPED]}, history)
    history += [{'role': 'assistant', 'content': 'A1'}, {'role': 'user', 'content': 'Q2'}]

    second = _build({'input': [SYSTEM, WRAPPED]}, history)

    assert second['input'] == first['input'] + [
        {'role': 'assistant', 'content': 'A1'},
        {'role': 'user', 'content': 'Question: Q2'},
    ]
    assert history[0] == {'role': 'user', 'content': 'Q1'}


def test_responses_query_template_substitutes_model_and_other_fields() -> None:
    template = {
        'model': '%m',
        'instructions': 'Model %m answering: %p',
        'metadata': {'input': '%p'},
        'input': [WRAPPED],
    }

    request = _build(template, [{'role': 'user', 'content': 'keep %m and %p'}])

    assert request['model'] == 'test-model'
    assert request['instructions'] == 'Model test-model answering: keep %m and %p'
    assert request['metadata'] == {'input': 'keep %m and %p'}
    assert request['input'] == [{'role': 'user', 'content': 'Question: keep %m and %p'}]


def test_responses_query_template_multimodal_template_content() -> None:
    image = {'type': 'input_image', 'image_url': 'data:image/png;base64,AA=='}
    template = {'input': [{'role': 'user', 'content': [image, {'type': 'input_text', 'text': 'Question: %p'}]}]}

    request = _build(template, [{'role': 'user', 'content': 'Q1'}])

    assert request['input'][0]['content'] == [image, {'type': 'input_text', 'text': 'Question: Q1'}]


@pytest.mark.parametrize(
    'content',
    ['Question: %p\nAnswer:', [{'type': 'input_text', 'text': 'Question: %p\nAnswer:'}]],
)
def test_responses_query_template_multimodal_dataset_content(content) -> None:
    image = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AA=='}}
    text = {'type': 'text', 'text': 'What is this?'}

    request = _build(
        {'input': [SYSTEM, {'role': 'user', 'content': content}]},
        [{'role': 'user', 'content': [image, text]}],
    )

    assert request['input'] == [
        SYSTEM,
        {
            'role': 'user',
            'content': [
                {'type': 'input_text', 'text': 'Question: '},
                {'type': 'input_image', 'image_url': 'data:image/png;base64,AA==', 'detail': 'auto'},
                {'type': 'input_text', 'text': 'What is this?'},
                {'type': 'input_text', 'text': '\nAnswer:'},
            ],
        },
    ]

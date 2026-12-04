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

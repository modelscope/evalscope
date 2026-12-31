"""OpenAI response exports can contain null tool_calls on ordinary assistant turns."""

import json

import pytest
from openai.types.chat import ChatCompletionMessage

from evalscope import TaskConfig, run_task
from evalscope.models.mockllm import MockLLM
from evalscope.models.utils.openai import chat_messages_from_openai


@pytest.mark.parametrize('tool_calls_field', ['absent', 'null', 'empty'])
def test_chat_history_accepts_assistant_without_tool_calls(tool_calls_field):
    assistant = ChatCompletionMessage(role='assistant', content='Earlier reply').model_dump(mode='json')
    if tool_calls_field == 'absent':
        assistant.pop('tool_calls')
    elif tool_calls_field == 'empty':
        assistant['tool_calls'] = []

    history = [
        {'role': 'user', 'content': 'First question'},
        assistant,
        {
            'role': 'assistant',
            'content': None,
            'tool_calls': [{
                'id': 'call-1',
                'type': 'function',
                'function': {'name': 'lookup', 'arguments': '{}'},
            }],
        },
        {'role': 'tool', 'tool_call_id': 'call-1', 'content': 'Tool result'},
        {'role': 'user', 'content': 'Next question'},
    ]

    parsed = chat_messages_from_openai('test-model', history)
    assert parsed[1].content == 'Earlier reply'
    assert parsed[1].tool_calls is None
    assert parsed[2].tool_calls[0].id == 'call-1'
    assert parsed[3].function == 'lookup'
    assert parsed[4].content == 'Next question'


def test_native_general_vqa_accepts_exported_assistant_messages(tmp_path, monkeypatch):
    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    row = {
        'messages': [
            {'role': 'user', 'content': 'How many apples?'},
            ChatCompletionMessage(role='assistant', content='Two').model_dump(mode='json'),
            {'role': 'user', 'content': 'What number is that?'},
        ],
        'answer': '2',
    }
    (data_dir / 'default_test.jsonl').write_text(json.dumps(row) + '\n', encoding='utf-8')
    monkeypatch.setattr(MockLLM, 'default_output', '2')
    monkeypatch.setattr('evalscope.report.gen_html_report_file', lambda *args, **kwargs: '')
    config = TaskConfig(
        model='null-tool-calls',
        eval_type='mock_llm',
        datasets=['general_vqa'],
        dataset_args={'general_vqa': {'local_path': str(data_dir), 'subset_list': ['default']}},
        work_dir=str(tmp_path / 'run'),
        no_timestamp=True,
    )

    report = run_task(config)['general_vqa']
    assert report.score == 1.0

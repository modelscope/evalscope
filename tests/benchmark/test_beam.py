"""Exercise a local BEAM conversation through prediction, judging, and reporting."""

import json
from pathlib import Path
from typing import Any

import pytest

from evalscope import TaskConfig, run_task
from evalscope.api.messages import ChatMessage
from evalscope.api.model import ModelOutput
from evalscope.metrics.judge.llm_judge import LLMJudge
from evalscope.models.mockllm import MockLLM


def test_beam_mock_conversation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / 'README.md').write_text(
        '---\nconfigs:\n- config_name: default\n  data_files:\n  - split: 100K\n    path: beam.jsonl\n---\n',
        encoding='utf-8',
    )
    dataset = tmp_path / 'beam.jsonl'
    dataset.write_text(
        json.dumps({
            'conversation_id': 'fixture',
            'chat': [[{'role': 'user', 'content': 'I registered.'}, {'role': 'assistant', 'content': 'Noted.'}]],
            'probing_questions': repr({
                'event_ordering': [{'question': 'Which event happened first?', 'rubric': ['registered', 'paid']}],
                'information_extraction': [{'question': 'What happened?', 'rubric': ['registered']}],
            }),
        }) + '\n',
        encoding='utf-8',
    )

    def generate(self: MockLLM, input: list[ChatMessage], **kwargs: Any) -> ModelOutput:
        assert len(input) == 3 and input[0].text == 'I registered.'
        reply = 'registered\npaid' if 'first?' in input[-1].text else 'registered'
        return ModelOutput.from_content('dummy', reply)

    calls: list[str] = []

    def judge(self: LLMJudge, messages: list[ChatMessage]) -> ModelOutput:
        prompt = messages[-1].text
        calls.append(prompt)
        reply = '{"same_event": true}' if prompt.startswith('First snippet:') else '{"score": 0.5}'
        return ModelOutput.from_content(self.model_id, reply)

    monkeypatch.setattr(MockLLM, 'generate', generate)
    monkeypatch.setattr(LLMJudge, 'generate', judge)
    reports = run_task(TaskConfig(
        model='dummy',
        eval_type='mock_llm',
        datasets=['beam'],
        dataset_args={'beam': {'local_path': str(tmp_path)}},
        judge={'models': [{'model_id': 'scripted'}]},
        work_dir=str(tmp_path / 'output'),
        no_timestamp=True,
        limit=1,
    ))
    report = reports['beam']
    assert report.num == 2 and report.score == 0.75
    assert len(calls) == 3


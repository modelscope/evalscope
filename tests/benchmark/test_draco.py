import json
from pathlib import Path
from typing import Any

import pytest

from evalscope import TaskConfig, run_task
from evalscope.api.agent import NativeAgentConfig
from evalscope.api.messages import ChatMessage, ChatMessageAssistant
from evalscope.api.model import ModelOutput
from evalscope.api.tool import ToolCall, ToolFunction
from evalscope.metrics.judge.llm_judge import LLMJudge
from evalscope.models.mockllm import MockLLM
from evalscope.report import Report


@pytest.mark.parametrize('exhausted', [False, True])
def test_draco_mock_evaluation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exhausted: bool) -> None:
    source = tmp_path / 'data'
    source.mkdir()
    rubric = {
        'id': 'report',
        'sections': [{
            'id': 'factual-accuracy',
            'criteria': [
                {'id': 'expected', 'requirement': 'Provides evidence.', 'weight': 10},
                {'id': 'penalty', 'requirement': 'Invents a source.', 'weight': -5},
            ],
        }],
    }
    (source / 'test.jsonl').write_text(
        json.dumps({'id': 'task-1', 'problem': 'Research this topic.', 'domain': 'Academic', 'answer': json.dumps(rubric)})
        + '\n',
        encoding='utf-8',
    )

    def predict(self: MockLLM, input: list[ChatMessage], **kwargs: Any) -> ModelOutput:
        assert input[0].text == 'Research this topic.'
        if exhausted and not kwargs.get('tools'):
            assert 'The research step budget is exhausted.' in input[-1].text
            return ModelOutput.from_content('mock', 'Here is the research report.')

        output = ModelOutput.from_content('mock', '')
        function = ToolFunction(name='submit', arguments={'answer': 'Here is the research report.'})
        if exhausted:
            function = ToolFunction(name='mock_search', arguments={})
        output.choices[0].message = ChatMessageAssistant(
            content='Still researching.' if exhausted else '',
            tool_calls=[ToolCall(id='call-1', function=function)],
        )
        return output

    def grade(self: LLMJudge, messages: list[ChatMessage]) -> ModelOutput:
        assert '<query>Research this topic.</query>' in messages[1].text
        assert '<response>\nHere is the research report.\n</response>' in messages[1].text
        return ModelOutput.from_content('scripted', '{"explanation":"It does.","criterion_status":"MET"}')

    monkeypatch.setattr(MockLLM, 'generate', predict)
    monkeypatch.setattr(LLMJudge, 'generate', grade)
    output = tmp_path / 'output'
    run_task(
        TaskConfig(
            model='draco-mock',
            eval_type='mock_llm',
            datasets=['draco'],
            dataset_args={'draco': {'local_path': str(source), 'subset_list': ['academic']}},
            judge={'models': [{'model_id': 'scripted'}]},
            work_dir=str(output),
            no_timestamp=True,
            eval_batch_size=1,
            agent_config=NativeAgentConfig(max_steps=1),
        )
    )
    report = Report.from_dict(json.loads((output / 'reports/draco-mock/draco.json').read_text(encoding='utf-8')))
    assert report.primary_metric_identity.name == 'normalized_score'
    assert report.num == 1
    assert {metric.identity.name: metric.score for metric in report.metrics} == {
        'normalized_score': 0.5,
        'pass_rate': 0.5,
    }

"""Offline coverage of LVBench's video prompt and released accuracy aggregation."""

import json
from pathlib import Path
from typing import Any

import datasets
import pytest

from evalscope import TaskConfig, run_task
from evalscope.api.evaluator import TaskState
from evalscope.api.messages import ChatMessage
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.models.mockllm import MockLLM
from evalscope.report import Report

QUESTION = 'What changed?\n(A) The sign\n(B) The door\n(C) The clock\n(D) The street'
VIDEO_ID = 'Video_12345'


def _config(tmp_path: Path, records: list[dict[str, Any]], **kwargs: Any) -> TaskConfig:
    source = tmp_path / 'data'
    source.mkdir()
    (source / 'test.jsonl').write_text('\n'.join(json.dumps(record) for record in records), encoding='utf-8')
    return TaskConfig(
        model='lvbench-mock',
        eval_type='mock_llm',
        datasets=['lvbench'],
        dataset_args={'lvbench': {'local_path': str(source), 'extra_params': {'video_dir': str(tmp_path / 'videos')}}},
        dataset_dir=str(tmp_path / 'cache'),
        work_dir=str(tmp_path / 'output'),
        no_timestamp=True,
        eval_batch_size=1,
        **kwargs,
    )


def _record(uid: str, response_question: str, answer: str, question_type: list[str]) -> dict[str, Any]:
    return {
        'uid': uid,
        'video_id': VIDEO_ID,
        'video_type': 'documentary',
        'question': response_question,
        'answer': answer,
        'question_type': question_type,
        'time_reference': '01:20-01:24',
    }


def test_mock_full_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(datasets.config, 'HF_DATASETS_CACHE', str(tmp_path / 'hf-cache'))
    records = [
        _record('1', QUESTION, 'B', ['reasoning', 'entity recognition']),
        _record('2', f'Again, {QUESTION}', 'A', ['reasoning']),
        _record('3', f'Finally, {QUESTION}', 'D', ['entity recognition']),
    ]
    responses = ['(B) The door changed.', 'Amazingly, I am not sure.', 'A']
    scripted = dict(zip((record['question'] for record in records), responses))
    seen = []

    def generate(self: MockLLM, input: list[ChatMessage], **kwargs: Any) -> ModelOutput:
        video, text = input[0].content
        assert video.type == 'video'
        assert video.video == str(tmp_path / 'videos' / f'{VIDEO_ID}.mp4')
        assert video.fps == 1.0 and video.start is None and video.end is None
        assert text.type == 'text' and '01:20' not in text.text
        prompt, instruction = text.text.split('\n\n', 1)
        assert 'without giving any explanation.' in instruction
        seen.append(prompt)
        return ModelOutput.from_content('lvbench-mock', scripted[prompt])

    monkeypatch.setattr(MockLLM, 'generate', generate)
    run_task(_config(tmp_path, records))
    assert sorted(seen) == sorted(scripted)
    report_path = tmp_path / 'output' / 'reports' / 'lvbench-mock' / 'lvbench.json'
    report = Report.from_dict(json.loads(report_path.read_text(encoding='utf-8')))
    assert report.primary_metric_identity.dimensions == {'question_type': 'all'}
    assert report.num == 3 and report.score == pytest.approx(1 / 3, abs=0.0001)
    metrics = {metric.identity.dimensions['question_type']: metric for metric in report.metrics}
    assert set(metrics) == {'all', 'reasoning', 'entity recognition'}
    for category in ('reasoning', 'entity recognition'):
        assert metrics[category].num == 2 and metrics[category].score == 0.5


@pytest.mark.parametrize('answer_format', ['{}', '({})', '{}.', '{})', '{}. The door changed.', '{} because the door changed.'])
def test_shuffled_choices_render_and_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer_format: str
) -> None:
    monkeypatch.setattr(datasets.config, 'HF_DATASETS_CACHE', str(tmp_path / 'hf-cache'))
    record = _record('1', QUESTION, 'B', ['reasoning'])
    config = _config(tmp_path, [record], seed=1)
    config.dataset_args['lvbench']['shuffle_choices'] = True
    adapter = get_benchmark('lvbench', config)
    sample = adapter.load_dataset()['default'][0]
    assert sample.target != record['answer']
    assert f'({sample.target}) The door' in sample.input[0].content[-1].text
    state = TaskState(
        'lvbench-mock',
        sample,
        output=ModelOutput.from_content('lvbench-mock', answer_format.format(sample.target)),
        completed=True,
    )
    assert adapter.calculate_metrics(state).score.value == {'accuracy': 1.0}


def test_bayes_at_n_reports_primary_accuracy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(datasets.config, 'HF_DATASETS_CACHE', str(tmp_path / 'hf-cache'))
    replies = iter(['B. The door changed.', 'A', '(B) The door changed.'])

    def generate(self: MockLLM, input: list[ChatMessage], **kwargs: Any) -> ModelOutput:
        return ModelOutput.from_content('lvbench-mock', next(replies))

    monkeypatch.setattr(MockLLM, 'generate', generate)
    config = _config(tmp_path, [_record('1', QUESTION, 'B', ['reasoning'])], repeats=3)
    config.dataset_args['lvbench']['aggregation'] = 'bayes_at_n'
    run_task(config)
    path = tmp_path / 'output' / 'reports' / 'lvbench-mock' / 'lvbench.json'
    report = Report.from_dict(json.loads(path.read_text(encoding='utf-8')))
    assert report.score == pytest.approx(0.6)
    assert report.primary_metric_identity.aggregation == 'bayes_at_n'
    assert report.primary_metric_identity.dimensions == {'n': 3, 'question_type': 'all'}

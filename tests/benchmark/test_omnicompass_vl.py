import json
from hashlib import sha256
from pathlib import Path
from typing import Any

import httpx
import pytest
from openai import APITimeoutError

from evalscope import TaskConfig, run_task
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.messages import ChatMessage, ContentText
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.omnicompass_vl import omnicompass_vl_adapter
from evalscope.benchmarks.omnicompass_vl.utils import parse_response, read_recovered_frames, region_scores
from evalscope.constants import ScoreStatus
from evalscope.models.mockllm import MockLLM


@pytest.mark.parametrize(
    ('response', 'expected'),
    [
        ('{"start_time":10,"end_time":20}', (10, 20)),
        ('timestamp evidence: [00:12, 00:20]', (12, 20)),
        ('from 15 sec through 25 sec', (15, 25)),
        ('no answer', None),
    ],
)
def test_temporal_parser(response: str, expected: tuple[float, float] | None) -> None:
    assert parse_response('TG', response) == expected


def test_grounding_pair_uses_mutual_overlap_per_keyframe() -> None:
    target = {'start_bbox': [0, 0, 100, 100], 'end_bbox': [0, 0, 100, 100]}
    text = [[0, 0, 75, 100], [0, 0, 50, 100]]
    image = [[25, 0, 100, 100], [0, 0, 100, 100]]
    scores = region_scores('SG', target, text, image)
    assert scores == {'text': 0.625, 'text_image': 0.875, 'cross_specification': 0.5}


def test_recovered_frames_require_a_matching_manifest(tmp_path: Path) -> None:
    manifest_dir = tmp_path / 'cache-revision'
    manifest_dir.mkdir()
    frame_path = manifest_dir / 'frame.jpg'
    frame_path.write_bytes(b'known frame')
    manifest = {
        'identity': {
            'source_sha256': 'e848275da68b4e0c80565d8ae4538ffb8bf92b3d63bdd68e21236a2f5c20288c',
            'nframe': 1,
            'max_side': 640,
            'jpeg_quality': 95,
        },
        'frames': [{'path': frame_path.name, 'timestamp_sec': 0.5, 'sha256': sha256(frame_path.read_bytes()).hexdigest()}],
    }
    (manifest_dir / 'sampling.json').write_text(json.dumps(manifest), encoding='utf-8')
    assert list(read_recovered_frames(tmp_path, 'oc_581', 1)) == [(0.5, b'known frame')]
    with pytest.raises(FileNotFoundError, match='No official recovery cache'):
        list(read_recovered_frames(tmp_path, 'oc_779', 1))
    frame_path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='frame checksum mismatch'):
        list(read_recovered_frames(tmp_path, 'oc_581', 1))


def test_malformed_and_unavailable_predictions_have_different_denominators() -> None:
    config = TaskConfig(model='dummy', datasets=['omnicompass_vl'], eval_type='mock_llm')
    adapter = get_benchmark('omnicompass_vl', config)
    sample = Sample(input='question', target='{"answer":"C"}', metadata={'task': 'QA'})
    state = TaskState(model='dummy', sample=sample)
    outputs = {
        'text': {'completion': 'C', 'error': None, 'stop_reason': 'stop'},
        'text_image': {'completion': '?', 'error': None, 'stop_reason': 'stop'},
    }
    raw = json.dumps(outputs)
    scored = adapter.match_score(raw, raw, sample.target, state)
    assert scored.value == {
        'accuracy_text': 1.0,
        'accuracy_text_image': 0.0,
        'cross_specification': 0.0,
        'overall_score_text': 1.0,
        'overall_score_text_image': 0.0,
    }
    outputs['text_image'].update(error='provider refusal', stop_reason='content_filter')
    raw = json.dumps(outputs)
    scored = adapter.match_score(raw, raw, sample.target, state)
    assert scored.status == ScoreStatus.SUCCESS
    assert scored.value == {'accuracy_text': 1.0, 'overall_score_text': 1.0}
    assert scored.metadata['excluded_settings'] == ['text_image']


@pytest.mark.parametrize('qa_failure', [None, 'refusal', 'text', 'text_image', 'both'])
def test_omnicompass_paired_mock_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, qa_failure: str | None
) -> None:
    annotations = tmp_path / 'annotations'
    annotations.mkdir()
    common = {
        'video_id': 'clip',
        'question_text': 'What does the text target do?',
        'question_text_image': 'What does the reference target do?',
        'duration_seconds': 10.0,
        'reference_image_path': 'reference.png',
        'video_path': 'clip.mp4',
    }
    (tmp_path / 'reference.png').write_bytes(b'local image fixture')
    (tmp_path / 'clip.mp4').touch()
    rows = [
        dict(common, question_id='tg', task='TG', ground_truth='{"start_time": 1, "end_time": 2}'),
        dict(
            common,
            question_id='sg',
            task='SG',
            ground_truth='{"start_bbox": [0,0,10,10], "end_bbox": [1,1,15,15]}',
            given_interval=[1.0, 2.0],
        ),
        dict(
            common,
            question_id='qa',
            task='QA',
            ground_truth='{"answer":"C"}',
            options='{"A":"one","B":"two","C":"three","D":"four","E":"five"}',
        ),
    ]
    (annotations / 'test.jsonl').write_text('\n'.join(json.dumps(row) for row in rows), encoding='utf-8')
    monkeypatch.setattr(omnicompass_vl_adapter, 'sample_frames', lambda path, count: [(0.0, b'local video frame')])

    def generate(self: MockLLM, input: list[ChatMessage], **kwargs: Any) -> ModelOutput:
        output = ModelOutput.from_content('dummy', 'C')
        prompt = input[-1].content[-1].text
        if 'Select the best option' in prompt:
            setting = 'text_image' if 'final image' in prompt else 'text'
            if qa_failure in {setting, 'both'}:
                raise APITimeoutError(request=httpx.Request('POST', 'https://example.test/v1/chat/completions'))
            if qa_failure == 'refusal' and setting == 'text':
                output.message.content = [ContentText(text='Declined', refusal=True)]
        return output

    monkeypatch.setattr(MockLLM, 'generate', generate)
    reports = run_task(
        TaskConfig(
            model='dummy',
            eval_type='mock_llm',
            datasets=['omnicompass_vl'],
            dataset_args={
                'omnicompass_vl': {
                    'local_path': str(annotations),
                    'extra_params': {'media_dir': str(tmp_path), 'nframe': 1},
                },
            },
            work_dir=str(tmp_path / 'run'),
            limit=1,
        )
    )
    report = reports['omnicompass_vl']
    primary = next(metric for metric in report.metrics if metric.identity.name == 'cross_specification')
    expected_subsets = {'TG', 'SG'} if qa_failure else {'TG', 'SG', 'QA'}
    assert primary.num == len(expected_subsets)
    assert {subset.name for category in primary.categories for subset in category.subsets} == expected_subsets
    has_transport_error = qa_failure in {'text', 'text_image', 'both'}
    assert report.execution_summary.incomplete == has_transport_error
    assert report.execution_summary.subsets['QA'].succeeded == int(not has_transport_error)
    assert report.execution_summary.subsets['QA'].errored == int(has_transport_error)
    if qa_failure is None:
        return

    path = next((tmp_path / 'run').glob('*/reviews/dummy/omnicompass_vl_QA.jsonl'))
    score = json.loads(path.read_text())['sample_score']['score']
    missing = ['text', 'text_image'] if qa_failure == 'both' else ['text' if qa_failure == 'refusal' else qa_failure]
    assert score['metadata']['excluded_settings'] == missing
    assert score['metadata'].get('transport_failed_settings', []) == (missing if has_transport_error else [])
    remaining = {'text', 'text_image'} - set(missing)
    assert score['value'] == {
        metric: 1.0
        for setting in remaining
        for metric in (f'accuracy_{setting}', f'overall_score_{setting}')
    }
    for setting in ('text', 'text_image'):
        accuracy = next((metric for metric in report.metrics if metric.identity.name == 'accuracy' and metric.identity.dimensions == {'setting': setting}), None)
        if setting in remaining:
            assert accuracy.num == 1 and accuracy.score == 1.0
        else:
            assert accuracy is None

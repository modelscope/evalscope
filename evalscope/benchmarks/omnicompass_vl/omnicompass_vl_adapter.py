import json
from pathlib import Path
from statistics import mean
from typing import Any

import httpx
from openai import APIConnectionError, APIStatusError

from evalscope.api.benchmark import BenchmarkMeta, VisionLanguageAdapter
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.messages import ChatMessageSystem, ChatMessageUser, Content, ContentImage, ContentText
from evalscope.api.metric import AggScore, SampleScore, Score
from evalscope.api.metric.scorer import EXECUTION_INCOMPLETE
from evalscope.api.model import Model, ModelOutput
from evalscope.api.registry import register_benchmark
from evalscope.constants import ScoreStatus, Tags
from evalscope.report import Report
from evalscope.report.report import normalize_score

from .utils import RECOVERY_VIDEOS, parse_response, read_media_path, read_recovered_frames, region_scores, sample_frames

SETTINGS = ('text', 'text_image')
TASKS = ('TG', 'SG', 'QA')
LETTERS = 'ABCDE'
PRIMARY_METRIC = 'cross_specification'
OVERALL_METRIC = 'overall_score'
THRESHOLDS = (30, 50, 70)
SETTING_METRICS = {
    **{
        f'{metric}_{setting}': (metric, {'setting': setting})
        for metric in ('iou', 'accuracy', OVERALL_METRIC)
        for setting in SETTINGS
    },
    **{
        f'accuracy_{setting}_{threshold}': ('accuracy', {'setting': setting, 'threshold': threshold / 100})
        for setting in SETTINGS
        for threshold in THRESHOLDS
    },
}

DESCRIPTION = """
## Overview

[OmniCompass-VL](https://arxiv.org/abs/2610.18829) measures target-guided understanding and grounding in videos.

## Task Description

- **Task Type**: Temporal grounding (TG), spatial grounding (SG), and multiple-choice video question answering (QA)
- **Input**: Timestamped visual frames and a question, with an additional reference image in the Text+Image setting
- **Output**: A time interval, two bounding boxes, or a multiple-choice answer letter
- **Domain**: Seven video domains, including sports, surveillance, and documentaries

## Key Features

- 820 videos and 2,460 paired Text and Text+Image annotations. Both settings use the same target and the same sampled video frames in separate requests.
- Annotations come from the [official release](https://huggingface.co/datasets/VCLab-PolyU/OmniCompass) under CC BY-NC-SA 4.0.
- The adapter covers the visual-language track without audio. The OmniCompass-AV track has a different input protocol.

## Evaluation Notes

- The main metric averages cross-specification consistency across the three tasks. QA requires both settings to answer correctly. Grounding measures the minimum overlap among each answer and ground truth and between the two answers. Spatial grounding averages the minima across its two keyframes.
- The report also provides single-setting mean IoU for grounding, accuracy at IoU thresholds 0.3/0.5/0.7, QA accuracy, and the mean of the three task scores per setting when all three are available. Successful but unparseable responses score zero. If a request fails in transport or returns a policy refusal, the report omits that setting and the paired consistency score. The other setting still contributes its single-setting metrics. A transport failure marks the run incomplete.
- The default samples 32 evenly spaced decoded frames, with original timestamps. Adjust `extra_params.nframe` to the model's image budget. Text+Image sends one more image for the reference. Install PyAV with `pip install av` before evaluation.
- The ModelScope dataset contains annotations. Extract the original media from the official release and set `extra_params.media_dir` to the directory containing `videos/` and `references/`. The media retain their original licenses.
- Both examples require `media_dir`. For a smoke run, add the following CLI option and set `--limit 1`.
  In Python, set `dataset_args['omnicompass_vl']['extra_params']` to the same options.
```bash
--dataset-args '{"omnicompass_vl":{"extra_params":{"media_dir":"/path/to/media","nframe":4}}}'
```
- The upstream release identifies two videos that require its decoder recovery. For a full run, use the official repository's `python code/extract_frames.py --data <media_dir> --video-id oc_581 --video-id oc_779 --nframe 32 --cache-dir <frame_cache>` with the same frame count as the evaluation, then set `extra_params.frame_cache` to that cache directory.
"""


@register_benchmark(
    BenchmarkMeta(
        name='omnicompass_vl',
        pretty_name='OmniCompass-VL',
        dataset_id='evalscope/OmniCompass-VL',
        dataset_revision='ded7e5b80ae4ff778569e375453856e068a929b2',
        description=DESCRIPTION,
        paper_url='https://arxiv.org/abs/2610.18829',
        tags=[Tags.MULTI_MODAL, Tags.VIDEO],
        eval_split='test',
        subset_list=list(TASKS),
        few_shot_num=0,
        evaluation_version='v1.0',
        metric_list=[PRIMARY_METRIC, 'iou', 'accuracy', OVERALL_METRIC],
        primary_metric=PRIMARY_METRIC,
        extra_params={
            'media_dir': {
                'type': 'str',
                'description': 'Directory containing extracted videos/ and references/.',
                'value': '',
            },
            'nframe': {'type': 'int', 'description': 'Uniformly sampled video frames per request.', 'value': 32},
            'frame_cache': {
                'type': 'str',
                'description': 'Official frame extractor cache for the two videos that need decoder recovery.',
                'value': '',
            },
        },
    )
)
class OmniCompassVLAdapter(VisionLanguageAdapter):
    """Evaluate paired visual-language OmniCompass questions."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.reformat_subset = True

    def record_to_sample(self, record: dict[str, Any]) -> Sample:
        task = record['task']
        ground_truth = json.loads(record['ground_truth'])
        if task == 'SG':
            start, end = record['given_interval']
            ground_truth.update(start_time=start, end_time=end)
            start_text, end_text = f'{start:.6f}'.rstrip('0').rstrip('.'), f'{end:.6f}'.rstrip('0').rstrip('.')
            instruction = (
                f'Locate the target at exactly {start_text} and {end_text} seconds. '
                'Use [left, top, right, bottom] boxes, with coordinates from 0 to 1000 and origin at the top left. '
                'Output only JSON with keys start_time, start_bbox, end_time, end_bbox.'
            )
        elif task == 'TG':
            instruction = (
                'Return only a JSON object with start_time and end_time in seconds from the start of the video.'
            )
        elif task == 'QA':
            options = json.loads(record['options'])
            instruction = '\n'.join(f'{letter}. {options[letter]}' for letter in LETTERS)
            instruction += '\n\nSelect the best option. Return only its letter.'
        else:
            raise ValueError(f'Unexpected OmniCompass-VL task {task!r}')

        duration = round(record['duration_seconds'], 1)
        prefix = f'Each timestamp is followed by a frame sampled uniformly across this {duration:g}-second video.'
        text_prompt = f'{prefix}\n\nQuestion: {record["question_text"]}\n\n{instruction}'
        image_prompt = (
            f'{prefix} The final image is the reference for the target.\n\n'
            f'Question: {record["question_text_image"]}\n\n{instruction}'
        )
        return Sample(
            input=[ChatMessageUser(content=text_prompt), ChatMessageUser(content=image_prompt)],
            target=json.dumps(ground_truth),
            subset_key=task,
            metadata={
                'task': task,
                'question_id': record['question_id'],
                'video_id': record['video_id'],
                'video_path': record['video_path'],
                'reference_image_path': record['reference_image_path'],
            },
        )

    def _on_inference(self, model: Model, sample: Sample) -> ModelOutput:
        media_dir = self.extra_params['media_dir']
        if not media_dir:
            raise ValueError('Set OmniCompass-VL extra_params.media_dir to the extracted official media directory.')
        root = Path(media_dir).expanduser().resolve()
        frame_count = int(self.extra_params['nframe'])
        if frame_count < 1:
            raise ValueError('OmniCompass-VL extra_params.nframe must be positive.')
        video_id = sample.metadata['video_id']
        if video_id in RECOVERY_VIDEOS:
            frame_cache = self.extra_params['frame_cache']
            if not frame_cache:
                raise ValueError(
                    f'Set OmniCompass-VL extra_params.frame_cache for the official recovery of {video_id}.'
                )
            sampled = read_recovered_frames(Path(frame_cache).expanduser(), video_id, frame_count)
        else:
            video = read_media_path(root, sample.metadata['video_path'])
            sampled = sample_frames(video, frame_count)
        reference = read_media_path(root, sample.metadata['reference_image_path'])
        frames: list[Content] = []
        for time, image in sampled:
            frames.extend(
                [
                    ContentText(text=f'Timestamp: {time:.6f}'.rstrip('0').rstrip('.') + ' seconds.'),
                    ContentImage(image=self._image_bytes_to_base64(image, default_format='jpeg'), detail='high'),
                ]
            )
        reference_image = ContentImage(image=self._image_bytes_to_base64(reference.read_bytes()), detail='high')
        system = [message for message in sample.input if isinstance(message, ChatMessageSystem)]
        prompts = [message.text for message in sample.input if isinstance(message, ChatMessageUser)]
        outputs = {}
        for setting, prompt in zip(SETTINGS, prompts, strict=True):
            content = list(frames)
            if setting == 'text_image':
                content.append(reference_image)
            content.append(ContentText(text=prompt))
            try:
                output = model.generate(input=[*system, ChatMessageUser(content=content)])
            except (APIConnectionError, APIStatusError, httpx.TransportError) as exc:
                if isinstance(exc, APIStatusError) and exc.status_code not in {408, 409, 429} and exc.status_code < 500:
                    raise
                output = ModelOutput(model=model.name, error=type(exc).__name__)
            stop_reason = output.stop_reason if not output.empty else None
            reply_content = [] if output.empty else output.message.content
            if isinstance(reply_content, list) and any(
                isinstance(part, ContentText) and part.refusal for part in reply_content
            ):
                stop_reason = 'content_filter'
            outputs[setting] = {
                'completion': output.completion,
                'error': output.error,
                'stop_reason': stop_reason,
            }
        return ModelOutput.from_content(model.name, json.dumps(outputs, ensure_ascii=False))

    def match_score(
        self, original_prediction: str, filtered_prediction: str, reference: str, task_state: TaskState
    ) -> Score:
        task = task_state.metadata['task']
        outputs = json.loads(original_prediction)
        failed = [
            name
            for name, output in outputs.items()
            if output['error'] is not None or output['stop_reason'] in {None, 'content_filter'}
        ]
        transport_failed = [name for name in failed if outputs[name]['stop_reason'] != 'content_filter']
        parsed = {
            name: None if name in failed else parse_response(task, output['completion'])
            for name, output in outputs.items()
        }
        raw_scores = region_scores(task, json.loads(reference), parsed['text'], parsed['text_image'])
        metrics = {}
        for name in SETTINGS:
            if name in failed:
                continue
            value = raw_scores[name]
            metrics[f'{OVERALL_METRIC}_{name}'] = value
            if task == 'QA':
                metrics[f'accuracy_{name}'] = value
            else:
                metrics[f'iou_{name}'] = value
                for threshold in THRESHOLDS:
                    metrics[f'accuracy_{name}_{threshold}'] = float(value >= threshold / 100)
        if not failed:
            metrics[PRIMARY_METRIC] = raw_scores[PRIMARY_METRIC]
        metadata = {'excluded_settings': failed}
        status = ScoreStatus.SUCCESS if metrics else ScoreStatus.EXCLUDED
        if transport_failed:
            metadata.update({EXECUTION_INCOMPLETE: True, 'transport_failed_settings': transport_failed})
            status = ScoreStatus.DEGRADED if metrics else ScoreStatus.TRANSPORT_ERROR
        return Score(
            value=metrics,
            prediction=original_prediction,
            extracted_prediction=json.dumps(parsed),
            metadata=metadata,
            status=status,
            main_score_name=PRIMARY_METRIC if not failed else None,
        )

    def aggregate_scores(self, sample_scores: list[SampleScore]) -> list[AggScore]:
        aggregates = super().aggregate_scores(sample_scores)
        for item in aggregates:
            if item.metric_name in SETTING_METRICS:
                item.metric_name, item.dimensions = SETTING_METRICS[item.metric_name]
        return aggregates

    def _on_generate_report(self, scores: dict[str, list[AggScore]], model_name: str) -> Report:
        report = super()._on_generate_report(scores, model_name)
        aggregates = [item for subset in scores.values() for item in subset]
        retained = []
        for metric in report.metrics:
            if metric.identity.name in (PRIMARY_METRIC, OVERALL_METRIC):
                values = [item.score for item in aggregates if item.identity == metric.identity]
                if metric.identity.name == OVERALL_METRIC and len(values) != len(TASKS):
                    continue
                if values:
                    metric.score = normalize_score(mean(values))
            retained.append(metric)
        report.metrics = retained
        return report

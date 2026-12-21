# Copyright (c) Alibaba, Inc. and its affiliates.
import json
from typing import Any, Dict

from evalscope.api.benchmark import BenchmarkMeta, VisionLanguageAdapter
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.metric import Score
from evalscope.api.metric.semantics import MetricSelector
from evalscope.api.registry import register_benchmark
from evalscope.benchmarks.general_qa_vqa_metrics import (
    METRIC_SCORE_KEYS,
    MetricScoringError,
    answer_to_target,
    calculate_metric_score,
)
from evalscope.constants import Tags
from evalscope.models.utils.openai import chat_messages_from_openai
from evalscope.utils.logger import get_logger

logger = get_logger()


@register_benchmark(
    BenchmarkMeta(
        name='general_vqa',
        pretty_name='General-VQA',
        description="""
## Overview

General-VQA is a customizable visual question answering benchmark for evaluating multimodal models.
It supports OpenAI-compatible message format with flexible image/video/audio input (local paths, URLs, or base64).

## Task Description

- **Task Type**: Visual Question Answering
- **Input**: Images/videos/audio + questions in OpenAI chat format
- **Output**: Free-form text answer
- **Flexibility**: Supports custom datasets via TSV/JSONL files

## Key Features

- OpenAI-compatible message format
- Supports multiple image/video/audio input methods (path, URL, base64)
- **Media placeholders**: Use ``<image N>`` / ``<video N>`` / ``<audio N>`` in plain-text user messages with indexed media columns (``image_1``, ``video_1``, ``audio_1``, etc.) for a simpler data format
- Flexible evaluation with BLEU and Rouge metrics
- Custom dataset support via local file loading
- Extensible for various VQA use cases

## Evaluation Notes

- Default configuration uses **0-shot** evaluation
- Default metrics: **BLEU**, **Rouge** (Rouge-L-R as main score)
- Evaluates on **test** split
- See [User Guide](https://evalscope.readthedocs.io/en/latest/advanced_guides/custom_dataset/vlm.html) for dataset format
""",  # noqa: E501
        tags=[Tags.QA, Tags.CUSTOM, Tags.MULTI_MODAL],
        dataset_id='general_vqa',
        metric_list=['BLEU', 'Rouge'],
        primary_metric=MetricSelector(
            name='rouge', aggregation='mean', dimensions={'variant': 'l', 'statistic': 'recall'}
        ),
        few_shot_num=0,
        train_split=None,
        eval_split='test',
        prompt_template=None,
        evaluation_version='v1.4',
    )
)
class GeneralVQAAdapter(VisionLanguageAdapter):
    """
    General VQA Adapter for custom multimodal evaluation.

    This adapter supports OpenAI-compatible message format for multimodal inputs:
    - TSV format: Tab-separated file with 'messages' and 'answer' columns
    - JSONL format: JSON lines with 'messages' and 'answer' fields

    The 'messages' field should be a JSON string (in TSV) or object (in JSONL)
    following OpenAI chat completion format with support for:
    - Text content: {"type": "text", "text": "..."}
    - Image URLs: {"type": "image_url", "image_url": {"url": "path/to/image.jpg"}}
    - Video URLs: {"type": "video_url", "video_url": {"url": "path/to/video.mp4"}}
    - Base64 images: {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}
    - Base64 videos: {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def load_from_disk(self, **kwargs):
        return super().load_from_disk(use_local_loader=True)

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        """
        Convert a data record to a Sample object.

        Args:
            record (Dict[str, Any]): Input data record with 'messages' and 'answer' fields.

        Returns:
            Sample: Sample object with input, target, and metadata.
        """
        messages_data = record.get('messages')
        answer = record.get('answer')

        # Parse messages if it's a JSON string (from TSV)
        if isinstance(messages_data, str):
            try:
                messages_data = json.loads(messages_data)
            except json.JSONDecodeError as e:
                logger.error(f'Failed to parse messages JSON: {e}')
                raise

        # Convert messages to ChatMessage objects using the standard OpenAI parser
        if isinstance(messages_data, list):
            media_indices = self._media_placeholder_indices(messages_data)
            if any(media_indices.values()):
                messages_data = self._resolve_media_placeholders(
                    messages_data,
                    image_map=self._extract_media(record, 'image', media_indices['image']),
                    video_map=self._extract_media(record, 'video', media_indices['video']),
                    audio_map=self._extract_media(record, 'audio', media_indices['audio']),
                )
            message_list = chat_messages_from_openai(model='', messages=messages_data)
        else:
            logger.warning(f'Unexpected messages format: {type(messages_data)}')
            message_list = []

        return Sample(input=message_list, target=answer_to_target(answer))

    def match_score(
        self, original_prediction: str, filtered_prediction: str, reference: str, task_state: TaskState
    ) -> Score:
        """
        Calculate evaluation scores by comparing prediction with reference.
        """
        # Initialize the score object with prediction details
        score = Score(
            extracted_prediction=filtered_prediction,
            prediction=original_prediction,
        )

        # The display string joins alternative answers with newlines.
        targets = task_state.target_values
        references = targets if len(targets) > 1 else reference
        for metric in self.metric_list:
            if metric not in METRIC_SCORE_KEYS:
                continue
            try:
                metric_score = calculate_metric_score(metric, filtered_prediction, references)
            except (ImportError, LookupError, MetricScoringError) as e:
                logger.error(f'Error calculating metric {metric}: {e}')
                score.value.update(dict.fromkeys(METRIC_SCORE_KEYS[metric], 0.0))
                score.metadata.setdefault('metric_errors', {})[metric] = f'{type(e).__name__}: {e}'
                continue
            score.value.update(metric_score)

        score.main_score_name = 'Rouge-L-R'
        return score

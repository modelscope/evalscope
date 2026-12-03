# Copyright (c) Alibaba, Inc. and its affiliates.

import re
from pathlib import Path
from typing import Any

from evalscope.api.benchmark import BenchmarkMeta, MultiChoiceAdapter, VisionLanguageAdapter
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.messages import ChatMessage, ChatMessageUser, ContentText, ContentVideo
from evalscope.api.metric import AggScore, MetricSelector, SampleScore
from evalscope.api.registry import register_benchmark
from evalscope.constants import Tags
from evalscope.utils.multi_choices import answer_character, format_letter_choices

QUESTION_TYPES = (
    'entity recognition',
    'event understanding',
    'key information retrieval',
    'temporal grounding',
    'reasoning',
    'summarization',
)
OPTION_LABEL = re.compile(r'(?m)^[ \t]*\(([A-D])\)[ \t]*')
ANSWER_LETTER = re.compile(r'\(?([A-D])\)?[.!]?(?=\s|$)')
OVERALL_ACCURACY = MetricSelector(name='accuracy', aggregation='mean', dimensions={'question_type': 'all'})
YOUTUBE_ID = re.compile(r'[A-Za-z0-9_-]{11}')
PROMPT_TEMPLATE = (
    '{question}\n{choices}\n\nPlease select the best answer from the options above and directly '
    'provide the letter representing your choice without giving any explanation.'
)


@register_benchmark(
    BenchmarkMeta(
        name='lvbench',
        pretty_name='LVBench',
        evaluation_version='v1.0',
        dataset_id='evalscope/LVBench',
        dataset_revision='148269bf6a59153eab3ef502be8eb4bb572151e6',
        paper_url='https://arxiv.org/abs/2406.08035',
        tags=[Tags.MULTI_MODAL, Tags.VIDEO, Tags.MULTIPLE_CHOICE],
        description="""
## Overview

LVBench evaluates whether multimodal models can retrieve information and reason over long videos.

## Task Description

- **Task Type**: Video multiple-choice question answering
- **Input**: A full video and a question with four options
- **Output**: One answer letter (A–D)
- **Domain**: Six video genres and six long-video understanding capabilities

## Key Features

- The [official release](https://huggingface.co/datasets/zai-org/LVBench) covers a range of video lengths.
  The longest videos are approximately two hours long.
- Each question may contribute to multiple capabilities. Every question is counted once in overall accuracy.
- The ModelScope repository carries the annotations and source video IDs under CC BY-NC-SA 4.0 for noncommercial
  research. The original video creators retain their media rights.

## Evaluation Notes

- Uses the paper's zero-shot prompt, deterministic answer-letter extraction, and the released scorer's overall and
  per-capability accuracy. The paper describes an LLM extraction fallback without a public implementation.
- Prepare full videos using the [official source instructions](https://github.com/zai-org/LVBench#download) and save
  them as `<YouTube ID>.mp4` in `extra_params.video_dir` (default: `<dataset_dir>/lvbench/videos`). For example, the
  first video file is `Cm73ma6Ibcs.mp4`.
- Load annotations directly with `MsDataset.load('evalscope/LVBench', split='test')`.
- The adapter sends the full video with a 1 FPS hint for supporting providers and retains clue timestamps as
  metadata. If the backend rejects a video for its size, re-encode the full timeline as a smaller, video-only MP4.
""",
        subset_list=['default'],
        eval_split='test',
        few_shot_num=0,
        allowed_few_shot_nums=(0,),
        metric_list=['acc'],
        primary_metric=OVERALL_ACCURACY,
        prompt_template=PROMPT_TEMPLATE,
        extra_params={
            'video_dir': {
                'type': 'str',
                'description': 'Directory containing the full videos named <YouTube ID>.mp4.',
                'value': '',
            },
        },
    )
)
class LVBenchAdapter(VisionLanguageAdapter, MultiChoiceAdapter):
    """Evaluate the official LVBench questions against locally prepared videos."""

    def record_to_sample(self, record: dict[str, Any]) -> Sample:
        parts = OPTION_LABEL.split(record['question'])
        if parts[1::2] != list('ABCD'):
            raise ValueError(f'Invalid LVBench options for question {record["uid"]!r}.')
        video_id = record['video_id']
        if not YOUTUBE_ID.fullmatch(video_id):
            raise ValueError(f'Invalid LVBench YouTube ID: {video_id!r}.')
        return Sample(
            input=parts[0].rstrip(),
            choices=[choice.rstrip() for choice in parts[2::2]],
            target=record['answer'],
            metadata={
                'uid': str(record['uid']),
                'video_id': video_id,
                'video_type': record['video_type'],
                'question_type': record['question_type'],
                'time_reference': record['time_reference'],
            },
        )

    def format_prompt_template(self, sample: Sample) -> str:
        choices = sample.choices or []
        options = '\n'.join(f'({answer_character(i)}) {choice}' for i, choice in enumerate(choices))
        return self.prompt_template.format(
            question=sample.input, choices=options, letters=format_letter_choices(choices)
        )

    def process_sample_str_input(self, sample: Sample, subset: str) -> list[ChatMessage]:
        video_dir = Path(self.extra_params.get('video_dir') or Path(self.dataset_dir) / 'lvbench' / 'videos')
        video_path = video_dir.expanduser().resolve() / f'{sample.metadata["video_id"]}.mp4'
        message = ChatMessageUser(
            content=[
                ContentVideo(video=str(video_path), format='mp4', fps=1.0),
                ContentText(text=self.process_sample_input(sample, subset)),
            ]
        )
        return self.process_sample_messages_input(sample.model_copy(update={'input': [message]}), subset)

    @property
    def primary_metric(self) -> MetricSelector | None:
        """Select the overall accuracy for the configured report aggregation."""
        selector = super().primary_metric
        if self.aggregation == 'bayes_at_n' and selector == OVERALL_ACCURACY:
            return OVERALL_ACCURACY.model_copy(update={'aggregation': 'bayes_at_n'})
        return selector

    def extract_answer(self, prediction: str, task_state: TaskState) -> str:
        """Accept a leading choice letter, including the punctuation used in LVBench options."""
        letter = ANSWER_LETTER.match(prediction.lstrip())
        return super().extract_answer(letter[1] if letter else prediction, task_state)

    def aggregate_scores(self, sample_scores: list[SampleScore]) -> list[AggScore]:
        aggregates = super().aggregate_scores(sample_scores)
        for aggregate in aggregates:
            aggregate.dimensions = {**aggregate.dimensions, 'question_type': 'all'}
        if self.aggregation != 'mean':
            return aggregates
        for question_type in QUESTION_TYPES:
            group = [
                score
                for score in sample_scores
                if question_type in (score.sample_metadata or {}).get('question_type', [])
            ]
            for aggregate in super().aggregate_scores(group):
                aggregate.dimensions = {'question_type': question_type}
                aggregates.append(aggregate)
        return aggregates

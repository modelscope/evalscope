# Copyright (c) Alibaba, Inc. and its affiliates.

import json
from collections import defaultdict
from copy import copy
from typing import Any, Dict, List

from evalscope.api.benchmark import AudioLanguageAdapter, BenchmarkMeta, MultiChoiceAdapter
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.messages import ChatMessage, ChatMessageUser, Content, ContentAudio, ContentText
from evalscope.api.metric import MetricSelector, Score
from evalscope.api.metric.scorer import AggScore, SampleScore
from evalscope.api.registry import register_benchmark
from evalscope.constants import Tags
from evalscope.utils.io_utils import bytes_to_base64
from evalscope.utils.logger import get_logger
from evalscope.utils.multi_choices import extract_answer_line

logger = get_logger()

LETTERS = ['A', 'B', 'C', 'D']

MMAU_PROMPT = r"""Answer the following multiple choice question based on the audio content. The last line of your response should be of the following format: 'ANSWER: [LETTER]' (without quotes) where [LETTER] is one of {letters}. Think step by step before answering.

{question}

{choices}"""  # noqa: E501


@register_benchmark(
    BenchmarkMeta(
        name='mmau',
        pretty_name='MMAU',
        dataset_id='lmms-lab/mmau',
        hf_dataset_id='lmms-lab/mmau',
        tags=[Tags.AUDIO, Tags.MULTIPLE_CHOICE],
        description="""
## Overview

MMAU (Massive Multitask Audio Understanding) is a comprehensive benchmark for evaluating audio understanding capabilities of multimodal large language models across diverse audio tasks.

## Task Description

- **Task Type**: Audio Understanding (Multiple Choice)
- **Input**: Audio recordings with multiple-choice questions
- **Output**: Correct answer choice (A/B/C/D)
- **Domain**: Speech, Sound, Music

## Key Features

- Large-scale audio understanding benchmark
- Covers multiple audio domains (speech, environmental sounds, music)
- Multiple-choice format with 4 options
- Scores the `test_mini` split; the full `test` split ships without answers (`'NA'`)
- Per-category accuracy reporting

## Evaluation Notes

- Default configuration uses **test_mini** split
- Primary metric: **Accuracy** (exact match on predicted letter)
- Uses the last `ANSWER:` line containing only a single choice letter (case-insensitive, with optional brackets or Markdown bold); a bare choice letter is also accepted.
- Unparseable replies score zero. Natural-language answers are not mapped to choices.
- Evaluation version **v1.1** excludes the unlabeled `test` split and removes guessed answers.
- Reports overall accuracy and per-task-category accuracy
- Prompt includes chain-of-thought instruction
- Requires an OpenAI-compatible server that supports the `input_audio` content part for audio input.
""",
        subset_list=['test_mini'],
        eval_split='test_mini',
        metric_list=[{'acc': {'allow_inclusion': True}}],
        primary_metric=MetricSelector(name='accuracy', dimensions={'scope': 'overall'}),
        prompt_template=MMAU_PROMPT,
        evaluation_version='v1.2',
    )
)
class MMAUAdapter(AudioLanguageAdapter, MultiChoiceAdapter):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.split_as_subset = True

    @staticmethod
    def _format_prompt(question: str, choices: List[str]) -> str:
        return MMAU_PROMPT.format(
            letters=', '.join(LETTERS[: len(choices)]),
            question=question,
            choices='\n'.join(f'{LETTERS[i]}. {choice}' for i, choice in enumerate(choices)),
        )

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        question = record['question']
        choices = json.loads(record['choices']) if isinstance(record['choices'], str) else record['choices']
        answer_text = record['answer']

        # Some test_mini questions repeat the correct answer at multiple positions.
        matches = [
            LETTERS[i] for i, choice in enumerate(choices) if choice.strip().lower() == answer_text.strip().lower()
        ]
        if not matches:
            raise ValueError(f'MMAU answer {answer_text!r} is not one of the choices {choices}.')

        input_text = self._format_prompt(question, choices)
        content_list: List[Content] = [ContentText(text=input_text)]

        # Add audio
        audio_base64 = bytes_to_base64(record['audio']['bytes'], format='wav', add_header=True, content_type='audio')
        content_list.append(ContentAudio(audio=audio_base64, format='wav'))

        return Sample(
            input=[ChatMessageUser(content=content_list)],
            choices=choices,
            target=matches[0] if len(matches) == 1 else matches,
            metadata={
                'question': question,
                'task': record.get('task', ''),
                'answer': answer_text,
                'audio_id': record.get('audio_id', ''),
            },
        )

    def process_sample_messages_input(self, sample: Sample, subset: str) -> List[ChatMessage]:
        """Render the final choice order after the loader remaps the target."""
        messages = super().process_sample_messages_input(sample, subset)
        if self.shuffle_choices is False or self.shuffle_choices is None:
            return messages

        user = messages[-1]
        text = self._format_prompt(sample.metadata['question'], sample.choices)
        messages[-1] = user.model_copy(update={'content': [ContentText(text=text), *user.content[1:]]})
        return messages

    def extract_answer(self, prediction: str, task_state: TaskState) -> str:
        """Read the last explicit single-choice answer without guessing from prose."""
        for line in reversed(prediction.splitlines()):
            answer = extract_answer_line(line.replace('**', ''))
            if answer is not None:
                letter = answer.strip(' *().[]').upper()
                if letter in LETTERS:
                    return letter
        letter = prediction.strip().strip(' *().[]').upper()
        return letter if letter in LETTERS else ''

    def match_score(
        self, original_prediction: str, filtered_prediction: str, reference: str, task_state: TaskState
    ) -> Score:
        """Score equivalent letters as a single choice, including with strict accuracy."""
        labels = task_state.target_values
        if len(labels) < 2:
            return super().match_score(original_prediction, filtered_prediction, reference, task_state)

        # Strict metrics read a single reference from the state. Keep the actual labels in the review.
        state = copy(task_state)
        state.target = labels[0]
        prediction = labels[0] if filtered_prediction in labels else filtered_prediction
        score = super().match_score(original_prediction, prediction, labels[0], state)
        score.extracted_prediction = filtered_prediction
        return score

    def aggregate_scores(self, sample_scores: List[SampleScore]) -> List[AggScore]:
        """Aggregate scores with overall and per-task category accuracy."""
        sample_scores = [ss for ss in sample_scores if ss.score.status.is_usable and ss.score.main_value is not None]
        total = len(sample_scores)
        if total == 0:
            return []

        total_correct = sum(ss.score.main_value for ss in sample_scores)
        overall_acc = total_correct / total

        agg_scores: List[AggScore] = [
            AggScore(metric_name='accuracy', dimensions={'scope': 'overall'}, score=overall_acc, num=total)
        ]

        # Per-task category accuracy
        group_totals: Dict[str, int] = defaultdict(int)
        group_correct: Dict[str, float] = defaultdict(float)
        for ss in sample_scores:
            task = (ss.sample_metadata or {}).get('task', 'unknown')
            group_totals[task] += 1
            group_correct[task] += ss.score.main_value

        for task_name in sorted(group_totals.keys()):
            task_acc = group_correct[task_name] / group_totals[task_name]
            agg_scores.append(
                AggScore(
                    metric_name='accuracy',
                    dimensions={'task': task_name},
                    score=task_acc,
                    num=group_totals[task_name],
                )
            )
            logger.info(f'MMAU {task_name} accuracy: {task_acc:.2%}')

        logger.info(f'MMAU overall accuracy: {overall_acc:.2%}')
        return agg_scores

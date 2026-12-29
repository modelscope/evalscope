# Copyright (c) Alibaba, Inc. and its affiliates.
from evalscope.api.benchmark import BenchmarkMeta, Text2ImageAdapter
from evalscope.api.evaluator import TaskState
from evalscope.api.metric import MetricSelector
from evalscope.api.metric.scorer import Score
from evalscope.api.registry import get_metric, register_benchmark
from evalscope.constants import ScoreStatus, Tags
from evalscope.utils.function_utils import thread_safe


@register_benchmark(
    BenchmarkMeta(
        name='evalmuse',
        pretty_name='EvalMuse',
        evaluation_version='v1.1',
        dataset_id='evalscope/T2V-Eval-Prompts',
        description="""
## Overview

EvalMuse is a text-to-image benchmark that evaluates the quality and semantic alignment of generated images using fine-grained analysis with the FGA-BLIP2Score metric.

## Task Description

- **Task Type**: Text-to-Image Generation Evaluation
- **Input**: Text prompt for image generation
- **Output**: Generated image evaluated for quality and semantic fidelity
- **Metric**: FGA-BLIP2Score (Fine-Grained Analysis with BLIP-2)

## Key Features

- Fine-grained semantic alignment evaluation
- Uses BLIP-2 vision-language model for scoring
- Evaluates both image quality and prompt adherence
- Supports diverse prompt categories
- Objective, reproducible metrics

## Evaluation Notes

- Default configuration uses **0-shot** evaluation
- Only **FGA_BLIP2Score** metric is supported
- Evaluates images from the **test** split
- Can evaluate pre-generated images or generate new ones
""",
        tags=[Tags.TEXT_TO_IMAGE],
        subset_list=['EvalMuse'],
        metric_list=['FGA_BLIP2Score'],
        primary_metric=MetricSelector(name='fga_blip2_score', aggregation='mean', dimensions={'scope': 'overall'}),
        few_shot_num=0,
        train_split=None,
        eval_split='test',
    )
)
class EvalMuseAdapter(Text2ImageAdapter):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        metric_entry = self.metric_list[0]
        metric_name = list(metric_entry.keys())[0] if isinstance(metric_entry, dict) else metric_entry
        assert len(self.metric_list) == 1 and metric_name == 'FGA_BLIP2Score', (
            'Only FGA_BLIP2Score is supported for EvalMuse'
        )

    @thread_safe
    def match_score(
        self, original_prediction: str, filtered_prediction: str, reference: str, task_state: TaskState
    ) -> Score:
        # Get prediction and prompt from task state
        image_path = task_state.metadata.get('image_path', original_prediction)

        # Initialize the score object with prediction details
        score = Score(
            extracted_prediction=image_path,
            prediction=image_path,
        )

        metric_entry = self.metric_list[0]
        metric_name = next(iter(metric_entry)) if isinstance(metric_entry, dict) else metric_entry
        try:
            metric_args = self.get_metric_args(metric_name)
            metric_cls = get_metric(metric_name)
            metric_func = metric_cls(**metric_args)
            metric_score = metric_func(image_path, task_state.metadata)[0]
            self._record_metric_result(score, metric_name, metric_score)
        except Exception as error:
            self._record_metric_result(score, metric_name, Score(status=ScoreStatus.EXCLUDED, explanation=str(error)))

        if score.metadata.get('metric_errors'):
            score.status = ScoreStatus.EXCLUDED
        return score

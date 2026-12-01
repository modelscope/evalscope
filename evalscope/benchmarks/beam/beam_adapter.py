from collections import defaultdict
from collections.abc import Sequence
from statistics import mean
from typing import Any

from evalscope.api.benchmark import BenchmarkMeta, DefaultDataAdapter
from evalscope.api.dataset import DataLoader, Dataset, Sample
from evalscope.api.judge import JudgeContext, JudgeDefinition
from evalscope.api.messages import ChatMessageUser, dict_to_chat_message
from evalscope.api.metric import AggScore, SampleScore
from evalscope.api.metric.semantics import MetricSelector
from evalscope.api.registry import register_benchmark
from evalscope.constants import ScoringPolicy, Tags

from .utils import BEAM_SCORE, beam_judge_definition, probe_questions

_SCALES = ('100K', '500K', '1M', '10M')
_LONGEST_SCALE = '10M'
_QUESTION_PROMPT = '\n            NOTE: Only provide the answer without any explanations. \n            Question: '


@register_benchmark(
    BenchmarkMeta(
        name='beam',
        pretty_name='BEAM',
        dataset_id='evalscope/BEAM',
        dataset_revision='e6e81268da5f232e7ba48ba4eeb75da07a239b00',
        evaluation_version='v1.0',
        tags=[Tags.QA, Tags.LONG_CONTEXT],
        subset_list=['100K'],
        default_subset='default',
        eval_split='100K',
        few_shot_num=0,
        few_shot_mode='disabled',
        metric_list=[BEAM_SCORE],
        primary_metric=MetricSelector(name=BEAM_SCORE, aggregation='mean', dimensions={'ability': 'all'}),
        aggregation='mean',
        description="""
## Overview

BEAM evaluates whether a model can recall and apply information from very long multi-session conversations. This adapter runs the full-context baseline.

## Task Description

- **Task Type**: Long-context conversational memory question answering
- **Input**: Original user and assistant turns followed by one probing question
- **Output**: A short answer. Event-ordering questions use one event per line.
- **Domain**: Recall, preference following, temporal reasoning, and seven other memory abilities

## Key Features

- 100 conversations and 2,000 probing questions across four published scales.
- The default `100K` split is called 128K in the paper. Set `dataset_args.beam.subset_list` to select one or more scales from `100K`, `500K`, `1M`, and `10M`.
- The ModelScope mirror preserves both official releases. Each question sees the same original history independently.
- The sample limit counts conversations. Start with `--limit 1` for the 20 probes from one conversation.

## Evaluation Notes

- The [reference grader](https://github.com/mohammadtavakoli78/BEAM/tree/b2da22eac88bb0874c64665f13457eb99835774a/src/evaluation) assigns 0, 0.5, or 1 per rubric criterion. Event ordering uses normalized Kendall tau-b after the judge aligns events one-to-one. Undefined rank correlation is scored zero.
- Each ability score averages the probes within each conversation, then gives each scored conversation equal weight. The overall score for a scale averages its available ability scores.
- The reference uses one `gpt-4.1-mini` judge at temperature 0. Invalid judge replies exclude the affected probes.
- Choose a model and transport that can accept the full conversation and output budget. EvalScope sends the complete history and starts each probe independently, so reference runs that trim history or carry over earlier probes use different inputs. This adapter covers the full-context baseline.
""",
    )
)
class BeamAdapter(DefaultDataAdapter):
    """Evaluate full-context memory on the BEAM conversations."""

    scoring_policy = ScoringPolicy.JUDGE_ONLY
    _suppress_doc_sample_example = True

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.split_as_subset = True

    def load_subset(self, subset: str, data_loader: type[DataLoader]) -> Dataset:
        """Load each published scale using its ModelScope configuration."""
        if subset not in _SCALES:
            raise ValueError(f'Unknown BEAM scale {subset!r}. Select one of {_SCALES}.')
        if subset == _LONGEST_SCALE:
            with self._temporary_attribute('default_subset', '10m'):
                return super().load_subset(subset, data_loader)
        return super().load_subset(subset, data_loader)

    def record_to_sample(self, record: dict[str, Any]) -> list[Sample]:
        """Expand a conversation into independent questions without exposing the rubrics."""
        chat = record['chat']
        if 'plans' in record:
            batches = (
                turn
                for plan in chat
                for group in plan.values()
                if group is not None
                for batch in group
                for turn in batch['turns']
            )
        else:
            batches = iter(chat)
        history = [
            dict_to_chat_message({'role': message['role'], 'content': message['content']})
            for batch in batches
            for message in batch
        ]
        return [
            Sample(
                input=[*history, ChatMessageUser(content=_QUESTION_PROMPT + question)],
                target='',
                metadata={'conversation_id': record['conversation_id'], 'ability': ability, 'rubric': rubric},
            )
            for ability, question, rubric in probe_questions(record['probing_questions'])
        ]

    def judge_definition(self, context: JudgeContext) -> JudgeDefinition:
        """Build the rubric or event-alignment judge cases for a single answer."""
        return beam_judge_definition(context)

    def aggregate_scores(self, sample_scores: Sequence[SampleScore]) -> list[AggScore]:
        """Report the overall score and the official ability breakdown."""
        aggregates = super().aggregate_scores(sample_scores)
        for aggregate in aggregates:
            aggregate.dimensions = {**aggregate.dimensions, 'ability': 'all'}

        scores_by_ability: dict[str, list[SampleScore]] = defaultdict(list)
        for sample in sample_scores:
            scores_by_ability[sample.sample_metadata['ability']].append(sample)
        ability_aggregates = []
        for ability, scores in sorted(scores_by_ability.items()):
            ability_scores = super().aggregate_scores(scores)
            for aggregate in ability_scores:
                aggregate.dimensions = {**aggregate.dimensions, 'ability': ability}
                if self.aggregation == 'mean':
                    by_conversation: dict[str | int, list[float]] = defaultdict(list)
                    for sample in scores:
                        if aggregate.metric_name in sample.score.value:
                            by_conversation[sample.sample_metadata['conversation_id']].append(
                                sample.score.value[aggregate.metric_name]
                            )
                    aggregate.score = mean(mean(probes) for probes in by_conversation.values())
                    aggregate.num_correct = None
            ability_aggregates.extend(ability_scores)

        if self.aggregation == 'mean':
            for aggregate in aggregates:
                aggregate.score = mean(
                    item.score for item in ability_aggregates if item.metric_name == aggregate.metric_name
                )
                aggregate.num_correct = None
        return aggregates + ability_aggregates

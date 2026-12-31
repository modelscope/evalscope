import json
from collections import defaultdict
from typing import Any

from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.benchmark.adapters.decision_adapter import DecisionAdapter
from evalscope.api.dataset import Sample
from evalscope.api.metric import AggScore, MetricSelector, SampleScore
from evalscope.api.registry import register_benchmark
from evalscope.constants import ScoreStatus, Tags


@register_benchmark(
    BenchmarkMeta(
        name='jevbench',
        pretty_name='JevBench public subset',
        tags=[Tags.DECISION],
        dataset_id='evalscope/jevbench',
        eval_split='test',
        train_split=None,
        evaluation_version='v1.2',
        subset_list=['default'],
        metric_list=['public_accuracy'],
        primary_metric=MetricSelector(name='public_accuracy', aggregation='official'),
        description="""
## Overview

Public 231 Benchmark Heaven decisions, preserving original rubrics and labels.

## Task Description

- **Task Type**: Typed text decisions
- **Input**: State and one question with named options or ordered levels
- **Output**: Choice, probability of yes, or ordinal score distribution
- **Domain**: Text understanding and decision making

## Key Features

- Pinned Benchmark Heaven public snapshot: 72 original, 48 easy and 111 hard tasks (139 Choice, 74 Noul, 18 Score)
- Source: [fstandhartinger/jevbench](https://github.com/fstandhartinger/jevbench/tree/609a664e81f46e03731600bd7bd9f1b7a61257c5); MIT-licensed public records
- Preserves option order, source IDs and rubric descriptions
- Uses the ModelScope public-task mirror; the official Hugging Face JevBench repository contains leaderboard results, not these task records
- Supports System One and native AutoTrust APIs within their declared capabilities

## Evaluation Notes

- Zero-shot deterministic grading; gold answers and provenance never enter requests
- Primary: public-subset accuracy (missing predictions count as wrong); also family-macro accuracy, per-kind probability metrics and Score expected-value errors
- Four- and five-level Score tasks keep their original rubrics; AutoTrust fixed-six-level services reject these tasks explicitly
- Invalid responses are excluded from ordinary metrics and reflected in execution coverage
- Public scorer: probability sum tolerance 0.001; normalize only above that within 0.02; Noul ties select no
- This public snapshot does not produce the full JevBench Composite or Capability leaderboard metrics
""",
    )
)
class JevbenchAdapter(DecisionAdapter):
    """Evaluate JevBench public subset through a typed decision service."""

    probability_sum_tolerance = 0.02
    aggregate_empty_scores = True
    normalization_threshold = 0.001
    noul_use_argmax = True

    def record_to_sample(self, record: dict[str, Any]) -> Sample:
        """Unpack the lossless JSON column used by the public Parquet mirror."""
        if 'record_json' in record:
            record = json.loads(record['record_json'])
        return super().record_to_sample(record)

    def aggregate_subset(self, subset: str, sample_scores: list[SampleScore]) -> list[AggScore]:
        """Include missing public predictions in the accuracy and family-macro denominators."""
        aggregates = [a for a in super().aggregate_scores(sample_scores) if a.metric_name != 'family_macro']
        predictions = {
            sample.sample_id: sample.score.metadata['decision']['correct']
            for sample in sample_scores
            if (sample.score.metadata or {}).get('decision')
        }
        families = defaultdict(list)
        outcomes = []
        for sample in self.test_dataset[subset]:
            correct = predictions.get(sample.id, 0.0)
            if sample.metadata['family']:
                families[sample.metadata['family']].append(correct)
            outcomes.append(correct)
        if outcomes:
            metadata = {
                'missing_predictions_count_as_wrong': True,
                'valid_predictions': len(predictions),
                'strict_sum_tolerance': 0.001,
                'headline_sum_tolerance': 0.02,
            }
            aggregates.append(
                AggScore(
                    metric_name='public_accuracy',
                    aggregation='official',
                    score=sum(outcomes) / len(outcomes),
                    num=len(outcomes),
                    metadata=metadata,
                )
            )
        if families:
            aggregates.append(
                AggScore(
                    metric_name='family_macro',
                    aggregation='official',
                    score=sum(sum(v) / len(v) for v in families.values()) / len(families),
                    num=len(outcomes),
                    metadata={**metadata, 'family_count': len(families)},
                )
            )
        return aggregates + self._paraphrase_scores(subset, sample_scores)

    def _paraphrase_scores(self, subset: str, sample_scores: list[SampleScore]) -> list[AggScore]:
        # The dataset reindexes copies in repeat order before inference. Build the
        # requested pairs from that plan so failed predictions cannot shift pairing.
        groups: dict[tuple[str, int], list[Sample]] = defaultdict(list)
        for sample in self.test_dataset[subset]:
            group = sample.metadata.get('source_group')
            source_id = sample.metadata.get('source_id')
            if group and source_id and group != source_id and sample.id is not None:
                groups[group, sample.id % self.repeats].append(sample)

        decisions = {
            sample.sample_id: (sample.score.metadata or {}).get('decision')
            for sample in sample_scores
            if sample.score.status != ScoreStatus.EXCLUDED
        }
        requested = valid = agree = both_correct = unpaired = 0
        for members in groups.values():
            if len(members) == 1:
                unpaired += 1
            if len(members) != 2:
                continue
            first, second = members
            left, right = first.metadata, second.metadata
            if (
                left['source_id'] == right['source_id']
                or left.get('continuous')
                or right.get('continuous')
                or any(left[key] != right[key] for key in ('decision_kind', 'decision_gold', 'decision_labels'))
            ):
                continue
            requested += 1
            a, b = decisions.get(first.id), decisions.get(second.id)
            if not a or not b:
                continue
            if a.get('predicted') not in left['decision_labels'] or b.get('predicted') not in right['decision_labels']:
                continue
            valid += 1
            agree += a['predicted'] == b['predicted']
            both_correct += a['correct'] == b['correct'] == 1.0

        if not requested:
            return []
        metadata = {'valid_pairs': valid, 'requested_pairs': requested, 'unpaired_samples': unpaired}
        aggregates = [
            AggScore(
                metric_name='pair_both_correct',
                aggregation='official',
                score=both_correct / requested,
                num=requested,
                metadata=metadata,
            )
        ]
        if valid:
            aggregates.append(
                AggScore(
                    metric_name='pair_agreement',
                    aggregation='official',
                    score=agree / valid,
                    num=valid,
                    metadata=metadata,
                )
            )
        return aggregates

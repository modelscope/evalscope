# Copyright (c) Alibaba, Inc. and its affiliates.
from collections import defaultdict
from math import isfinite
from typing import Any, Dict, List, Optional

from evalscope.api.metric import Aggregator, AggScore, SampleScore
from evalscope.api.registry import register_aggregation
from evalscope.metrics.utils.functions import mean
from evalscope.utils.logger import get_logger

logger = get_logger()


def collect_metric_names(scores: List[SampleScore]) -> List[str]:
    """Collect metric names across all samples, in first-seen order.

    A sample may carry no value for a metric, so the name set cannot be read off ``scores[0]``.
    """
    metric_names: Dict[str, None] = {}
    for sample_score in scores:
        for metric_name in sample_score.score.value:
            metric_names.setdefault(metric_name, None)
    return list(metric_names)


def has_binary_outcomes(scores: List[SampleScore], metric_name: str) -> bool:
    """Require success/failure outcomes before estimating a pass probability."""
    if any(score.score.value[metric_name] not in (0, 1) for score in scores if metric_name in score.score.value):
        logger.warning(
            f'Skipping pass aggregation for metric {metric_name!r}: outcomes must be binary (0 or 1). '
            'The mean is retained; use mean aggregation for partial-credit or continuous metrics.'
        )
        return False
    return True


def collect_planned_attempts(
    scores: List[SampleScore], metric_name: str
) -> Dict[Any, Dict[int, Optional[SampleScore]]]:
    """Keep every planned position so unavailable attempts cannot shift later trials forward."""
    grouped: Dict[Any, Dict[int, Optional[SampleScore]]] = defaultdict(dict)
    unindexed: Dict[Any, List[Optional[SampleScore]]] = defaultdict(list)
    for score in scores:
        group_id = score.group_id if score.group_id is not None else score.sample_id
        attempts = grouped[group_id]
        entry = score if metric_name in score.score.value else None
        position = score.generation_index
        if position is None:
            unindexed[group_id].append(entry)
        else:
            attempts[position] = entry

    # Reserve known positions first, then fill unused slots in legacy row order.
    for group_id, entries in unindexed.items():
        attempts = grouped[group_id]
        position = 0
        for entry in entries:
            while position in attempts:
                position += 1
            attempts[position] = entry
            position += 1
    return grouped


@register_aggregation(name='mean')
class Mean(Aggregator):
    name = 'mean'

    def agg_func(self, values: List[float]) -> float:
        return mean(values)

    def __call__(self, scores: List[SampleScore]) -> List[AggScore]:
        """Aggregate scores by computing the mean for each metric.

        Args:
            scores: List of sample scores to aggregate

        Returns:
            List of aggregated scores with mean values
        """
        if not scores:
            return []

        # Group score values by metric name
        metric_values = defaultdict(list)
        metric_sample_ids = defaultdict(list)

        for score in scores:
            for metric_name, value in score.score.value.items():
                metric_values[metric_name].append(value)
                metric_sample_ids[metric_name].append(score.sample_id)

        # Calculate mean for each metric
        aggregated_scores = []
        for metric_name, values in metric_values.items():
            if values:  # Only process non-empty value lists
                aggregated_scores.append(
                    AggScore(
                        score=self.agg_func(values),
                        metric_name=metric_name,
                        aggregation=self.name,
                        num=len(values),
                        num_correct=int(sum(values)) if all(v in (0, 1) for v in values) else None,
                        ids=metric_sample_ids[metric_name],
                    )
                )

        return aggregated_scores


METRIC_WEIGHTS_KEY = 'metric_weights'
"""``Score.metadata`` key holding ``{metric_name: weight}`` for :class:`WeightedMean`.

A weight is the number of underlying units the metric value was already averaged over inside one
sample -- instructions for IFEval-style ``inst_level_*``, for instance. Only metrics that need it
carry one, so a benchmark can mix weighted and unweighted metrics in the same ``Score``.
"""


def collect_metric_weights(score: SampleScore) -> Dict[str, int]:
    """Read valid non-negative unit counts from one sample's metadata."""
    metadata = score.score.metadata or {}
    declared = metadata.get(METRIC_WEIGHTS_KEY) or {}
    if not isinstance(declared, dict):
        return {}

    weights: Dict[str, int] = {}
    for metric_name, weight in declared.items():
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            continue
        numeric_weight = float(weight)
        if not isfinite(numeric_weight) or numeric_weight < 0 or not numeric_weight.is_integer():
            continue
        weights[metric_name] = int(numeric_weight)
    return weights


@register_aggregation(name='weighted_mean')
class WeightedMean(Aggregator):
    """Mean using per-sample unit counts declared in ``Score.metadata``."""

    name = 'weighted_mean'

    def __call__(self, scores: List[SampleScore]) -> List[AggScore]:
        if not scores:
            return []

        metric_values: Dict[str, List[float]] = defaultdict(list)
        metric_weights: Dict[str, List[Optional[int]]] = defaultdict(list)
        metric_sample_ids: Dict[str, List[Any]] = defaultdict(list)

        for score in scores:
            weights = collect_metric_weights(score)
            for metric_name, value in score.score.value.items():
                metric_values[metric_name].append(value)
                metric_weights[metric_name].append(weights.get(metric_name))
                metric_sample_ids[metric_name].append(score.sample_id)

        aggregated_scores = []
        for metric_name, values in metric_values.items():
            weights = metric_weights[metric_name]
            weighted = all(weight is not None for weight in weights) and any(weight is not None for weight in weights)
            if weighted:
                declared_weights = [weight for weight in weights if weight is not None]
                total_weight = sum(declared_weights)
                if total_weight == 0:
                    continue
                aggregated = sum(value * weight for value, weight in zip(values, declared_weights)) / total_weight
                aggregation = self.name
                num = total_weight
            else:
                aggregated = mean(values)
                aggregation = 'mean'
                num = len(values)
                total_weight = float(num)

            aggregated_scores.append(
                AggScore(
                    score=aggregated,
                    metric_name=metric_name,
                    aggregation=aggregation,
                    num=num,
                    ids=metric_sample_ids[metric_name],
                    metadata={'weighted': weighted, 'samples': len(values), 'total_weight': total_weight},
                )
            )

        return aggregated_scores


@register_aggregation(name='clipped_mean')
class ClippedMean(Mean):
    name = 'clipped_mean'

    def __init__(self, clip_min: float = 0.0, clip_max: float = 1.0):
        self.clip_min = clip_min
        self.clip_max = clip_max

    def agg_func(self, values: List[float]) -> float:
        clipped_values = min(max(mean(values), self.clip_min), self.clip_max)
        return clipped_values


@register_aggregation(name='mean_and_pass_at_k')
class MeanPassAtK(Aggregator):
    def __init__(self):
        self.name = 'mean_and_pass_at_k'

    def __call__(self, scores: List[SampleScore]) -> List[AggScore]:
        """Estimate the chance of at least one success among k draws without replacement."""
        if not scores:
            return []

        aggregated_scores = Mean()(scores)
        for metric_name in collect_metric_names(scores):
            if not has_binary_outcomes(scores, metric_name):
                continue
            group_attempts = collect_planned_attempts(scores, metric_name)
            max_k = min((max(attempts, default=-1) + 1 for attempts in group_attempts.values()), default=0)
            estimates_by_k: Dict[int, Dict[Any, float]] = defaultdict(dict)
            for group_id, attempts in group_attempts.items():
                if max_k <= 0 or attempts.get(0) is None:
                    continue
                # All usable trials inform the estimate, even those after a missing generation.
                trials = successes = 0
                for attempt in attempts.values():
                    if attempt is not None:
                        trials += 1
                        successes += int(attempt.score.value[metric_name])
                probability = 0.0
                for k in range(1, max_k + 1):
                    if attempts.get(k - 1) is None:
                        break
                    if k > trials - successes:
                        probability = 1.0
                    else:
                        # After k-1 failures, all successes are among the remaining trials.
                        probability += (1.0 - probability) * successes / (trials - k + 1)
                    estimates_by_k[k][group_id] = probability

            for k, estimates in estimates_by_k.items():
                eligible = len(estimates)
                total = len(group_attempts)
                aggregated_scores.append(
                    AggScore(
                        score=mean(list(estimates.values())),
                        metric_name=metric_name,
                        aggregation='pass_at_k',
                        dimensions={'k': k},
                        num=eligible,
                        ids=list(estimates),
                        metadata={
                            'eligible': eligible,
                            'total': total,
                            'coverage': eligible / total,
                            'excluded': total - eligible,
                        },
                    )
                )

        return aggregated_scores


@register_aggregation(name='mean_and_vote_at_k')
class MeanVoteAtK(Aggregator):
    def __init__(self):
        self.name = 'mean_and_vote_at_k'

    def __call__(self, scores: List[SampleScore]) -> List[AggScore]:
        """Aggregate scores by computing vote@n for all n <= k for each metric using group_id.

        Vote@n selects the most frequent prediction among first n samples, then checks if
        that prediction is correct. Ties are broken by the prediction's first occurrence.

        Note: vote@n computes accuracy per unique problem (one score per group_id), while
        mean_acc averages over all samples (including repeats). Therefore, vote@n can be
        higher or lower than mean_acc depending on sample ordering and repeat distribution.

        For each metric:
        - Group scores by group_id, preserving order
        - For each n from 1 to k, find most frequent prediction among first n samples
        - Check if most frequent prediction was ever marked correct (score=1.0) in those samples
        - Assign 1.0 if correct, 0.0 otherwise

        Args:
            scores: List of sample scores to aggregate

        Returns:
            List of aggregated scores with vote@n values for all n <= k
        """
        if not scores:
            return []

        aggregated_scores = Mean()(scores)
        metrics = collect_metric_names(scores)

        for metric_name in metrics:
            group_attempts = collect_planned_attempts(scores, metric_name)
            max_k = min((max(attempts, default=-1) + 1 for attempts in group_attempts.values()), default=0)
            votes_by_k: Dict[int, Dict[Any, float]] = defaultdict(dict)
            for group_id, attempts in group_attempts.items():
                prediction_counts: Dict[str, int] = defaultdict(int)
                first_seen: Dict[str, int] = {}
                correct_predictions = set()
                winner: Optional[str] = None
                for n in range(1, max_k + 1):
                    attempt = attempts.get(n - 1)
                    # Once a planned attempt is unavailable, no longer prefix is eligible.
                    if attempt is None:
                        break
                    score = attempt.score
                    prediction = score.extracted_prediction
                    if prediction is not None and prediction.strip():
                        prediction_counts[prediction] += 1
                        first_seen.setdefault(prediction, n)
                        if score.value[metric_name] == 1.0:
                            correct_predictions.add(prediction)
                        # An earlier prediction can regain the lead by tying the current winner.
                        if (
                            winner is None
                            or prediction_counts[prediction] > prediction_counts[winner]
                            or (
                                prediction_counts[prediction] == prediction_counts[winner]
                                and first_seen[prediction] < first_seen[winner]
                            )
                        ):
                            winner = prediction
                    votes_by_k[n][group_id] = float(winner in correct_predictions)

            for n, vote_at_n_map in votes_by_k.items():
                values = list(vote_at_n_map.values())
                aggregated_scores.append(
                    AggScore(
                        score=mean(values),
                        metric_name=metric_name,
                        aggregation='vote_at_k',
                        dimensions={'k': n},
                        num=len(values),
                        ids=list(vote_at_n_map),
                        metadata={
                            'eligible': len(values),
                            'total': len(group_attempts),
                            'coverage': len(values) / len(group_attempts),
                            'excluded': len(group_attempts) - len(values),
                        },
                    )
                )

        return aggregated_scores


@register_aggregation(name='mean_and_pass_hat_k')
class MeanPassHatK(Aggregator):
    def __init__(self):
        self.name = 'mean_and_pass_hat_k'

    def __call__(self, scores: List[SampleScore]) -> List[AggScore]:
        """Return the mean plus structured pass^n aggregates for all n <= k.

        For each metric:
        - Group scores by group_id
        - Collect binary correctness values
        - Limit k to the number of attempts available in every group
        - Compute per-group pass^n for all n from 1 to k using successive binomial coefficients
        - Emit ``aggregation=pass_hat_k`` and ``dimensions.k=n`` directly
        """
        if not scores:
            return []

        aggregated_scores = Mean()(scores)
        metrics = collect_metric_names(scores)

        for metric_name in metrics:
            if not has_binary_outcomes(scores, metric_name):
                continue
            group_attempts = collect_planned_attempts(scores, metric_name)
            max_k = min((max(attempts, default=-1) + 1 for attempts in group_attempts.values()), default=0)
            estimates_by_k: Dict[int, Dict[Any, float]] = defaultdict(dict)
            for group_id, attempts in group_attempts.items():
                if max_k <= 0 or attempts.get(0) is None:
                    continue
                # The estimator uses all available trials, including those after a gap.
                # Only eligibility depends on the contiguous prefix.
                attempt_values = [
                    float(attempt.score.value[metric_name]) for attempt in attempts.values() if attempt is not None
                ]
                num_trials, success_count = len(attempt_values), int(sum(attempt_values))
                numerator = denominator = 1
                for n in range(1, max_k + 1):
                    if attempts.get(n - 1) is None:
                        break
                    # C(m, n) = C(m, n-1) * (m-n+1) / n. Keep both counts exact until
                    # the final division so even long prefixes match the scalar estimator.
                    if n > success_count:
                        probability = 0.0
                    elif success_count == num_trials:
                        probability = 1.0
                    else:
                        numerator = numerator * (success_count - n + 1) // n
                        denominator = denominator * (num_trials - n + 1) // n
                        probability = numerator / denominator
                    estimates_by_k[n][group_id] = probability

            for n, estimates in estimates_by_k.items():
                values = list(estimates.values())
                aggregated_scores.append(
                    AggScore(
                        score=mean(values),
                        metric_name=metric_name,
                        aggregation='pass_hat_k',
                        dimensions={'k': n},
                        num=len(values),
                        ids=list(estimates),
                        metadata={
                            'eligible': len(values),
                            'total': len(group_attempts),
                            'coverage': len(values) / len(group_attempts),
                            'excluded': len(group_attempts) - len(values),
                        },
                    )
                )

        return aggregated_scores

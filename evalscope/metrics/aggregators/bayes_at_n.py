"""Binary Bayes@N posterior moments (https://arxiv.org/abs/2510.04265)."""

from math import fsum, isfinite, sqrt
from typing import Any, Dict, List, Tuple, Union

from evalscope.api.metric import Aggregator, AggScore, SampleScore
from evalscope.api.registry import register_aggregation
from evalscope.metrics.semantics.naming import canonicalize_producer_identity

_SUPPORTED_METRICS = frozenset(('accuracy', 'exact_match'))
_BITMASK_REPEATS_LIMIT = 1024


@register_aggregation(name='bayes_at_n')
class BayesAtN(Aggregator):
    """Estimate mean correctness and posterior SD from complete, fixed-N question groups.

    Each question has an independent Beta(1, 1) prior. Only binary accuracy and exact-match
    outcomes are supported. ``repeats`` is the planned generation count, including unavailable
    attempts; an incomplete or unusable group raises ``ValueError``.
    """

    name = 'bayes_at_n'

    def __init__(self, repeats: int = 1) -> None:
        if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
            raise ValueError('Bayes@N requires a positive integer repeats count.')
        self.repeats = repeats

    def __call__(self, scores: List[SampleScore]) -> List[AggScore]:
        """Return posterior mean and posterior SD for each supported correctness metric."""
        if not scores:
            raise ValueError('Bayes@N requires at least one complete question group.')

        repeats = self.repeats
        use_mask = repeats <= _BITMASK_REPEATS_LIMIT
        full_mask = (1 << repeats) - 1 if use_mask else 0

        seen_ids = set()
        seen_ids_add = seen_ids.add
        groups: Dict[Union[str, int], List[Any]] = {}
        groups_get = groups.get
        metric_keys: Tuple[str, ...] = ()
        validated_keys = None
        single_metric = None

        for sample in scores:
            sid = sample.sample_id
            if sid is None:
                raise ValueError('Bayes@N requires distinct, non-missing sample IDs.')
            prev_len = len(seen_ids)
            seen_ids_add(sid)
            if len(seen_ids) == prev_len:
                raise ValueError('Bayes@N requires distinct, non-missing sample IDs.')

            group_id = sample.group_id
            position = sample.generation_index
            if group_id is None or position is None:
                raise ValueError('Bayes@N requires group_id and generation_index; rerun legacy reviews.')
            if not 0 <= position < repeats:
                raise ValueError('Bayes@N generation_index is outside the planned repeats count.')

            state = groups_get(group_id)
            if state is not None:
                if use_mask:
                    bit = 1 << position
                    if state[0] & bit:
                        raise ValueError('Bayes@N received a duplicate generation position in a question group.')
                    state[0] |= bit
                else:
                    seen_positions = state[0]
                    if position in seen_positions:
                        raise ValueError('Bayes@N received a duplicate generation position in a question group.')
                    seen_positions.add(position)

            score = sample.score
            values = score.value
            if not score.status.is_usable or not values:
                raise ValueError('Bayes@N requires a usable correctness score for every planned generation.')

            if validated_keys is None:
                canonical_names = [canonicalize_producer_identity(name, self.name).name for name in values]
                if any(name not in _SUPPORTED_METRICS for name in canonical_names):
                    raise ValueError('Bayes@N supports only binary accuracy and exact_match metrics.')
                if len(set(canonical_names)) != len(canonical_names):
                    raise ValueError('Bayes@N received aliases for the same correctness metric.')
                validated_keys = set(values)
                metric_keys = tuple(values)
                single_metric = metric_keys[0] if len(metric_keys) == 1 else None
            elif values.keys() != validated_keys:
                raise ValueError('Bayes@N requires the same correctness metrics on every planned generation.')

            if state is None:
                n_metrics = len(metric_keys)
                if use_mask:
                    if n_metrics == 1:
                        state = [1 << position, 0]
                    else:
                        state = [1 << position] + [0] * n_metrics
                else:
                    state = [{position}] + [0] * n_metrics
                groups[group_id] = state

            if single_metric is not None:
                val = values[single_metric]
                if type(val) is int:
                    if val != 0 and val != 1:
                        raise ValueError('Bayes@N requires binary correctness values of 0 or 1.')
                    state[1] += val
                elif not isfinite(val) or (val != 0 and val != 1):
                    raise ValueError('Bayes@N requires binary correctness values of 0 or 1.')
                elif val:
                    state[1] += 1
            else:
                for idx, key in enumerate(metric_keys):
                    val = values[key]
                    if type(val) is int:
                        if val != 0 and val != 1:
                            raise ValueError('Bayes@N requires binary correctness values of 0 or 1.')
                        state[1 + idx] += val
                    elif not isfinite(val) or (val != 0 and val != 1):
                        raise ValueError('Bayes@N requires binary correctness values of 0 or 1.')
                    elif val:
                        state[1 + idx] += 1

        for state in groups.values():
            seen = state[0]
            if (seen != full_mask) if use_mask else (len(seen) != repeats):
                raise ValueError('Bayes@N requires every question to have exactly repeats planned generations.')

        question_count = len(groups)
        total = repeats + 2
        total_sq_tp1 = total * total * (total + 1)
        mean_terms = [(k + 1) / total for k in range(repeats + 1)]
        var_terms = [(k + 1) * (repeats - k + 1) / total_sq_tp1 for k in range(repeats + 1)]
        ids = list(groups)
        n_scores = len(scores)
        result = []

        if single_metric is not None:
            hist = [0] * (repeats + 1)
            for state in groups.values():
                hist[state[1]] += 1
            posterior_mean = fsum(hist[k] * mean_terms[k] for k in range(repeats + 1) if hist[k]) / question_count
            variance_sum = fsum(hist[k] * var_terms[k] for k in range(repeats + 1) if hist[k])
            posterior_sd = sqrt(variance_sum) / question_count
            metrics_moments = ((single_metric, posterior_mean, posterior_sd),)
        else:
            hists = [[0] * (repeats + 1) for _ in metric_keys]
            for state in groups.values():
                for idx, count in enumerate(state[1:]):
                    hists[idx][count] += 1
            metrics_moments = []
            for idx, metric_name in enumerate(metric_keys):
                hist = hists[idx]
                posterior_mean = fsum(hist[k] * mean_terms[k] for k in range(repeats + 1) if hist[k]) / question_count
                variance_sum = fsum(hist[k] * var_terms[k] for k in range(repeats + 1) if hist[k])
                metrics_moments.append((metric_name, posterior_mean, sqrt(variance_sum) / question_count))

        for metric_name, posterior_mean, posterior_sd in metrics_moments:
            metadata = {
                'questions': question_count,
                'generations': n_scores,
                'repeats': repeats,
                'prior': 'beta(1,1)',
                'posterior_mean': posterior_mean,
                'posterior_sd': posterior_sd,
            }
            for aggregation, value in ((self.name, posterior_mean), ('bayes_at_n_sd', posterior_sd)):
                result.append(
                    AggScore(
                        metric_name=metric_name,
                        aggregation=aggregation,
                        dimensions={'n': repeats},
                        score=value,
                        num=question_count,
                        ids=ids,
                        metadata=metadata,
                    )
                )
        return result

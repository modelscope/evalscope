import copy
import json
import math
import os
import time
from statistics import fmean
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Union

from tabulate import tabulate

from evalscope.metrics.semantics import format_perf_value
from evalscope.perf.arguments import Arguments
from evalscope.perf.utils.db_util import average_results
from evalscope.perf.utils.perf_constants import Metrics, PercentileMetrics
from evalscope.perf.utils.perf_models import BenchmarkSummary, PercentileResult
from evalscope.perf.utils.rich_display import print_summary
from evalscope.perf.utils.statistics import summarize_runs
from evalscope.utils.logger import get_logger

from .sla_criterion import SLACriterionBase, SLAMax, SLAMin, create_criterion, format_sla_operand
from .sla_models import SLAProbe, SLASelection

logger = get_logger()

#: SLA metric name -> perf contract field key, which is the authority for that metric's unit.
SLA_METRIC_FIELDS: Dict[str, str] = {
    'avg_latency': Metrics.AVERAGE_LATENCY,
    'avg_ttft': Metrics.AVERAGE_TIME_TO_FIRST_TOKEN,
    'avg_tpot': Metrics.AVERAGE_TIME_PER_OUTPUT_TOKEN,
    'rps': Metrics.REQUEST_THROUGHPUT,
    'tps': Metrics.OUTPUT_TOKEN_THROUGHPUT,
    'p99_latency': PercentileMetrics.LATENCY,
    'p95_latency': PercentileMetrics.LATENCY,
    'p99_ttft': PercentileMetrics.TTFT,
    'p95_ttft': PercentileMetrics.TTFT,
    'p90_ttft': PercentileMetrics.TTFT,
    'p50_ttft': PercentileMetrics.TTFT,
    'p99_tpot': PercentileMetrics.TPOT,
    'p95_tpot': PercentileMetrics.TPOT,
    'p90_tpot': PercentileMetrics.TPOT,
    'p50_tpot': PercentileMetrics.TPOT,
    'success_rate': 'success_rate',
}

_PERCENTILE_METRICS = {
    'p99_latency': ('99%', PercentileMetrics.LATENCY, 'latency'),
    'p95_latency': ('95%', PercentileMetrics.LATENCY, 'latency'),
    'p99_ttft': ('99%', PercentileMetrics.TTFT, 'ttft'),
    'p95_ttft': ('95%', PercentileMetrics.TTFT, 'ttft'),
    'p90_ttft': ('90%', PercentileMetrics.TTFT, 'ttft'),
    'p50_ttft': ('50%', PercentileMetrics.TTFT, 'ttft'),
    'p99_tpot': ('99%', PercentileMetrics.TPOT, 'tpot'),
    'p95_tpot': ('95%', PercentileMetrics.TPOT, 'tpot'),
    'p90_tpot': ('90%', PercentileMetrics.TPOT, 'tpot'),
    'p50_tpot': ('50%', PercentileMetrics.TPOT, 'tpot'),
}
_EMBEDDING_RERANK_METRICS = {'avg_latency', 'p99_latency', 'p95_latency', 'rps', 'success_rate'}
_MEAN_RESPONSE_TIMES = {'avg_latency', 'avg_ttft', 'avg_tpot'}
_MEAN_METRICS = _MEAN_RESPONSE_TIMES | {'rps', 'tps'}
_RESPONSE_TIMES = _MEAN_RESPONSE_TIMES | _PERCENTILE_METRICS.keys()
_RECOMMENDED_MIN_RUNS = 5
_COUNT_FIELDS = (
    Metrics.TOTAL_REQUESTS,
    Metrics.SUCCEED_REQUESTS,
    Metrics.FAILED_REQUESTS,
    Metrics.STREAM_REQUESTS,
    Metrics.NON_STREAM_REQUESTS,
)


class SLAResult(dict):
    """Legacy pressure-keyed results with Python-only tuning details."""

    def __init__(self, results: Dict[str, Any], probes: List[SLAProbe], selections: List[SLASelection]) -> None:
        super().__init__(results)
        self.probes = probes
        self.selections = selections


def _format_sla_value(metric: str, value: float) -> str:
    """Render an SLA metric value in the unit its perf contract declares."""
    field_key = SLA_METRIC_FIELDS.get(metric)
    return format_perf_value(value, field_key) if field_key else f'{value:.4f}'


def parse_sla_params(
    sla_params_str: Optional[Union[str, Dict[str, Any], List[Any]]],
) -> List[Dict[str, SLACriterionBase]]:
    if sla_params_str is None:
        return []

    records = []
    if isinstance(sla_params_str, (dict, list)):
        records = sla_params_str if isinstance(sla_params_str, list) else [sla_params_str]
    else:
        try:
            parsed = json.loads(sla_params_str)
            records = parsed if isinstance(parsed, list) else [parsed]
        except (json.JSONDecodeError, TypeError):
            raise ValueError(f'Invalid JSON for --sla-params: {sla_params_str}')

    if not records:
        raise ValueError('--sla-params must contain at least one non-empty criterion group')

    parsed_sla = []
    for record in records:
        if not isinstance(record, dict) or not record:
            raise ValueError('--sla-params must contain only non-empty criterion groups')
        criteria = {}
        for name, value in record.items():
            field_key = SLA_METRIC_FIELDS.get(name)
            if field_key is None:
                raise ValueError(f"Unknown SLA metric '{name}'; supported: {', '.join(sorted(SLA_METRIC_FIELDS))}")
            criteria[name] = create_criterion(value, field_key)
        parsed_sla.append(criteria)
    extrema = [
        criterion for group in parsed_sla for criterion in group.values() if isinstance(criterion, (SLAMax, SLAMin))
    ]
    if extrema and (len(parsed_sla) != 1 or len(parsed_sla[0]) != 1):
        raise ValueError('max/min requires exactly one SLA group containing one metric')
    return parsed_sla


def get_metric_values(results: Dict[str, Any]) -> Dict[str, float]:
    """Return only metrics actually present with finite numeric values."""
    raw_metrics = results.get('metrics', {})
    raw_perc = results.get('percentiles', {})
    if isinstance(raw_metrics, BenchmarkSummary):
        raw_metrics = raw_metrics.model_dump(by_alias=True, exclude_unset=True)
    values = {}
    for name, field in SLA_METRIC_FIELDS.items():
        if name in _PERCENTILE_METRICS or name == 'success_rate':
            continue
        value = raw_metrics.get(field) if isinstance(raw_metrics, dict) else None
        if not _is_finite_number(value):
            continue
        if raw_metrics.get(Metrics.SUCCEED_REQUESTS) == 0:
            # No successful requests means zero throughput and no response timings.
            if name in ('rps', 'tps'):
                values[name] = 0.0
            continue
        if value < 0:
            continue
        values[name] = float(value)

    for name, (percentile, field, attribute) in _PERCENTILE_METRICS.items():
        value = None
        if isinstance(raw_perc, PercentileResult):
            row = next((row for row in raw_perc.rows if row.percentile == percentile), None)
            value = getattr(row, attribute, None) if row is not None else None
        elif isinstance(raw_perc, dict):
            labels = raw_perc.get(PercentileMetrics.PERCENTILES, [])
            column = raw_perc.get(field, [])
            if percentile in labels and isinstance(column, list):
                index = labels.index(percentile)
                value = column[index] if index < len(column) else None
        if _is_finite_number(value):
            values[name] = float(value)

    if isinstance(raw_metrics, dict):
        total = raw_metrics.get(Metrics.TOTAL_REQUESTS)
        succeeded = raw_metrics.get(Metrics.SUCCEED_REQUESTS)
        if _valid_request_counts(total, succeeded):
            values['success_rate'] = succeeded / total * 100

    return values


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _valid_request_counts(total: Any, succeeded: Any) -> bool:
    # Averaged results may contain fractional counts.
    return _is_finite_number(total) and _is_finite_number(succeeded) and total > 0 and 0 <= succeeded <= total


def _request_counts(results: Dict[str, Any]) -> Tuple[int, int]:
    raw_metrics = results.get('metrics', {})
    if isinstance(raw_metrics, BenchmarkSummary):
        raw_metrics = raw_metrics.model_dump(by_alias=True, exclude_unset=True)
    if not isinstance(raw_metrics, dict):
        return 0, 0
    total = raw_metrics.get(Metrics.TOTAL_REQUESTS)
    succeeded = raw_metrics.get(Metrics.SUCCEED_REQUESTS)
    if not all(isinstance(value, int) and not isinstance(value, bool) for value in (total, succeeded)):
        return 0, 0
    if not _valid_request_counts(total, succeeded):
        return 0, 0
    return total, succeeded


def check_sla(
    results: Dict[str, Any], sla_criteria: List[Dict[str, SLACriterionBase]], selector: Optional[str] = None
) -> bool:
    prefix = f'[{selector}] ' if selector else ''
    raw_metrics = results.get('metrics', {})
    if isinstance(raw_metrics, BenchmarkSummary):
        raw_metrics = raw_metrics.model_dump(by_alias=True, exclude_unset=True)
    succeed = raw_metrics.get(Metrics.SUCCEED_REQUESTS) if isinstance(raw_metrics, dict) else None
    total = raw_metrics.get(Metrics.TOTAL_REQUESTS) if isinstance(raw_metrics, dict) else None

    if not _valid_request_counts(total, succeed):
        logger.warning(f'{prefix}SLA Check: invalid request counts (total={total}, succeed={succeed}) | FAILED')
        return False

    if not sla_criteria:
        # No criteria: enforce the default 100% gate.
        if succeed != total:
            success_rate = succeed / total * 100
            logger.warning(f'{prefix}SLA Check: Success Rate = {success_rate:.2f}% | Expect 100% | FAILED')
            return False
        return True

    values = get_metric_values(results)
    passes = [
        _check_group(values, criteria, succeed == total, f'{prefix}SLA Rule {index} Check:')
        for index, criteria in enumerate(sla_criteria, start=1)
    ]
    return any(passes)


def _check_group(
    values: Dict[str, float],
    criteria: Dict[str, SLACriterionBase],
    request_gate_passed: bool,
    prefix: Optional[str] = None,
) -> bool:
    """Use the default success gate unless this group sets its own success-rate criterion."""
    if 'success_rate' not in criteria and not request_gate_passed:
        if prefix is not None:
            logger.warning(f'{prefix} Expected 100% request success in every run | FAILED')
        return False

    group_passed = True
    for metric, criterion in criteria.items():
        actual = values.get(metric)
        if actual is None:
            group_passed = False
            if prefix is not None:
                logger.warning(f'{prefix} Metric {metric} not found in results.')
            continue

        passed = criterion.validate(actual)
        group_passed = group_passed and passed
        if prefix is not None:
            status = 'PASSED' if passed else 'FAILED'
            display = format_sla_operand(actual, SLA_METRIC_FIELDS[metric])
            logger.info(f'{prefix} {metric} = {display} | Expect {criterion.format_cond("")} | {status}')

    return group_passed


class SLAAutoTuner:
    def __init__(self, args: Arguments, runner: Callable[[Arguments, Optional[str]], Dict[str, Any]]) -> None:
        self.args = args
        self.runner = runner
        self.sla_variable = args.sla_variable
        self.results_cache: Dict[int, SLAProbe] = {}
        self.selections: List[SLASelection] = []
        self.metric_names: set[str] = set()
        self.criteria_groups: List[Dict[str, SLACriterionBase]] = []
        self.upper_bound = args.sla_upper_bound
        self.lower_bound = args.sla_lower_bound
        self.fixed_parallel = args.sla_fixed_parallel if args.sla_fixed_parallel is not None else args.sla_upper_bound

    def tune(self) -> SLAResult:
        sla_params = parse_sla_params(self.args.sla_params)
        if not sla_params:
            raise ValueError('--sla-params is required for SLA auto-tuning')
        self.criteria_groups = sla_params
        self.metric_names = {name for group in sla_params for name in group}
        if Metrics.is_input_only(self.args.api):
            unsupported = self.metric_names - _EMBEDDING_RERANK_METRICS
            if unsupported:
                raise ValueError(f'Metrics unavailable for {self.args.api}: {", ".join(sorted(unsupported))}')
        logger.info(f'Starting SLA Auto-tune for {self.sla_variable}')
        logger.info(f'SLA Range: [{self.lower_bound}, {self.upper_bound}]')
        logger.info(f'SLA Params: {self.args.sla_params}')
        if self.args.sla_num_runs < _RECOMMENDED_MIN_RUNS:
            logger.warning(
                f'--sla-num-runs={self.args.sla_num_runs} gives limited information about run-to-run variability. '
                f'For a more informative summary, use at least {_RECOMMENDED_MIN_RUNS} runs per pressure point.'
            )

        # sla_params is a list of criterion groups. Each group is evaluated independently:
        # - Within one group (dict): ALL metrics must pass → AND logic.
        # - Each group in the list runs its own binary search and produces its own result row.
        #
        # Examples:
        #   AND: [{"avg_ttft": "<=2s", "avg_tpot": "<=50ms"}]         → single group, both required
        #   OR:  [{"avg_ttft": "<=2s"}, {"avg_tpot": "<=50ms"}]       → two independent searches
        #
        # Special case: a single-group single-metric max/min triggers optimization mode.
        current_val = self.args.parallel if self.sla_variable == 'parallel' else self.args.rate
        if isinstance(current_val, list):
            current_val = current_val[0]

        # Ensure current_val is an int within bounds so binary search and cache keys are consistent
        current_val = int(max(self.lower_bound, min(current_val, self.upper_bound)))

        # Check if this is a single-group single-metric optimization (max/min)
        if len(sla_params) == 1 and len(sla_params[0]) == 1:
            opt_metric, opt_mode = self._get_optimization_mode(sla_params[0])
            if opt_mode:
                self._tune_optimization(current_val, opt_metric, opt_mode)
                return self._finalize_results()

        # General case: each group runs an independent binary search and produces its own result
        for group in sla_params:
            criteria_desc = ' AND '.join(f'{k} {v}' for k, v in group.items())
            logger.info(f'Auto-tuning for criteria group: {criteria_desc}')
            self._tune_constraint(current_val, group)

        return self._finalize_results()

    def _finalize_results(self) -> SLAResult:
        for probe in self.results_cache.values():
            probe.group_passes = {
                str(index): self._group_passes(probe, group)
                for index, group in enumerate(self.criteria_groups, start=1)
            }
        results = SLAResult(
            {f'{self.sla_variable}_{value}': probe.averaged_result for value, probe in self.results_cache.items()},
            probes=list(self.results_cache.values()),
            selections=self.selections,
        )
        self._save_summary(results)
        print_summary(results, self.args, averaged_percentiles=self.args.sla_num_runs > 1)
        logger.info('SLA Auto-tune Summary:\n' + format_sla_tables(results, tablefmt='simple_grid'))
        return results

    def _get_optimization_mode(self, criteria: Dict[str, SLACriterionBase]) -> Tuple[Optional[str], Optional[str]]:
        for m, c in criteria.items():
            if isinstance(c, SLAMax):
                return m, 'max'
            if isinstance(c, SLAMin):
                return m, 'min'
        return None, None

    def _compute_number(self, val: int) -> int:
        """Compute the number of requests based on val and sla_number_multiplier.

        If sla_number_multiplier is set, number = round(val * sla_number_multiplier).
        Defaults to val * 2 if not set.
        """
        multiplier = self.args.sla_number_multiplier
        if multiplier is None:
            return max(1, round(val * 2))
        return max(1, round(val * multiplier))

    def _get_probe(self, val: int) -> SLAProbe:
        if val in self.results_cache:
            return self.results_cache[val]

        run_results = []
        responding_metrics = []
        total_requests = 0
        succeeded_requests = 0
        request_counts_available = True
        request_gate_passed = True
        count_sums = {field: 0 for field in _COUNT_FIELDS}
        reasons = []
        run_values = []
        for i in range(self.args.sla_num_runs):
            logger.info(f'Running {self.sla_variable}={val}, iteration {i + 1}/{self.args.sla_num_runs}...')
            run_args = copy.deepcopy(self.args)

            if self.sla_variable == 'parallel':
                run_args.parallel = val
                run_args.number = self._compute_number(val)
                run_args.rate = -1
            elif self.sla_variable == 'rate':
                run_args.rate = val
                run_args.number = self._compute_number(val)
                run_args.parallel = self.fixed_parallel
            else:
                raise ValueError(f'Unsupported SLA variable: {self.sla_variable}')

            subdir = f'sla_{self.sla_variable}_{val}_run_{i}'
            output_path = os.path.join(self.args.outputs_dir, 'sla_tuning', subdir)
            os.makedirs(output_path, exist_ok=True)

            res = self.runner(run_args, output_path)
            if len(res) != 1:
                raise ValueError(f'SLA runner must return exactly one result at {self.sla_variable}={val}')
            run_result = next(iter(res.values()))
            run_results.append(run_result)
            run_metrics = run_result.get('metrics', {})
            if isinstance(run_metrics, BenchmarkSummary):
                run_metrics = run_metrics.model_dump(by_alias=True, exclude_unset=True)
            if isinstance(run_metrics, dict):
                for field in _COUNT_FIELDS:
                    value = run_metrics.get(field)
                    if isinstance(value, int) and not isinstance(value, bool):
                        count_sums[field] += value
            total, succeeded = _request_counts(run_result)
            if succeeded:
                responding_metrics.append(run_metrics)
            total_requests += total
            succeeded_requests += succeeded
            if not total:
                request_counts_available = False
                request_gate_passed = False
                reasons.append(f'run {i + 1}: missing, invalid, or zero request counts')
            elif succeeded != total:
                request_gate_passed = False
                reasons.append(f'run {i + 1}: {succeeded}/{total} requests succeeded')
            values = get_metric_values(run_result)
            run_values.append(values)
            for metric in sorted(self.metric_names - values.keys()):
                reasons.append(f'run {i + 1}: missing or non-finite {metric}')

            # Advance dataset_offset on the source args so the next deepcopy
            # picks up the new offset, preventing KV-cache hits across runs.
            self.args.dataset_offset += run_args.number

            if i < self.args.sla_num_runs - 1:
                logger.info(f'Sleeping {self.args.sleep_interval} seconds before next run...')
                time.sleep(self.args.sleep_interval)

        avg_result = average_results(run_results)
        averaged_metrics = avg_result.get('metrics', {})
        # Only runs with a successful response can measure latency, TTFT or TPOT.
        response_runs = [values for values in run_values if values.get('success_rate') != 0]
        summaries = {}
        for metric in self.metric_names | _MEAN_METRICS:
            runs = response_runs if metric in _RESPONSE_TIMES else run_values
            if all(metric in values for values in runs):
                summary = summarize_runs([values[metric] for values in runs])
                if summary is not None:
                    summaries[metric] = summary
        # Persist exactly the means used for selection, including missing measurements.
        for metric in _MEAN_METRICS:
            field = SLA_METRIC_FIELDS[metric]
            if metric in summaries:
                averaged_metrics[field] = summaries[metric].mean
            else:
                averaged_metrics.pop(field, None)
        averaged_metrics.update(count_sums)
        averaged_metrics[Metrics.TOTAL_REQUESTS] = total_requests
        averaged_metrics[Metrics.SUCCEED_REQUESTS] = succeeded_requests
        averaged_metrics[Metrics.FAILED_REQUESTS] = total_requests - succeeded_requests
        # Token means describe the pooled successful requests, unlike the per-run SLA metrics.
        if len(run_results) > 1:
            weights = [m[Metrics.SUCCEED_REQUESTS] for m in responding_metrics]
            for field in (Metrics.AVERAGE_INPUT_TOKENS_PER_REQUEST, Metrics.AVERAGE_OUTPUT_TOKENS_PER_REQUEST):
                values = [m.get(field) for m in responding_metrics]
                if values and all(_is_finite_number(value) and value >= 0 for value in values):
                    averaged_metrics[field] = fmean(values, weights=weights)
                else:
                    averaged_metrics.pop(field, None)
        success_rate = succeeded_requests / total_requests * 100 if total_requests else 0.0
        metric_values = {
            metric: summaries[metric].mean for metric in self.metric_names - {'success_rate'} if metric in summaries
        }
        if request_counts_available and 'success_rate' in self.metric_names:
            metric_values['success_rate'] = success_rate
        success_rate_accepted = any(
            'success_rate' in group and _check_group(metric_values, group, request_gate_passed)
            for group in self.criteria_groups
        )

        statistics = {}
        if request_gate_passed or success_rate_accepted:
            statistics = {metric: summaries[metric] for metric in metric_values}
        probe = SLAProbe(
            value=val,
            averaged_result=avg_result,
            total_requests=total_requests,
            succeeded_requests=succeeded_requests,
            success_rate=success_rate,
            request_gate_passed=request_gate_passed,
            valid=not reasons or success_rate_accepted,
            reasons=reasons,
            metric_values=metric_values,
            statistics=statistics,
        )
        self.results_cache[val] = probe
        return probe

    def _optimization_value(self, val: int, opt_metric: str) -> Optional[float]:
        """Exclude failed runs and missing metrics from the optimization objective."""
        probe = self._get_probe(val)
        if not self._group_passes(probe, self.criteria_groups[0]):
            return None
        return probe.metric_values.get(opt_metric)

    @staticmethod
    def _group_passes(probe: SLAProbe, criteria: Dict[str, SLACriterionBase], prefix: Optional[str] = None) -> bool:
        return _check_group(probe.metric_values, criteria, probe.request_gate_passed, prefix)

    def _check_probe(self, val: int, criteria: Dict[str, SLACriterionBase]) -> bool:
        probe = self._get_probe(val)
        return self._group_passes(probe, criteria, f'[{self.sla_variable}={val}] SLA Check:')

    @staticmethod
    def _improves(val: Optional[float], best: Optional[float], opt_mode: str) -> bool:
        if val is None:
            return False
        if best is None:
            return True
        return val > best if opt_mode == 'max' else val < best

    def _tune_optimization(self, start_val: int, opt_metric: str, opt_mode: str) -> None:
        logger.info(f'Optimization mode: {opt_mode} for {opt_metric}')

        def score(value: int) -> Optional[float]:
            return self._optimization_value(value, opt_metric)

        def not_worse(candidate: Optional[float], baseline: Optional[float]) -> bool:
            if candidate is None:
                return False
            if baseline is None:
                return True
            return candidate >= baseline if opt_mode == 'max' else candidate <= baseline

        start_score = score(start_val)
        if start_score is None:
            # Under the documented valid-prefix assumption, a failed start can
            # still have a useful lower-pressure interval.
            if score(self.lower_bound) is not None:
                left, right = self.lower_bound, start_val - 1
                while left < right:
                    mid = (left + right + 1) // 2
                    if score(mid) is not None:
                        left = mid
                    else:
                        right = mid - 1
                bracket = (self.lower_bound, left)
            else:
                bracket = None
        else:
            left_score = score(start_val - 1) if start_val > self.lower_bound else None
            right_score = score(start_val + 1) if start_val < self.upper_bound else None
            if self._improves(left_score, start_score, opt_mode):
                direction = -1
            elif self._improves(right_score, start_score, opt_mode):
                direction = 1
            else:
                direction = 0
                # Equal adjacent values reveal no slope. Walk both sides of
                # the plateau before choosing a search direction.
                plateau_left, plateau_right = start_val, start_val
                while plateau_left > self.lower_bound and score(plateau_left - 1) == start_score:
                    plateau_left -= 1
                while plateau_right < self.upper_bound and score(plateau_right + 1) == start_score:
                    plateau_right += 1
                if plateau_left > self.lower_bound and self._improves(score(plateau_left - 1), start_score, opt_mode):
                    direction = -1
                elif plateau_right < self.upper_bound and self._improves(
                    score(plateau_right + 1), start_score, opt_mode
                ):
                    direction = 1

            if direction:
                previous = start_val
                current = start_val + direction
                step = 1
                bracket = tuple(sorted((previous, current)))
                while self.lower_bound <= current + direction * step <= self.upper_bound:
                    candidate = current + direction * step
                    candidate_score = score(candidate)
                    current_score = score(current)
                    if candidate_score == current_score and candidate_score is not None:
                        # A skipped interval may contain a narrow peak even if
                        # its endpoints have the same rounded score.
                        start, end = sorted((previous, candidate))
                        if any(
                            self._improves(score(value), candidate_score, opt_mode) for value in range(start + 1, end)
                        ):
                            bracket = (start, end)
                            break
                    if not_worse(candidate_score, current_score):
                        previous = current
                        current = candidate
                        bracket = tuple(sorted((previous, current)))
                        step *= 2
                    else:
                        bracket = tuple(sorted((previous, candidate)))
                        break
                else:
                    edge = self.upper_bound if direction > 0 else self.lower_bound
                    if current != edge:
                        score(edge)
                        bracket = tuple(sorted((previous, edge)))
            else:
                bracket = (start_val, start_val)

        # Adjacent values reveal the local slope; comparison with the historical
        # best cannot safely discard half of a single-peaked interval.
        if bracket is not None:
            left, right = bracket
            while left < right:
                mid = (left + right) // 2
                current_score, next_score = score(mid), score(mid + 1)
                if current_score is None:
                    if next_score is None:
                        right = mid
                    else:
                        left = mid + 1
                elif next_score is None or not_worse(current_score, next_score):
                    if next_score == current_score:
                        plateau_left, plateau_right = mid, mid + 1
                        while plateau_left > left and score(plateau_left - 1) == current_score:
                            plateau_left -= 1
                        while plateau_right < right and score(plateau_right + 1) == current_score:
                            plateau_right += 1
                        if plateau_left > left and self._improves(score(plateau_left - 1), current_score, opt_mode):
                            right = plateau_left - 1
                        elif plateau_right < right and self._improves(
                            score(plateau_right + 1), current_score, opt_mode
                        ):
                            left = plateau_right + 1
                        else:
                            left = right = plateau_left
                    else:
                        right = mid
                else:
                    left = mid + 1

        candidates = [
            (value, probe.metric_values[opt_metric])
            for value, probe in self.results_cache.items()
            if self._group_passes(probe, self.criteria_groups[0])
        ]
        if candidates:
            best_sla_val, best_metric_val = min(
                candidates,
                key=lambda item: (-item[1], item[0]) if opt_mode == 'max' else (item[1], item[0]),
            )
            note = f'Best observed {opt_metric}: {_format_sla_value(opt_metric, best_metric_val)}'
        else:
            best_sla_val, best_metric_val = None, None
            note = 'No pressure had usable results for the objective'
        self._record_selection(
            criteria={opt_metric: opt_mode},
            mode=opt_mode,
            selected_value=best_sla_val,
            observed_metric=best_metric_val,
            note=note,
            assumption='single-peaked objective within a valid low-pressure prefix',
        )

    def _record_selection(
        self,
        criteria: Dict[str, str],
        mode: Literal['constraint', 'max', 'min'],
        selected_value: Optional[int],
        observed_metric: Optional[float],
        note: str,
        assumption: str,
    ) -> None:
        self.selections.append(
            SLASelection(
                criteria=criteria,
                mode=mode,
                selected_value=selected_value,
                observed_metric=observed_metric,
                status='best_observed' if selected_value is not None else 'none',
                reason=note,
                assumption=assumption,
            )
        )

    def _tune_constraint(
        self,
        start_val: int,
        criteria: Dict[str, SLACriterionBase],
    ) -> None:
        """Tune one criterion group under the monotonic-satisfaction assumption."""
        criteria_desc = ', '.join(f'{key} {value}' for key, value in criteria.items())

        best_observed: Optional[int] = None

        def check(val: int) -> bool:
            nonlocal best_observed
            passed = self._check_probe(val, criteria)
            if passed:
                best_observed = val if best_observed is None else max(best_observed, val)
            return passed

        passed = check(start_val)
        lower, upper = start_val, start_val

        if passed:
            logger.info('Initial run passed. Finding upper bound...')
            upper = min(start_val * 2, self.upper_bound)
            while upper <= self.upper_bound:
                logger.info(f'Testing upper bound: {upper}')
                if not check(upper):
                    logger.info(f'Found upper bound violation at {upper}')
                    break
                lower = upper
                if upper == self.upper_bound:
                    logger.info(f'Reached upper bound limit: {self.upper_bound}')
                    break
                upper = min(upper * 2, self.upper_bound)
        else:
            logger.info('Initial run failed. Finding lower bound...')
            upper = start_val
            lower = max(start_val // 2, self.lower_bound)
            found_valid = False
            while lower >= self.lower_bound:
                logger.info(f'Testing lower bound: {lower}')
                if check(lower):
                    logger.info(f'Found valid lower bound at {lower}')
                    found_valid = True
                    break
                upper = lower
                if lower == self.lower_bound:
                    break
                lower = max(lower // 2, self.lower_bound)

            if not found_valid:
                logger.warning(f'Even {self.sla_variable}={self.lower_bound} failed SLA for {criteria_desc}.')
                self._record_selection(
                    criteria={key: str(value) for key, value in criteria.items()},
                    mode='constraint',
                    selected_value=None,
                    observed_metric=None,
                    note=f'Failed at lower bound ({self.lower_bound})',
                    assumption='SLA satisfaction is monotonic as pressure increases',
                )
                return

        # Binary search
        logger.info(f'Binary search in [{lower}, {upper}]')
        best_val = lower
        left, right = lower + 1, upper - 1

        # Check upper bound if it was passed (edge case where loop broke due to max concurrency)
        if check(upper):
            best_val = upper
            left = right + 1

        while left <= right:
            mid = (left + right) // 2
            logger.info(f'Binary search checking: {mid}')
            if check(mid):
                best_val = mid
                left = mid + 1
            else:
                right = mid - 1

        best_val = max(best_val, best_observed) if best_observed is not None else best_val
        logger.info(f'SLA Auto-tune finished. Criteria: {criteria_desc}. Best observed {self.sla_variable}: {best_val}')
        self._record_selection(
            criteria={key: str(value) for key, value in criteria.items()},
            mode='constraint',
            selected_value=best_val,
            observed_metric=None,
            note='Satisfied at the selected tested pressure',
            assumption='SLA satisfaction is monotonic as pressure increases',
        )

    def _save_summary(self, result: SLAResult) -> None:
        json_path = os.path.join(self.args.outputs_dir, 'sla_summary.json')
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=4)
        logger.info(f'SLA summary saved to: {json_path}')


def format_run_statistics(result: SLAResult, tablefmt: str = 'pipe') -> str:
    """Render per-metric run statistics for pressure points that passed the request gate.

    Only metrics measured in at least two runs are shown; with a single run per
    level there is nothing to summarize and the section stays empty.
    """
    rows = []
    for probe in result.probes:
        for metric, stats in sorted(probe.statistics.items()):
            if stats.std is None:
                continue
            rows.append(
                [
                    probe.value,
                    f'Per-run {metric}' if metric.startswith('p99_') else metric,
                    f'{stats.mean:.4g} ± {stats.std:.4g}',
                    f'[{stats.ci_low:.4g}, {stats.ci_high:.4g}]' if stats.ci_low is not None else '-',
                    stats.n,
                ]
            )
    if not rows:
        return ''
    return tabulate(
        rows,
        headers=['Pressure', 'Metric', 'Mean ± std', '95% CI', 'Runs'],
        tablefmt=tablefmt,
    )


def format_sla_tables(result: SLAResult, tablefmt: str = 'pipe') -> str:
    """Render decisions from the same exact counts stored in the SLA result."""
    probe_rows = [
        [
            probe.value,
            f'{probe.succeeded_requests}/{probe.total_requests}',
            'VALID' if probe.valid else 'FAILED',
            ', '.join(f'{group}:{"PASS" if passed else "FAIL"}' for group, passed in probe.group_passes.items()) or '-',
            ', '.join(probe.reasons) if probe.reasons else '-',
        ]
        for probe in result.probes
    ]
    selection_rows = [
        [
            ', '.join(f'{name} {target}' for name, target in selection.criteria.items()),
            selection.selected_value if selection.selected_value is not None else 'None',
            selection.status,
            selection.reason,
        ]
        for selection in result.selections
    ]
    probes = tabulate(
        probe_rows, headers=['Pressure', 'Succeeded/Total', 'Run status', 'Groups', 'Reason'], tablefmt=tablefmt
    )
    selections = tabulate(selection_rows, headers=['Criteria', 'Selected', 'Status', 'Reason'], tablefmt=tablefmt)
    sections = [f'Probes:\n{probes}', f'Selections:\n{selections}']
    statistics = format_run_statistics(result, tablefmt=tablefmt)
    if statistics:
        sections.append(f'Run statistics (per pressure level):\n{statistics}')
    return '\n\n'.join(sections)


def run_sla_auto_tune(args: Arguments, runner: Callable[[Arguments, Optional[str]], Dict[str, Any]]) -> SLAResult:
    tuner = SLAAutoTuner(args, runner)
    return tuner.tune()

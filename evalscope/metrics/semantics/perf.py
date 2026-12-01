"""Perf field semantics.

``PERF_SEMANTICS`` declares the direction, unit and display rules of the public perf
contract. Keys are taken from the ``Metrics`` / ``PercentileMetrics`` constants rather than
written as literals, so renaming a constant cannot silently orphan an entry.

Directions follow what the field measures, not how it reads:

* latency style fields (test duration, TTFT, TPOT, ITL, end-to-end latency) are
  ``lower_is_better``
* throughput style fields (tokens or requests per second) are ``higher_is_better``
* request counts, token counts, cache and speculative-decoding details and the concurrency /
  request-rate knobs are ``diagnostic``: they describe the run, they are not better when larger

Report v2 persists the resolved entries next to embedded perf values; perf archive APIs resolve
the same registry for their own wire shapes. No numeric value is touched.

This module is data only, so ``resolver`` can read it at import time. The functions that bind
these entries to a service payload live in ``resolver`` and are re-exported from the package.
"""

from typing import Any, Dict, Mapping, Tuple

from evalscope.metrics.semantics.entry import MetricEntry
from evalscope.perf.utils.perf_constants import Metrics, PercentileMetrics

PERF_SEMANTICS: Dict[str, MetricEntry] = {
    # --- run shape: knobs and counts, no direction ----------------------------------------
    Metrics.TIME_TAKEN_FOR_TESTS: MetricEntry(
        baseline='diagnostic.unspecified',
        metric_name=Metrics.TIME_TAKEN_FOR_TESTS,
        raw_unit='s',
        display_unit='s',
        display_precision=2,
    ),
    Metrics.NUMBER_OF_CONCURRENCY: MetricEntry(
        baseline='diagnostic.count.items',
        metric_name=Metrics.NUMBER_OF_CONCURRENCY,
    ),
    Metrics.REQUEST_RATE: MetricEntry(
        baseline='diagnostic.unspecified',
        metric_name=Metrics.REQUEST_RATE,
        raw_unit='req/s',
        display_unit='req/s',
        display_precision=2,
    ),
    Metrics.TOTAL_REQUESTS: MetricEntry(
        baseline='diagnostic.count.items',
        metric_name=Metrics.TOTAL_REQUESTS,
    ),
    Metrics.SUCCEED_REQUESTS: MetricEntry(
        baseline='diagnostic.count.items',
        metric_name=Metrics.SUCCEED_REQUESTS,
    ),
    Metrics.FAILED_REQUESTS: MetricEntry(
        baseline='diagnostic.count.items',
        metric_name=Metrics.FAILED_REQUESTS,
    ),
    Metrics.STREAM_REQUESTS: MetricEntry(
        baseline='diagnostic.count.items',
        metric_name=Metrics.STREAM_REQUESTS,
    ),
    Metrics.NON_STREAM_REQUESTS: MetricEntry(
        baseline='diagnostic.count.items',
        metric_name=Metrics.NON_STREAM_REQUESTS,
    ),
    # --- throughput: higher is better -----------------------------------------------------
    Metrics.REQUEST_THROUGHPUT: MetricEntry(
        baseline='perf.throughput.requests_per_second',
        metric_name=Metrics.REQUEST_THROUGHPUT,
    ),
    Metrics.OUTPUT_TOKEN_THROUGHPUT: MetricEntry(
        baseline='perf.throughput.tokens_per_second',
        metric_name=Metrics.OUTPUT_TOKEN_THROUGHPUT,
    ),
    Metrics.TOTAL_TOKEN_THROUGHPUT: MetricEntry(
        baseline='perf.throughput.tokens_per_second',
        metric_name=Metrics.TOTAL_TOKEN_THROUGHPUT,
    ),
    Metrics.DEVICE_COUNT: MetricEntry(
        baseline='diagnostic.count.items',
        metric_name=Metrics.DEVICE_COUNT,
    ),
    Metrics.OUTPUT_TOKEN_THROUGHPUT_PER_DEVICE: MetricEntry(
        baseline='perf.throughput.tokens_per_second',
        metric_name=Metrics.OUTPUT_TOKEN_THROUGHPUT_PER_DEVICE,
    ),
    Metrics.TOTAL_TOKEN_THROUGHPUT_PER_DEVICE: MetricEntry(
        baseline='perf.throughput.tokens_per_second',
        metric_name=Metrics.TOTAL_TOKEN_THROUGHPUT_PER_DEVICE,
    ),
    Metrics.INPUT_TOKEN_THROUGHPUT: MetricEntry(
        baseline='perf.throughput.tokens_per_second',
        metric_name=Metrics.INPUT_TOKEN_THROUGHPUT,
    ),
    # --- latency: lower is better ---------------------------------------------------------
    Metrics.AVERAGE_LATENCY: MetricEntry(
        baseline='perf.latency.seconds',
        metric_name=Metrics.AVERAGE_LATENCY,
    ),
    Metrics.AVERAGE_TIME_TO_FIRST_TOKEN: MetricEntry(
        baseline='perf.latency.milliseconds',
        metric_name=Metrics.AVERAGE_TIME_TO_FIRST_TOKEN,
    ),
    Metrics.AVERAGE_TIME_PER_OUTPUT_TOKEN: MetricEntry(
        baseline='perf.latency.milliseconds',
        metric_name=Metrics.AVERAGE_TIME_PER_OUTPUT_TOKEN,
    ),
    Metrics.AVERAGE_INTER_TOKEN_LATENCY: MetricEntry(
        baseline='perf.latency.milliseconds',
        metric_name=Metrics.AVERAGE_INTER_TOKEN_LATENCY,
    ),
    Metrics.AVERAGE_STEADY_INTER_TOKEN_LATENCY: MetricEntry(
        baseline='perf.latency.milliseconds',
        metric_name=Metrics.AVERAGE_STEADY_INTER_TOKEN_LATENCY,
    ),
    Metrics.AVERAGE_PD_HANDOFF_LATENCY: MetricEntry(
        baseline='perf.latency.milliseconds',
        metric_name=Metrics.AVERAGE_PD_HANDOFF_LATENCY,
    ),
    Metrics.AVERAGE_PD_HANDOFF_OVERHEAD: MetricEntry(
        baseline='perf.latency.milliseconds',
        metric_name=Metrics.AVERAGE_PD_HANDOFF_OVERHEAD,
    ),
    Metrics.AVERAGE_FIRST_TURN_TTFT: MetricEntry(
        baseline='perf.latency.milliseconds',
        metric_name=Metrics.AVERAGE_FIRST_TURN_TTFT,
    ),
    Metrics.AVERAGE_SUBSEQUENT_TURN_TTFT: MetricEntry(
        baseline='perf.latency.milliseconds',
        metric_name=Metrics.AVERAGE_SUBSEQUENT_TURN_TTFT,
    ),
    # --- token and turn volume: describes the workload, not its quality -------------------
    Metrics.AVERAGE_INPUT_TOKENS_PER_REQUEST: MetricEntry(
        baseline='diagnostic.count.items',
        metric_name=Metrics.AVERAGE_INPUT_TOKENS_PER_REQUEST,
        display_precision=1,
    ),
    Metrics.AVERAGE_OUTPUT_TOKENS_PER_REQUEST: MetricEntry(
        baseline='diagnostic.count.items',
        metric_name=Metrics.AVERAGE_OUTPUT_TOKENS_PER_REQUEST,
        display_precision=1,
    ),
    Metrics.AVERAGE_INPUT_TURNS_PER_REQUEST: MetricEntry(
        baseline='diagnostic.count.items',
        metric_name=Metrics.AVERAGE_INPUT_TURNS_PER_REQUEST,
        display_precision=1,
    ),
    # --- cache and speculative decoding details -------------------------------------------
    #: Already expressed as a percentage by the pipeline, hence multiplier 1.
    Metrics.AVERAGE_CACHED_PERCENT: MetricEntry(
        baseline='diagnostic.parse_status.ratio',
        metric_name=Metrics.AVERAGE_CACHED_PERCENT,
        value_range={'min': 0.0, 'max': 100.0},
        display_multiplier=1.0,
    ),
    #: Share of successful requests / input tokens that reported cache info; already a percentage.
    Metrics.CACHE_REQUEST_COVERAGE_PERCENT: MetricEntry(
        baseline='diagnostic.parse_status.ratio',
        metric_name=Metrics.CACHE_REQUEST_COVERAGE_PERCENT,
        value_range={'min': 0.0, 'max': 100.0},
        display_multiplier=1.0,
    ),
    Metrics.CACHE_TOKEN_COVERAGE_PERCENT: MetricEntry(
        baseline='diagnostic.parse_status.ratio',
        metric_name=Metrics.CACHE_TOKEN_COVERAGE_PERCENT,
        value_range={'min': 0.0, 'max': 100.0},
        display_multiplier=1.0,
    ),
    # --- reasoning tokens ------------------------------------------------------------------
    #: Reasoning tokens are a subset of completion/output tokens, so this is a
    #: diagnostic count, not an addition to token throughput.
    Metrics.TOTAL_REASONING_TOKENS: MetricEntry(
        baseline='diagnostic.count.items',
        metric_name=Metrics.TOTAL_REASONING_TOKENS,
    ),
    Metrics.AVERAGE_REASONING_TOKENS_PER_REQUEST: MetricEntry(
        baseline='diagnostic.count.items',
        metric_name=Metrics.AVERAGE_REASONING_TOKENS_PER_REQUEST,
        display_precision=1,
    ),
    #: Share of successful requests that reported reasoning tokens; already a percentage.
    Metrics.REASONING_REQUEST_COVERAGE_PERCENT: MetricEntry(
        baseline='diagnostic.parse_status.ratio',
        metric_name=Metrics.REASONING_REQUEST_COVERAGE_PERCENT,
        value_range={'min': 0.0, 'max': 100.0},
        display_multiplier=1.0,
    ),
    Metrics.AVERAGE_DECODED_TOKENS_PER_ITER: MetricEntry(
        baseline='diagnostic.count.items',
        metric_name=Metrics.AVERAGE_DECODED_TOKENS_PER_ITER,
        display_precision=2,
    ),
    Metrics.APPROX_SPECULATIVE_ACCEPTANCE_RATE: MetricEntry(
        baseline='diagnostic.parse_status.ratio',
        metric_name=Metrics.APPROX_SPECULATIVE_ACCEPTANCE_RATE,
    ),
    # --- percentile table: same directions as their summary counterparts ------------------
    PercentileMetrics.TTFT: MetricEntry(
        baseline='perf.latency.milliseconds',
        metric_name=PercentileMetrics.TTFT,
    ),
    PercentileMetrics.ITL: MetricEntry(
        baseline='perf.latency.milliseconds',
        metric_name=PercentileMetrics.ITL,
    ),
    PercentileMetrics.STEADY_ITL: MetricEntry(
        baseline='perf.latency.milliseconds',
        metric_name=PercentileMetrics.STEADY_ITL,
    ),
    PercentileMetrics.PD_HANDOFF_LATENCY: MetricEntry(
        baseline='perf.latency.milliseconds',
        metric_name=PercentileMetrics.PD_HANDOFF_LATENCY,
    ),
    PercentileMetrics.PD_HANDOFF_OVERHEAD: MetricEntry(
        baseline='perf.latency.milliseconds',
        metric_name=PercentileMetrics.PD_HANDOFF_OVERHEAD,
    ),
    PercentileMetrics.TPOT: MetricEntry(
        baseline='perf.latency.milliseconds',
        metric_name=PercentileMetrics.TPOT,
    ),
    PercentileMetrics.LATENCY: MetricEntry(
        baseline='perf.latency.seconds',
        metric_name=PercentileMetrics.LATENCY,
    ),
    PercentileMetrics.OUTPUT_THROUGHPUT: MetricEntry(
        baseline='perf.throughput.tokens_per_second',
        metric_name=PercentileMetrics.OUTPUT_THROUGHPUT,
    ),
    PercentileMetrics.INPUT_THROUGHPUT: MetricEntry(
        baseline='perf.throughput.tokens_per_second',
        metric_name=PercentileMetrics.INPUT_THROUGHPUT,
    ),
    PercentileMetrics.TOTAL_THROUGHPUT: MetricEntry(
        baseline='perf.throughput.tokens_per_second',
        metric_name=PercentileMetrics.TOTAL_THROUGHPUT,
    ),
    PercentileMetrics.DECODE_THROUGHPUT: MetricEntry(
        baseline='perf.throughput.tokens_per_second',
        metric_name=PercentileMetrics.DECODE_THROUGHPUT,
    ),
    PercentileMetrics.INPUT_TOKENS: MetricEntry(
        baseline='diagnostic.count.items',
        metric_name=PercentileMetrics.INPUT_TOKENS,
    ),
    PercentileMetrics.OUTPUT_TOKENS: MetricEntry(
        baseline='diagnostic.count.items',
        metric_name=PercentileMetrics.OUTPUT_TOKENS,
    ),
    PercentileMetrics.REASONING_TOKENS: MetricEntry(
        baseline='diagnostic.count.items',
        metric_name=PercentileMetrics.REASONING_TOKENS,
    ),
    #: The percentile label column itself, carried along so the table has no unlabelled key.
    PercentileMetrics.PERCENTILES: MetricEntry(
        baseline='diagnostic.unspecified',
        metric_name=PercentileMetrics.PERCENTILES,
        display_precision=0,
    ),
}
"""Perf field key -> catalog entry. Keys come from the perf name constants."""

PerfAlias = Tuple[str, Mapping[str, Any]]


def _materialize_aliases(aliases: Mapping[str, PerfAlias]) -> None:
    """Materialize wire-key aliases from one already declared perf field."""
    for field_key, (source_key, overrides) in aliases.items():
        PERF_SEMANTICS[field_key] = PERF_SEMANTICS[source_key].model_copy(update=dict(overrides))


# In-report perf and the run-list API use stable paths instead of the public perf constant labels.
PERF_API_ALIASES: Dict[str, PerfAlias] = {
    'latency': (Metrics.AVERAGE_LATENCY, {'metric_name': 'Latency'}),
    'best_latency': (Metrics.AVERAGE_LATENCY, {'metric_name': 'Best Latency'}),
    # These payloads store seconds, whereas the public perf constants already store milliseconds.
    'ttft': (
        Metrics.AVERAGE_LATENCY,
        {
            'metric_name': 'TTFT',
            'display_multiplier': 1000.0,
            'display_unit': 'ms',
            'display_precision': 1,
        },
    ),
    'tpot': (
        Metrics.AVERAGE_LATENCY,
        {
            'metric_name': 'TPOT',
            'display_multiplier': 1000.0,
            'display_unit': 'ms',
            'display_precision': 1,
        },
    ),
    'throughput.avg_output_tps': (Metrics.OUTPUT_TOKEN_THROUGHPUT, {'metric_name': 'Output Throughput'}),
    'throughput.avg_req_ps': (Metrics.REQUEST_THROUGHPUT, {'metric_name': 'Request Throughput'}),
    'best_rps': (Metrics.REQUEST_THROUGHPUT, {'metric_name': 'Best RPS', 'display_unit': ''}),
    'usage.input_tokens': (Metrics.TOTAL_REQUESTS, {'metric_name': 'Input Tokens'}),
    'usage.output_tokens': (Metrics.TOTAL_REQUESTS, {'metric_name': 'Output Tokens'}),
    'usage.total_tokens': (Metrics.TOTAL_REQUESTS, {'metric_name': 'Total Tokens'}),
    'n_samples': (Metrics.TOTAL_REQUESTS, {'metric_name': 'Samples'}),
}
_materialize_aliases(PERF_API_ALIASES)

# Success rate has no equivalent public perf constant: the API stores it on an existing 0-100 scale.
PERF_SEMANTICS['success_rate'] = MetricEntry(
    baseline='quality.score.points_100',
    metric_name='Success Rate',
)

__all__ = ['PERF_API_ALIASES', 'PERF_SEMANTICS']

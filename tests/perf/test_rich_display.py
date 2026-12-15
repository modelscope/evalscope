# Copyright (c) Alibaba, Inc. and its affiliates.
"""Unit tests for the refactored LLM rich display tables."""
import io
import unittest

from rich.console import Console

from evalscope.metrics.semantics import format_perf_value
from evalscope.perf.utils.perf_constants import Metrics, PercentileMetrics
from evalscope.perf.utils.perf_models import BenchmarkSummary, PercentileResult, PercentileRow
from evalscope.perf.utils.rich_display import (
    AnalysisResult,
    DualConsole,
    EmbCol,
    EmbeddingResultAnalyzer,
    LLMSummaryRenderer,
)
from evalscope.perf.utils.trace_metrics import TraceLevelSummary, TraceMetricStats
from evalscope.perf.utils.workload_timeline import WorkloadThroughput, WorkloadThroughputRow


def _make_summary(**overrides) -> BenchmarkSummary:
    defaults = dict(
        time_taken=10.0,
        concurrency=2,
        request_rate=-1,
        total_requests=20,
        succeed_requests=20,
        failed_requests=0,
        request_throughput=2.0,
        avg_latency=1.5,
        avg_input_tokens=500.0,
        output_token_throughput=50.0,
        total_token_throughput=550.0,
        avg_ttft=100.0,
        avg_tpot=20.0,
        avg_itl=18.0,
        avg_output_tokens=100.0,
        input_token_throughput=500.0,
    )
    defaults.update(overrides)
    return BenchmarkSummary(**defaults)


def _make_percentiles() -> PercentileResult:
    return PercentileResult(rows=[
        PercentileRow(percentile='50%', latency=1.2, ttft=80.0, tpot=18.0,
                      input_tokens=450.0, output_tokens=90.0),
        PercentileRow(percentile='99%', latency=3.5, ttft=200.0, tpot=35.0,
                      input_tokens=900.0, output_tokens=300.0),
        PercentileRow(percentile='max', latency=5.0, ttft=350.0, tpot=50.0,
                      input_tokens=1024.0, output_tokens=512.0),
    ])


def _make_trace_summary() -> TraceLevelSummary:
    return TraceLevelSummary(n_traces=3, rows=[
        TraceMetricStats(metric='Latency (s)', mean=51.3, min=13.8, p50=53.1,
                         p90=80.2, p95=83.6, p99=86.3, max=87.0),
        TraceMetricStats(metric='Cache Hit Rate (%)', mean=36.0, min=24.3, p50=41.4,
                         p90=42.1, p95=42.1, p99=42.2, max=42.2),
    ])


def _make_workload() -> WorkloadThroughput:
    return WorkloadThroughput(n_samples=29, wall_time_s=87.0, last_window_s=30.0, warmup_frac=0.2, rows=[
        WorkloadThroughputRow(metric='Total Prompt tok/s', overall=3118.7, last_window=3028.2, steady_state=3035.0),
        WorkloadThroughputRow(metric='Completion tok/s', overall=46.2, last_window=48.2, steady_state=45.2),
    ])


def _build_all_results(configs):
    """Build all_results dict from a list of config dicts.

    Each config dict may contain: summary, percentiles, trace_summary, workload_throughput.
    Keys are auto-generated as parallel_N_number_M.
    """
    results = {}
    for i, cfg in enumerate(configs):
        summary = cfg.get('summary', _make_summary(concurrency=2 * (i + 1)))
        key = f'parallel_{summary.concurrency}_number_{summary.total_requests}'
        entry = {
            'metrics': summary,
            'percentiles': cfg.get('percentiles', _make_percentiles()),
        }
        if 'trace_summary' in cfg:
            entry['trace_summary'] = cfg['trace_summary']
        if 'workload_throughput' in cfg:
            entry['workload_throughput'] = cfg['workload_throughput']
        results[key] = entry
    return results


def _capture(all_results) -> str:
    """Render all_results through LLMSummaryRenderer and return captured text."""
    renderer = LLMSummaryRenderer()
    entries = renderer._collect_entries(all_results)

    buf = io.StringIO()
    console = Console(file=buf, width=120, force_terminal=False)
    devnull = Console(file=io.StringIO(), width=120, force_terminal=False)
    dc = DualConsole(console, devnull)

    renderer._render_overview_table(entries, dc)
    renderer._render_per_request_metrics(entries, dc)
    renderer._render_per_trace_metrics(entries, dc)
    renderer._render_workload_throughput(entries, dc)
    return buf.getvalue()


class TestOverviewTable(unittest.TestCase):

    def test_single_run(self):
        results = _build_all_results([{'summary': _make_summary()}])
        text = _capture(results)
        self.assertIn('Performance Overview', text)
        self.assertIn('2', text)
        self.assertIn('50', text)
        self.assertIn('100%', text)

    def test_sweep(self):
        results = _build_all_results([
            {'summary': _make_summary(concurrency=2)},
            {'summary': _make_summary(concurrency=4, total_requests=40, succeed_requests=40)},
        ])
        text = _capture(results)
        self.assertIn('2', text)
        self.assertIn('4', text)

    def test_open_loop(self):
        results = _build_all_results([{
            'summary': _make_summary(concurrency=-1, request_rate=5.0),
        }])
        text = _capture(results)
        self.assertIn('│    - │    5 │', text)

    def test_traces_column(self):
        results = _build_all_results([{
            'summary': _make_summary(),
            'trace_summary': _make_trace_summary(),
        }])
        text = _capture(results)
        self.assertIn('Traces', text)
        self.assertIn('3', text)


class TestEmbeddingResultAnalyzer(unittest.TestCase):

    def test_formats_rows_with_registry_field_keys(self):
        summary = _make_summary(
            request_rate=1.23456,
            request_throughput=2.34567,
            avg_latency=1.23456,
            input_token_throughput=500.678,
            avg_input_tokens=123.456,
        )
        percentiles = PercentileResult(rows=[
            PercentileRow(percentile='99%', latency=3.45678, input_throughput=400.678),
        ])

        row = EmbeddingResultAnalyzer()._build_row(summary, percentiles)

        expected = {
            EmbCol.RATE.key: format_perf_value(summary.request_rate, Metrics.REQUEST_RATE, include_unit=False),
            EmbCol.RPS.key: format_perf_value(
                summary.request_throughput, Metrics.REQUEST_THROUGHPUT, include_unit=False
            ),
            EmbCol.AVG_LATENCY.key: format_perf_value(
                summary.avg_latency, Metrics.AVERAGE_LATENCY, include_unit=False
            ),
            EmbCol.P99_LATENCY.key: format_perf_value(3.45678, PercentileMetrics.LATENCY, include_unit=False),
            EmbCol.AVG_INPUT_TPS.key: format_perf_value(
                summary.input_token_throughput, Metrics.INPUT_TOKEN_THROUGHPUT, include_unit=False
            ),
            EmbCol.P99_INPUT_TPS.key: format_perf_value(
                400.678, PercentileMetrics.INPUT_THROUGHPUT, include_unit=False
            ),
            EmbCol.AVG_INPUT_TOKENS.key: format_perf_value(
                summary.avg_input_tokens, Metrics.AVERAGE_INPUT_TOKENS_PER_REQUEST, include_unit=False
            ),
            EmbCol.SUCCESS_RATE.key: format_perf_value(summary.success_rate, 'success_rate', include_unit=True),
        }
        for key, value in expected.items():
            self.assertEqual(row[key], value)


class TestPerRequestMetrics(unittest.TestCase):

    def test_single_run(self):
        results = _build_all_results([{'summary': _make_summary()}])
        text = _capture(results)
        self.assertIn('Per-Request Metrics', text)
        self.assertIn('Latency (s)', text)
        self.assertIn('TTFT (ms)', text)
        self.assertIn('TPOT (ms)', text)
        self.assertIn('Input Tokens', text)
        self.assertIn('Output Tokens', text)
        # max column header and max latency value from fixture
        lines = [line for line in text.splitlines() if 'max' in line.lower()]
        self.assertTrue(any('max' in line for line in lines), 'max column should appear in Per-Request Metrics')
        self.assertIn('5', text)  # max latency from _make_percentiles

    def test_multi_turn_rows(self):
        results = _build_all_results([{
            'summary': _make_summary(
                avg_turns=3.5,
                avg_cached_percent=42.0,
                avg_first_turn_ttft=500.0,
                avg_subsequent_turn_ttft=100.0,
            ),
        }])
        text = _capture(results)
        self.assertIn('Turns/Req', text)
        self.assertIn('Cache Hit (%)', text)
        self.assertIn('1st-Turn TTFT (ms)', text)
        self.assertIn('Subseq. TTFT (ms)', text)

    def test_spec_decode_rows(self):
        results = _build_all_results([{
            'summary': _make_summary(
                avg_decoded_tokens_per_iter=3.5,
                approx_spec_acceptance_rate=0.7,
            ),
        }])
        text = _capture(results)
        self.assertIn('Decoded Tok/Iter', text)
        self.assertIn('Spec. Accept Rate', text)
        self.assertIn('70%', text)

    def test_decode_tps_shown(self):
        results = _build_all_results([{'summary': _make_summary(avg_tpot=20.0)}])
        text = _capture(results)
        self.assertIn('Decode toks/s', text)
        self.assertIn('Decode toks/s │  50', text)

    def test_no_ttft_when_zero(self):
        results = _build_all_results([{
            'summary': _make_summary(avg_ttft=0.0, avg_tpot=0.0),
            'percentiles': PercentileResult(rows=[
                PercentileRow(percentile='50%', latency=1.2, input_tokens=450.0),
                PercentileRow(percentile='99%', latency=3.5, input_tokens=900.0),
            ]),
        }])
        text = _capture(results)
        self.assertNotIn('TTFT (ms)', text)
        self.assertNotIn('TPOT (ms)', text)


class TestPerTraceMetrics(unittest.TestCase):

    def test_single_turn_not_shown(self):
        results = _build_all_results([{'summary': _make_summary()}])
        text = _capture(results)
        self.assertNotIn('Per-Trace Metrics', text)

    def test_multi_turn_shown(self):
        results = _build_all_results([{
            'summary': _make_summary(),
            'trace_summary': _make_trace_summary(),
        }])
        text = _capture(results)
        self.assertIn('Per-Trace Metrics', text)
        self.assertIn('Latency (s)', text)
        self.assertIn('Cache Hit Rate (%)', text)
        self.assertIn('51.3', text)

    def test_sweep_merged(self):
        results = _build_all_results([
            {'summary': _make_summary(concurrency=2), 'trace_summary': _make_trace_summary()},
            {'summary': _make_summary(concurrency=4, total_requests=40, succeed_requests=40),
             'trace_summary': _make_trace_summary()},
        ])
        text = _capture(results)
        count = text.count('Per-Trace Metrics')
        self.assertEqual(count, 1)


class TestWorkloadThroughput(unittest.TestCase):

    def test_single_run(self):
        results = _build_all_results([{
            'summary': _make_summary(),
            'workload_throughput': _make_workload(),
        }])
        text = _capture(results)
        self.assertIn('Workload Throughput', text)
        self.assertIn('Total Prompt tok/s', text)
        self.assertIn('Completion tok/s', text)
        self.assertIn('3118.7', text)
        self.assertIn('Last 30s', text)

    def test_sweep_merged(self):
        results = _build_all_results([
            {'summary': _make_summary(concurrency=2), 'workload_throughput': _make_workload()},
            {'summary': _make_summary(concurrency=4, total_requests=40, succeed_requests=40),
             'workload_throughput': _make_workload()},
        ])
        text = _capture(results)
        count = text.count('Workload Throughput')
        self.assertEqual(count, 1)

    def test_not_shown_when_absent(self):
        results = _build_all_results([{'summary': _make_summary()}])
        text = _capture(results)
        self.assertNotIn('Workload Throughput', text)


class _RunStub:
    """Minimal run object accepted by build_summary_table."""

    def __init__(self, summary):
        self.summary = summary
        self.success_rate = 1.0
        self.number = 1
        self.parallel = 1
        self.args = None

    def get_p99(self, metric):
        return None


class TestGenerationCompareColumns(unittest.TestCase):
    """The cross-run compare table must surface per-request token counts."""

    def test_contains_avg_input_and_output_tokens(self):
        from evalscope.perf.utils.report.summary import build_summary_table

        runs = [_RunStub(_make_summary(concurrency=2))]
        columns, _ = build_summary_table(runs, is_embedding_flag=False)
        keys = {c['key'] for c in columns}
        self.assertIn('avg_input_tokens', keys)
        self.assertIn('avg_output_tokens', keys)

    def test_values_are_projected_onto_columns(self):
        from evalscope.perf.utils.report.summary import build_summary_table

        runs = [_RunStub(_make_summary(concurrency=2, avg_input_tokens=500.0, avg_output_tokens=100.0))]
        columns, rows = build_summary_table(runs, is_embedding_flag=False)
        values = rows[0]['values']
        self.assertEqual(values['avg_input_tokens'], 500.0)
        self.assertEqual(values['avg_output_tokens'], 100.0)
        # Every column key must resolve to a value (no silently dropped column).
        for column in columns:
            self.assertIn(column['key'], values)


    def test_legacy_summary_without_token_fields_drops_columns(self):
        from evalscope.perf.utils.report.summary import build_summary_table

        # Historical benchmark_summary.json files predate the token fields: the
        # payload omits them (Defaults still 0.0) and they must not be rendered
        # as a real zero average with a positive sample count.
        legacy = BenchmarkSummary(
            time_taken=10.0,
            concurrency=2,
            request_rate=-1,
            total_requests=20,
            succeed_requests=20,
            request_throughput=2.0,
            avg_latency=1.5,
        )
        self.assertNotIn('avg_input_tokens', legacy.model_fields_set)
        columns, rows = build_summary_table([_RunStub(legacy)], is_embedding_flag=False)
        keys = {c['key'] for c in columns}
        self.assertNotIn('avg_input_tokens', keys)
        self.assertNotIn('avg_output_tokens', keys)
        self.assertNotIn('avg_input_tokens', rows[0]['values'])

    def test_token_columns_kept_when_zero_is_recorded(self):
        from evalscope.perf.utils.report.summary import build_summary_table

        # A summary that explicitly recorded zero tokens is a real measurement
        # and must still be shown.
        zero = BenchmarkSummary(
            time_taken=10.0,
            concurrency=2,
            request_rate=-1,
            total_requests=20,
            succeed_requests=20,
            request_throughput=2.0,
            avg_latency=1.5,
            avg_input_tokens=0.0,
            avg_output_tokens=0.0,
        )
        columns, rows = build_summary_table([_RunStub(zero)], is_embedding_flag=False)
        keys = {c['key'] for c in columns}
        self.assertIn('avg_input_tokens', keys)
        self.assertIn('avg_output_tokens', keys)
        self.assertEqual(rows[0]['values']['avg_input_tokens'], 0.0)


def _make_legacy_summary(**overrides) -> BenchmarkSummary:
    """A summary shaped like historical benchmark_summary.json files."""
    defaults = dict(
        time_taken=10.0,
        concurrency=2,
        request_rate=-1,
        total_requests=20,
        succeed_requests=20,
        request_throughput=2.0,
        avg_latency=1.5,
    )
    defaults.update(overrides)
    return BenchmarkSummary(**defaults)


class TestItlAndDecodeCompareColumns(unittest.TestCase):
    """The compare table must surface ITL and per-request decode speed (#2242)."""

    def test_streaming_run_surfaces_itl_and_decode(self):
        from evalscope.perf.utils.report.summary import build_summary_table

        runs = [
            _RunStub(_make_summary(concurrency=2, avg_tpot=20.0, avg_itl=18.0, avg_steady_itl=15.0))
        ]
        columns, rows = build_summary_table(runs, is_embedding_flag=False)
        keys = [column['key'] for column in columns]
        self.assertIn('avg_itl', keys)
        self.assertIn('decode_throughput', keys)
        # ITL sits with the decode-phase latencies, decode speed with the throughput columns.
        self.assertLess(keys.index('avg_tpot'), keys.index('avg_itl'))
        self.assertLess(keys.index('avg_itl'), keys.index('avg_steady_itl'))
        self.assertLess(keys.index('output_token_throughput'), keys.index('decode_throughput'))
        values = rows[0]['values']
        self.assertEqual(values['avg_itl'], 18.0)
        # Decode speed is the per-request 1 / TPOT definition evaluated at the average TPOT.
        self.assertEqual(values['decode_throughput'], 50.0)

    def test_legacy_summary_drops_itl_and_decode_columns(self):
        from evalscope.perf.utils.report.summary import build_summary_table

        # Historical summaries predate 'Avg ITL (ms)' and 'Avg TPOT (ms)': the
        # pydantic defaults must not render as real measurements.
        legacy = _make_legacy_summary()
        self.assertNotIn('avg_itl', legacy.model_fields_set)
        self.assertIsNone(legacy.avg_tpot)
        columns, rows = build_summary_table([_RunStub(legacy)], is_embedding_flag=False)
        keys = {column['key'] for column in columns}
        self.assertNotIn('avg_itl', keys)
        self.assertNotIn('decode_throughput', keys)
        self.assertNotIn('avg_itl', rows[0]['values'])
        self.assertNotIn('decode_throughput', rows[0]['values'])

    def test_zero_itl_sentinel_rendered_as_missing(self):
        from evalscope.perf.utils.report.summary import build_summary_table

        # The pipeline writes 'Avg ITL (ms) = 0.0' when no inter-token interval
        # exists (pure non-stream, one-token replies, all-failed). A genuine
        # 0 ms average is impossible, so the sentinel must not surface as a
        # real measurement - it renders as missing with a zero sample count.
        sentinel_only = [_RunStub(_make_summary(concurrency=2, avg_itl=0.0))]
        columns, rows = build_summary_table(sentinel_only, is_embedding_flag=False)
        self.assertNotIn('avg_itl', {column['key'] for column in columns})

        measured = _make_summary(concurrency=1, avg_itl=18.0)
        sentinel = _make_summary(concurrency=2, avg_itl=0.0)
        columns, rows = build_summary_table([_RunStub(measured), _RunStub(sentinel)], is_embedding_flag=False)
        self.assertIn('avg_itl', {column['key'] for column in columns})
        self.assertEqual([row['values']['avg_itl'] for row in rows], [18.0, None])
        self.assertEqual([row['sample_counts']['avg_itl'] for row in rows], [20, 0])

    def test_non_stream_run_has_no_decode_column(self):
        from evalscope.perf.utils.report.summary import build_summary_table

        # A recorded zero TPOT means no decode phase, so no decode speed exists.
        runs = [_RunStub(_make_summary(concurrency=2, avg_tpot=0.0))]
        columns, rows = build_summary_table(runs, is_embedding_flag=False)
        keys = {column['key'] for column in columns}
        self.assertIn('avg_tpot', keys)
        self.assertEqual(rows[0]['values']['avg_tpot'], 0.0)
        self.assertNotIn('decode_throughput', keys)

    def test_mixed_sweep_keeps_itl_and_marks_unmeasured_runs(self):
        from evalscope.perf.utils.report.summary import build_summary_table

        measured = _make_summary(concurrency=1, avg_itl=18.0, avg_tpot=20.0)
        unmeasured = _make_legacy_summary(avg_tpot=25.0)
        columns, rows = build_summary_table([_RunStub(measured), _RunStub(unmeasured)], is_embedding_flag=False)
        keys = {column['key'] for column in columns}
        self.assertIn('avg_itl', keys)
        self.assertEqual([row['values']['avg_itl'] for row in rows], [18.0, None])
        # The observation count drops to zero where the value is missing.
        self.assertEqual([row['sample_counts']['avg_itl'] for row in rows], [20, 0])
        self.assertEqual([row['values']['decode_throughput'] for row in rows], [50.0, 40.0])

    def test_partially_measured_tpot_drops_decode_column(self):
        from evalscope.perf.utils.report.summary import build_summary_table

        # One run without TPOT removes the whole TPOT column group, decode included.
        measured = _make_summary(concurrency=1, avg_itl=18.0, avg_tpot=20.0)
        unmeasured = _make_legacy_summary(avg_itl=15.0)
        columns, _ = build_summary_table([_RunStub(measured), _RunStub(unmeasured)], is_embedding_flag=False)
        keys = {column['key'] for column in columns}
        for key in ('avg_tpot', 'p99_tpot', 'decode_throughput'):
            self.assertNotIn(key, keys)
        self.assertIn('avg_itl', keys)

    def test_embedding_table_has_no_generation_columns(self):
        from evalscope.perf.utils.report.summary import build_summary_table

        runs = [_RunStub(_make_summary(concurrency=2))]
        columns, _ = build_summary_table(runs, is_embedding_flag=True)
        keys = {column['key'] for column in columns}
        self.assertNotIn('avg_itl', keys)
        self.assertNotIn('decode_throughput', keys)

    def test_summary_items_report_decode_speed(self):
        from evalscope.perf.utils.report.summary import build_summary_items

        items = build_summary_items(_make_summary(concurrency=2, avg_tpot=20.0), is_embedding_flag=False)
        values = {item['key']: item['value'] for item in items}
        self.assertEqual(values['Decode (tok/s) @ Avg TPOT'], '50')
        # Missing TPOT (non-stream or legacy runs) renders as missing, not zero.
        values = {
            item['key']: item['value']
            for item in build_summary_items(_make_summary(concurrency=2, avg_tpot=None), is_embedding_flag=False)
        }
        self.assertEqual(values['Decode (tok/s) @ Avg TPOT'], '—')
        # A legacy summary without the ITL key must not render the 0.0 default.
        values = {item['key']: item['value'] for item in build_summary_items(
            _make_legacy_summary(), is_embedding_flag=False
        )}
        self.assertEqual(values['Avg ITL (ms)'], '—')
        # The 0 ms ITL sentinel is missing data, not a real 0 ms measurement.
        values = {item['key']: item['value'] for item in build_summary_items(
            _make_summary(concurrency=2, avg_itl=0.0), is_embedding_flag=False
        )}
        self.assertEqual(values['Avg ITL (ms)'], '—')

    def test_pipeline_omits_itl_when_no_inter_token_interval_exists(self):
        from evalscope.perf.utils.benchmark_util import MetricsAccumulator
        from evalscope.perf.utils.perf_constants import Metrics

        # An empty (all-failed or non-stream) run has no inter-token interval:
        # the summary must omit 'Avg ITL (ms)' instead of writing the 0 ms
        # sentinel, matching the Steady ITL / PD handoff conventions.
        accumulator = MetricsAccumulator(concurrency=2, rate=-1, n_total=2)
        result = accumulator.to_result()
        self.assertEqual(result.avg_inter_token_latency, -1)
        message = result.create_message(api_type='openai')
        self.assertNotIn(Metrics.AVERAGE_INTER_TOKEN_LATENCY, message)


class TestCollectEntries(unittest.TestCase):

    def test_sorted_by_concurrency(self):
        results = _build_all_results([
            {'summary': _make_summary(concurrency=4, total_requests=40, succeed_requests=40)},
            {'summary': _make_summary(concurrency=2)},
        ])
        entries = LLMSummaryRenderer._collect_entries(results)
        concurrencies = [e[0].concurrency for e in entries]
        self.assertEqual(concurrencies, [2, 4])

    def test_open_loop_sorted_by_rate(self):
        results = _build_all_results([
            {'summary': _make_summary(concurrency=-1, request_rate=10.0)},
            {'summary': _make_summary(concurrency=-1, request_rate=5.0, total_requests=10, succeed_requests=10)},
        ])
        entries = LLMSummaryRenderer._collect_entries(results)
        rates = [e[0].request_rate for e in entries]
        self.assertEqual(rates, [5.0, 10.0])


if __name__ == '__main__':
    unittest.main()

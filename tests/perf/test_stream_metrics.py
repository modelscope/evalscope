# Copyright (c) Alibaba, Inc. and its affiliates.
"""Unit tests for stream/non-stream metric bucketing.

Covers the is_stream decide-once classification, MetricsAccumulator bucketing,
and percentile path filtering — all as pure-logic tests with no model service
dependency (a mock SQLite result table is used for the percentile path).
"""
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from unittest.mock import patch

from evalscope.perf.utils.benchmark_util import BenchmarkData, MetricsAccumulator, is_stream_body
from evalscope.perf.utils.db_util import create_result_table, get_percentile_results, insert_benchmark_data
from evalscope.perf.utils.perf_constants import Metrics, PercentileMetrics
from evalscope.perf.utils.perf_models import BenchmarkSummary


def _make(**kwargs):
    """Build a BenchmarkData with sensible streaming defaults."""
    data = BenchmarkData()
    data.success = kwargs.get('success', True)
    data.start_time = 0.0
    data.completed_time = 1.0
    data.query_latency = kwargs.get('latency', 1.0)
    data.first_chunk_latency = kwargs.get('fcl', 0.3)
    data.time_per_output_token = kwargs.get('tpot', 0.02)
    data.prompt_tokens = kwargs.get('prompt_tokens', 10)
    data.completion_tokens = kwargs.get('completion_tokens', 50)
    data.inter_chunk_latency = kwargs.get('itl', [0.02] * 49)
    data.decoded_tokens_per_iter = kwargs.get('decoded', 4.0)
    data.is_stream = kwargs.get('is_stream', True)
    data.request = kwargs.get('request', '{}')
    data.response_messages = []
    return data


class _DummyPlugin:
    def __init__(self, prompt, completion):
        self._p, self._c = prompt, completion

    def parse_responses(self, responses, request=None, **kw):
        return self._p, self._c


class TestIsStreamClassification(unittest.TestCase):
    """Tests for the is_stream_body() helper used on error/timeout paths."""

    def test_absent_is_nonstream(self):
        self.assertFalse(is_stream_body({}))

    def test_truthy_non_bool_is_nonstream(self):
        self.assertFalse(is_stream_body({'stream': 'true'}))
        self.assertFalse(is_stream_body({'stream': 'True'}))
        self.assertFalse(is_stream_body({'stream': 1}))


class TestAccumulatorBucketing(unittest.TestCase):

    def setUp(self):
        self.plugin = _DummyPlugin(10, 50)

    def test_interval_averages_weight_by_interval_count(self) -> None:
        acc = MetricsAccumulator(enable_pd_metrics=True)
        intervals = []
        steady_intervals = []
        for values in ([], [0.30, 0.10, 0.20], [0.60], [0.50, 0.40]):
            acc.update(_make(itl=values), self.plugin)
            intervals.extend(values)
            steady_intervals.extend(values[1:])
            result = acc.to_result()
            # No inter-token interval yet: ITL is not applicable, same -1
            # sentinel as steady ITL, not a fake 0 ms average.
            self.assertAlmostEqual(result.avg_inter_token_latency, sum(intervals) / len(intervals) if intervals else -1)
            self.assertAlmostEqual(
                result.avg_steady_inter_token_latency,
                sum(steady_intervals) / len(steady_intervals) if steady_intervals else -1,
            )

        expected = acc.to_result()
        warmup = _make(itl=[100.0, 100.0])
        warmup.is_warmup = True
        acc.update(warmup, self.plugin)
        acc.update(_make(itl=[100.0, 100.0], success=False), self.plugin)
        result = acc.to_result()
        self.assertEqual(result.avg_inter_token_latency, expected.avg_inter_token_latency)
        self.assertEqual(result.avg_steady_inter_token_latency, expected.avg_steady_inter_token_latency)

    def test_snapshots_do_not_resum_latency_history(self) -> None:
        acc = MetricsAccumulator(enable_pd_metrics=True)
        for _ in range(10):
            acc.update(_make(itl=[0.01] * 1000), self.plugin)
        expected = acc.to_result()
        with patch(
            'evalscope.perf.utils.benchmark_util.sum',
            side_effect=AssertionError('Metric snapshots must not sum past intervals'),
            create=True,
        ):
            self.assertEqual(acc.to_result(), expected)
            self.assertEqual(acc.to_result(), expected)

    def test_stream_only_metrics_excludes_nonstream(self):
        acc = MetricsAccumulator()
        s1 = _make(fcl=0.3, latency=1.0, itl=[0.02] * 49, is_stream=True)
        s2 = _make(fcl=0.4, latency=1.0, itl=[0.04] * 49, is_stream=True)
        ns1 = _make(fcl=1.5, latency=1.5, itl=[], is_stream=False)
        ns2 = _make(fcl=1.6, latency=1.6, itl=[], is_stream=False)
        for d in (s1, s2, ns1, ns2):
            acc.update(d, self.plugin)
        result = acc.to_result()

        self.assertAlmostEqual(result.avg_first_chunk_latency, (0.3 + 0.4) / 2)
        # TPOT post-finalize: (1.0-0.3)/49, (1.0-0.4)/49
        exp_tpot = ((1.0 - 0.3) / 49 + (1.0 - 0.4) / 49) / 2
        self.assertAlmostEqual(result.avg_time_per_output_token, exp_tpot)
        self.assertAlmostEqual(result.avg_inter_token_latency, (0.02 * 49 + 0.04 * 49) / (2 * 49))

        # Generic latency averaged over all success (n=4)
        self.assertAlmostEqual(result.avg_latency, (1.0 + 1.0 + 1.5 + 1.6) / 4)

    def test_one_token_replies_do_not_lower_avg_tpot(self):
        # A one-token reply has no decode phase, so its TPOT stays 0 and must not
        # count toward the streamed TPOT average.
        acc = MetricsAccumulator()
        for d in (
            _make(fcl=0.3, latency=1.0, is_stream=True),
            _make(fcl=0.3, latency=1.0, is_stream=True),
            _make(fcl=0.3, latency=0.3, completion_tokens=1, itl=[], is_stream=True),
        ):
            acc.update(d, self.plugin)
        result = acc.to_result()

        self.assertAlmostEqual(result.avg_time_per_output_token, (1.0 - 0.3) / 49)

    def test_counts_include_failures(self):
        acc = MetricsAccumulator()
        acc.update(_make(is_stream=True), self.plugin)
        acc.update(_make(is_stream=True, success=False), self.plugin)
        acc.update(_make(is_stream=False), self.plugin)
        acc.update(_make(is_stream=False, success=False), self.plugin)
        result = acc.to_result()

        self.assertEqual(result.total_requests, 4)
        self.assertEqual(result.succeed_requests, 2)
        self.assertEqual(result.failed_requests, 2)
        self.assertEqual(result.stream_requests, 2)
        self.assertEqual(result.non_stream_requests, 2)

    def test_all_stream_no_regression(self):
        acc = MetricsAccumulator()
        acc.update(_make(fcl=0.3, latency=1.0, tpot=0.02, itl=[0.02] * 49, is_stream=True), self.plugin)
        acc.update(_make(fcl=0.5, latency=1.0, tpot=0.03, itl=[0.04] * 49, is_stream=True), self.plugin)
        result = acc.to_result()
        self.assertEqual(result.stream_requests, 2)
        self.assertEqual(result.non_stream_requests, 0)

    def test_all_stream_failed_empty_subset(self):
        acc = MetricsAccumulator()
        acc.update(_make(is_stream=True, success=False), self.plugin)
        acc.update(_make(is_stream=True, success=False), self.plugin)
        result = acc.to_result()
        self.assertEqual(result.stream_requests, 2)
        self.assertEqual(result.succeed_requests, 0)
        self.assertEqual(result.avg_first_chunk_latency, -1)
        self.assertEqual(result.avg_time_per_output_token, -1)

    def test_no_stream_falls_back_to_all_requests(self):
        # Pure non-stream run: TTFT / TPOT fall back to the all-request
        # computation (backward compatible) rather than reporting -1. ITL has
        # no inter-token interval to average, so it stays not-applicable (-1)
        # instead of a fake 0 ms average.
        acc = MetricsAccumulator()
        acc.update(_make(fcl=1.5, latency=2.0, itl=[], is_stream=False), self.plugin)
        result = acc.to_result()
        self.assertEqual(result.avg_first_chunk_latency, 1.5)
        # finalize derives TPOT = (latency - fcl) / (completion_tokens - 1)
        self.assertAlmostEqual(result.avg_time_per_output_token, (2.0 - 1.5) / 49)
        self.assertEqual(result.avg_inter_token_latency, -1)

    def test_generation_summary_reports_input_throughput(self):
        acc = MetricsAccumulator()
        acc.update(_make(), _DummyPlugin(10, 50))
        summary = BenchmarkSummary.model_validate(acc.to_result().create_message(api_type='openai'))
        self.assertEqual(summary.input_token_throughput, 10.0)
        self.assertEqual(summary.output_token_throughput, 50.0)


class TestPdMetrics(unittest.TestCase):

    def setUp(self):
        self.plugin = _DummyPlugin(10, 4)

    def _make_db(self, items):
        db = tempfile.mktemp(suffix='.db')
        con = sqlite3.connect(db)
        cur = con.cursor()
        create_result_table(cur)
        for item in items:
            insert_benchmark_data(cur, item)
        con.commit()
        con.close()
        return db

    def test_anthropic_stream_keeps_the_same_finish_reason_as_a_message(self) -> None:
        from evalscope.perf.utils.perf_models import response_details

        for reason, expected in [('max_tokens', 'length'), ('end_turn', 'end_turn'), ('tool_use', 'tool_use')]:
            message = {'type': 'message', 'stop_reason': reason}
            events = [
                {'type': 'content_block_delta', 'delta': {'type': 'text_delta', 'text': 'ok'}},
                {'type': 'message_delta', 'delta': {'stop_reason': reason}},
                {'type': 'message_stop'},
            ]
            self.assertEqual(response_details(message), {'finish_reason': expected})
            self.assertEqual(response_details(events), response_details(message))

    def test_request_details_survive_without_archived_response(self) -> None:
        from evalscope.perf.utils.report.perf_data import RunLoader

        sample = _make(completion_tokens=625)
        sample.response_messages = [
            {'choices': [{'finish_reason': 'length'}]},
            {'usage': {'completion_tokens_details': {'reasoning_tokens': 495, 'text_tokens': 129}}},
        ]
        with tempfile.TemporaryDirectory() as directory:
            with closing(sqlite3.connect(os.path.join(directory, 'benchmark_data.db'))) as db:
                create_result_table(db.cursor())
                insert_benchmark_data(db.cursor(), sample)
                insert_benchmark_data(db.cursor(), _make(success=False))
                db.execute('UPDATE result SET response_messages = NULL')
                db.commit()
            rows, total = RunLoader.query_requests(directory)
            self.assertEqual(total, 2)
            self.assertEqual((rows[0].finish_reason, rows[0].reasoning_tokens, rows[0].text_tokens), ('length', 495, 129))
            self.assertEqual(rows[0].completion_tokens, 625)
            self.assertIsNone(rows[1].reasoning_tokens)
            self.assertFalse(rows[1].success)

    def test_multi_interval_stream_summary_and_percentiles(self):
        acc = MetricsAccumulator(enable_pd_metrics=True)
        first = _make(itl=[0.30, 0.10, 0.20], completion_tokens=4)
        second = _make(itl=[0.50, 0.20, 0.40], completion_tokens=4)
        for data in (first, second):
            acc.update(data, self.plugin)

        result = acc.to_result()
        self.assertAlmostEqual(result.avg_steady_inter_token_latency, 0.225)
        self.assertAlmostEqual(result.avg_pd_handoff_latency, 0.4)
        self.assertAlmostEqual(result.avg_pd_handoff_overhead, 0.175)

        message = result.create_message(api_type='openai', enable_pd_metrics=True)
        self.assertEqual(message[Metrics.AVERAGE_STEADY_INTER_TOKEN_LATENCY], 225.0)
        self.assertEqual(message[Metrics.AVERAGE_PD_HANDOFF_LATENCY], 400.0)
        self.assertEqual(message[Metrics.AVERAGE_PD_HANDOFF_OVERHEAD], 175.0)

        db = self._make_db((first, second))
        try:
            rows = get_percentile_results(db, api_type='openai', enable_pd_metrics=True).to_list()
            p50 = next(row for row in rows if row['Percentiles'] == '50%')
            p99 = next(row for row in rows if row['Percentiles'] == '99%')
            self.assertEqual(p50[PercentileMetrics.STEADY_ITL], 200.0)
            self.assertEqual(p99[PercentileMetrics.STEADY_ITL], 400.0)
            self.assertEqual(p50[PercentileMetrics.PD_HANDOFF_LATENCY], 300.0)
            self.assertEqual(p99[PercentileMetrics.PD_HANDOFF_LATENCY], 500.0)
            self.assertEqual(p50[PercentileMetrics.PD_HANDOFF_OVERHEAD], 150.0)
            self.assertEqual(p99[PercentileMetrics.PD_HANDOFF_OVERHEAD], 200.0)
        finally:
            if os.path.exists(db):
                os.unlink(db)

    def test_single_interval_stream_only_has_handoff_latency(self):
        acc = MetricsAccumulator(enable_pd_metrics=True)
        data = _make(itl=[0.30], completion_tokens=2)
        acc.update(data, self.plugin)

        result = acc.to_result()
        self.assertEqual(result.avg_steady_inter_token_latency, -1)
        self.assertAlmostEqual(result.avg_pd_handoff_latency, 0.30)
        self.assertEqual(result.avg_pd_handoff_overhead, -1)

        message = result.create_message(api_type='openai', enable_pd_metrics=True)
        self.assertNotIn(Metrics.AVERAGE_STEADY_INTER_TOKEN_LATENCY, message)
        self.assertEqual(message[Metrics.AVERAGE_PD_HANDOFF_LATENCY], 300.0)
        self.assertNotIn(Metrics.AVERAGE_PD_HANDOFF_OVERHEAD, message)

        db = self._make_db((data,))
        try:
            p50 = next(
                row for row in get_percentile_results(db, api_type='openai', enable_pd_metrics=True).to_list()
                if row['Percentiles'] == '50%'
            )
            self.assertNotIn(PercentileMetrics.STEADY_ITL, p50)
            self.assertEqual(p50[PercentileMetrics.PD_HANDOFF_LATENCY], 300.0)
            self.assertNotIn(PercentileMetrics.PD_HANDOFF_OVERHEAD, p50)
        finally:
            if os.path.exists(db):
                os.unlink(db)

    def test_non_stream_or_empty_interval_requests_have_no_pd_metrics(self):
        acc = MetricsAccumulator(enable_pd_metrics=True)
        data = _make(itl=[], is_stream=False, completion_tokens=4)
        acc.update(data, self.plugin)

        result = acc.to_result()
        self.assertEqual(result.avg_steady_inter_token_latency, -1)
        self.assertEqual(result.avg_pd_handoff_latency, -1)
        self.assertEqual(result.avg_pd_handoff_overhead, -1)

        message = result.create_message(api_type='openai', enable_pd_metrics=True)
        self.assertNotIn(Metrics.AVERAGE_STEADY_INTER_TOKEN_LATENCY, message)
        self.assertNotIn(Metrics.AVERAGE_PD_HANDOFF_LATENCY, message)
        self.assertNotIn(Metrics.AVERAGE_PD_HANDOFF_OVERHEAD, message)

    def test_disabled_mode_preserves_summary_and_percentile_contract(self):
        acc = MetricsAccumulator()
        data = _make(itl=[0.30, 0.10, 0.20], completion_tokens=4)
        acc.update(data, self.plugin)

        result = acc.to_result()
        message = result.create_message(api_type='openai')
        self.assertNotIn(Metrics.AVERAGE_STEADY_INTER_TOKEN_LATENCY, message)
        self.assertNotIn(Metrics.AVERAGE_PD_HANDOFF_LATENCY, message)
        self.assertNotIn(Metrics.AVERAGE_PD_HANDOFF_OVERHEAD, message)
        self.assertIsNone(data.pd_handoff_latency)
        self.assertIsNone(data.pd_handoff_overhead)

        db = self._make_db((data,))
        try:
            p50 = next(
                row for row in get_percentile_results(db, api_type='openai').to_list()
                if row['Percentiles'] == '50%'
            )
            self.assertNotIn(PercentileMetrics.STEADY_ITL, p50)
            self.assertNotIn(PercentileMetrics.PD_HANDOFF_LATENCY, p50)
            self.assertNotIn(PercentileMetrics.PD_HANDOFF_OVERHEAD, p50)
        finally:
            if os.path.exists(db):
                os.unlink(db)


class TestPercentileBucketing(unittest.TestCase):

    def setUp(self):
        self.db = tempfile.mktemp(suffix='.db')
        con = sqlite3.connect(self.db)
        cur = con.cursor()
        create_result_table(cur)
        # 4 stream (real TPOT) + 4 non-stream (TPOT 0, no ITL)
        for i in range(4):
            bd = _make(
                fcl=0.5, latency=2.0, tpot=0.03 * (i + 1), itl=[0.03] * 50,
                completion_tokens=51, prompt_tokens=10, is_stream=True,
            )
            insert_benchmark_data(cur, bd)
        for i in range(4):
            bd = _make(
                fcl=1.5, latency=1.5, tpot=0.0, itl=[], completion_tokens=51,
                prompt_tokens=10, is_stream=False,
            )
            insert_benchmark_data(cur, bd)
        con.commit()
        con.close()

    def tearDown(self):
        if os.path.exists(self.db):
            os.unlink(self.db)

    def test_stream_only_columns_no_zero_tpot(self):
        result = get_percentile_results(self.db, api_type='openai')
        rows = result.to_list()
        for p in ['1%', '50%', '75%', '99%']:
            row = next(r for r in rows if r['Percentiles'] == p)
            tpot = row['TPOT (ms)']
            self.assertNotEqual(tpot, 0.0, f'TPOT at {p} must not be 0 (non-stream excluded)')
            self.assertEqual(row['ITL (ms)'], 30.0, f'ITL at {p} must be 30ms (stream-only)')

    def test_min_row_reports_best_case_latency(self):
        # The 'min' row (P0) must be present and hold the smallest latency values
        # for TTFT/TPOT/ITL so best-case latency is readable alongside 'max'.
        result = get_percentile_results(self.db, api_type='openai')
        rows = result.to_list()
        labels = [r['Percentiles'] for r in rows]
        self.assertEqual(labels[0], 'min', "'min' must be the first percentile row")
        self.assertIn('max', labels)
        min_row = rows[0]
        # Stream TPOT values are 30/60/90/120ms -> min 30ms; TTFT fixed at 500ms; ITL 30ms.
        self.assertEqual(min_row['TPOT (ms)'], 30.0)
        self.assertEqual(min_row['TTFT (ms)'], 500.0)
        self.assertEqual(min_row['ITL (ms)'], 30.0)
        # min must not exceed the corresponding max for the same metric.
        max_row = next(r for r in rows if r['Percentiles'] == 'max')
        self.assertLessEqual(min_row['TPOT (ms)'], max_row['TPOT (ms)'])

    def test_decode_throughput_percentiles_skip_replies_without_decode(self):
        # A one-token reply has TPOT 0 and no decode speed; it used to enter the
        # Decode (tok/s) column as NaN, which sort() can't order.
        db = tempfile.mktemp(suffix='.db')
        con = sqlite3.connect(db)
        cur = con.cursor()
        create_result_table(cur)
        tpots = [0.02, 0.0, 0.01, 0.04, 0.03, 0.025]
        for tpot in tpots:
            bd = _make(tpot=tpot, completion_tokens=1 if tpot == 0.0 else 50, is_stream=True)
            insert_benchmark_data(cur, bd)
        con.commit()
        con.close()
        try:
            rows = get_percentile_results(db, api_type='openai').to_list()
            decode = {r['Percentiles']: r[PercentileMetrics.DECODE_THROUGHPUT] for r in rows}
            # Decode speeds of the five replies that have one: 25, 33.33, 40, 50 and 100 tok/s.
            self.assertEqual(decode['min'], 25.0)
            self.assertEqual(decode['50%'], 40.0)
            self.assertEqual(decode['max'], 100.0)
        finally:
            os.unlink(db)

    def test_tpot_percentiles_skip_replies_without_decode(self):
        # Same rows as Decode (tok/s): a one-token reply has no TPOT, not a TPOT of 0.
        db = tempfile.mktemp(suffix='.db')
        con = sqlite3.connect(db)
        cur = con.cursor()
        create_result_table(cur)
        for tpot in [0.02, 0.0, 0.01, 0.04, 0.03, 0.025]:
            bd = _make(tpot=tpot, completion_tokens=1 if tpot == 0.0 else 50, is_stream=True)
            insert_benchmark_data(cur, bd)
        con.commit()
        con.close()
        try:
            rows = get_percentile_results(db, api_type='openai').to_list()
            tpot = {r['Percentiles']: r['TPOT (ms)'] for r in rows}
            self.assertEqual(tpot['min'], 10.0)
            self.assertEqual(tpot['max'], 40.0)
        finally:
            os.unlink(db)

    def test_pure_non_stream_percentiles_fall_back_to_all_rows(self):
        # Pure non-stream run: no stream rows, so streaming metrics fall back to
        # all rows (backward compatible) instead of producing NaN.
        db = tempfile.mktemp(suffix='.db')
        con = sqlite3.connect(db)
        cur = con.cursor()
        create_result_table(cur)
        for _ in range(3):
            bd = _make(
                fcl=1.5, latency=1.5, tpot=0.0, itl=[], completion_tokens=51,
                prompt_tokens=10, is_stream=False,
            )
            insert_benchmark_data(cur, bd)
        con.commit()
        con.close()
        try:
            rows = get_percentile_results(db, api_type='openai').to_list()
            p50 = next(r for r in rows if r['Percentiles'] == '50%')
            self.assertEqual(p50['TTFT (ms)'], 1500.0)
            self.assertEqual(p50['TPOT (ms)'], 0.0)
        finally:
            if os.path.exists(db):
                os.unlink(db)


class TestUnavailableLatencyRoundTrip(unittest.TestCase):
    """A latency with no sample behind it must stay absent from the persisted summary."""

    def setUp(self):
        self.plugin = _DummyPlugin(10, 50)

    def test_all_failed_run_persists_neither_ttft_nor_itl(self) -> None:
        acc = MetricsAccumulator()
        for _ in range(3):
            acc.update(_make(success=False), self.plugin)
        message = acc.to_result().create_message(api_type='openai')

        self.assertNotIn(Metrics.AVERAGE_TIME_TO_FIRST_TOKEN, message)
        self.assertNotIn(Metrics.AVERAGE_INTER_TOKEN_LATENCY, message)

        summary = BenchmarkSummary.from_dict(message)
        self.assertNotIn(Metrics.AVERAGE_TIME_TO_FIRST_TOKEN, summary.to_dict())
        self.assertNotIn(Metrics.AVERAGE_INTER_TOKEN_LATENCY, summary.to_dict())
        self.assertIsNone(summary.measured_average('avg_ttft'))
        self.assertIsNone(summary.measured_average('avg_itl'))

    def test_measured_run_still_persists_ttft_and_itl(self) -> None:
        acc = MetricsAccumulator()
        acc.update(_make(), self.plugin)
        summary = BenchmarkSummary.from_dict(acc.to_result().create_message(api_type='openai'))

        self.assertEqual(summary.to_dict()[Metrics.AVERAGE_TIME_TO_FIRST_TOKEN], 300.0)
        self.assertEqual(summary.to_dict()[Metrics.AVERAGE_INTER_TOKEN_LATENCY], 20.0)


class TestSingleTurnCachedTokenSync(unittest.TestCase):
    """Cache-hit normalization for single-turn (open-loop / closed-loop) runs.

    Regression coverage for issue #1506: server-reported cached tokens land in
    ``real_cached_tokens`` but were never synced to ``cached_tokens``, so single-turn
    cache metrics stayed at 0.
    """

    def setUp(self):
        self.plugin = _DummyPlugin(152, 24)

    def test_finalize_syncs_real_cached_tokens(self):
        data = _make(prompt_tokens=152, completion_tokens=24, is_stream=False)
        data.real_cached_tokens = 128
        data.finalize(self.plugin)
        self.assertEqual(data.cached_tokens, 128)

    def test_finalize_does_not_overwrite_existing_cached_tokens(self):
        data = _make(prompt_tokens=152, completion_tokens=24, is_stream=False)
        data.real_cached_tokens = 128
        data.cached_tokens = 0
        data.finalize(self.plugin)
        self.assertEqual(data.cached_tokens, 0)

    def test_accumulator_reports_cached_percent_for_single_turn(self):
        acc = MetricsAccumulator()
        data = _make(prompt_tokens=152, completion_tokens=24, is_stream=False)
        data.real_cached_tokens = 128
        acc.update(data, self.plugin)
        result = acc.to_result()
        self.assertAlmostEqual(result.avg_cached_percent, 128 / 152 * 100.0)


class TestCachedTokensPersistence(unittest.TestCase):
    """cached_tokens must survive a finalize() → insert → DB round-trip."""

    def setUp(self):
        self.db = tempfile.mktemp(suffix='.db')
        self.con = sqlite3.connect(self.db)
        cur = self.con.cursor()
        create_result_table(cur)
        self.con.commit()
        self.plugin = _DummyPlugin(100, 50)

    def tearDown(self):
        self.con.close()
        os.unlink(self.db)

    def _round_trip(self, cached_tokens, prompt=100, completion=50):
        """finalize() a BenchmarkData, insert it, and read cached_tokens back."""
        data = _make(prompt_tokens=prompt, completion_tokens=completion, is_stream=True)
        data.real_cached_tokens = cached_tokens
        data.finalize(self.plugin)
        insert_benchmark_data(self.con.cursor(), data)
        self.con.commit()
        cur = self.con.cursor()
        cur.execute('SELECT cached_tokens FROM result')
        return cur.fetchone()[0]

    def test_positive_cached_tokens_round_trip(self):
        self.assertEqual(self._round_trip(80), 80)

    def test_zero_cached_tokens_round_trip(self):
        self.assertEqual(self._round_trip(0), 0)

    def test_none_cached_tokens_round_trip(self):
        """Unreported cache usage persists as NULL."""
        self.assertIsNone(self._round_trip(None))

    def test_failed_request_has_null_cached_tokens(self):
        """Failed requests don't insert token columns; cached_tokens is NULL."""
        data = _make(success=False)
        data.cached_tokens = 80
        data.real_cached_tokens = 80
        insert_benchmark_data(self.con.cursor(), data)
        self.con.commit()
        cur = self.con.cursor()
        cur.execute('SELECT cached_tokens FROM result')
        self.assertIsNone(cur.fetchone()[0])

    def test_get_percentile_results_does_not_crash(self):
        """get_percentile_results should work on a DB with cached_tokens rows."""
        self._round_trip(80)
        self._round_trip(50)
        result = get_percentile_results(self.db, api_type='openai')
        self.assertIsNotNone(result)


if __name__ == '__main__':
    unittest.main()

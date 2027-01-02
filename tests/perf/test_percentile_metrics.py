"""Unit tests for the nearest-rank percentile calculation in perf metrics.

``calculate_percentiles`` used ``int(n * p / 100)`` as the index, which biased
every percentile one rank high (n=100 -> p99 = max; n=2 -> p50 = larger value).
These tests pin the nearest-rank semantics: the p-th percentile is the value at
1-based rank ceil(p / 100 * n).
"""
import json
import math
import sqlite3
from contextlib import closing

import pytest

from evalscope.perf.utils.db_util import calculate_percentiles, create_result_table, get_percentile_results
from evalscope.perf.utils.perf_constants import PercentileMetrics


class TestCalculatePercentiles:

    def test_nearest_rank_on_one_hundred_values(self):
        # Previously returned {50: 50, 99: 99} (one rank too high).
        assert calculate_percentiles(list(range(100)), [50, 99]) == {50: 49, 99: 98}

    def test_median_of_two_values_is_the_smaller(self):
        # int(2 * 50 / 100) == 1 picked the larger value; nearest rank picks rank 1.
        assert calculate_percentiles([1.0, 2.0], [50]) == {50: 1.0}

    def test_single_value_all_percentiles(self):
        assert calculate_percentiles([7.0], [0, 1, 50, 99, 100]) == {0: 7.0, 1: 7.0, 50: 7.0, 99: 7.0, 100: 7.0}

    def test_percentile_zero_is_min(self):
        assert calculate_percentiles([3.0, 1.0, 2.0], [0]) == {0: 1.0}

    def test_percentile_negative_clamps_to_min(self):
        assert calculate_percentiles([3.0, 1.0, 2.0], [-10, 0]) == {-10: 1.0, 0: 1.0}

    def test_percentile_hundred_or_more_is_max(self):
        assert calculate_percentiles([3.0, 1.0, 2.0], [100, 150]) == {100: 3.0, 150: 3.0}

    def test_exact_integer_nearest_rank_on_large_exact_multiples(self):
        # Exact integer rank avoids float multiplication drift on exact multiples of 100.
        n = 1000
        data = [float(i) for i in range(n)]
        percentiles = [0, 1, 5, 7, 10, 14, 25, 28, 50, 55, 56, 57, 58, 75, 90, 95, 99, 100]
        result = calculate_percentiles(data, percentiles)
        for p in percentiles:
            expected_idx = 0 if p <= 0 else (n - 1 if p >= 100 else (n * p + 99) // 100 - 1)
            assert result[p] == float(expected_idx)

    def test_sub_ten_millisecond_latencies_keep_their_value(self):
        # Latency is reported in seconds; two decimals turned 4 ms into 0.0.
        assert calculate_percentiles([0.004, 0.012, 0.031, 0.044], [0, 50, 99]) == {0: 0.004, 50: 0.012, 99: 0.044}

    def test_empty_data_returns_nan(self):
        result = calculate_percentiles([], [0, 50, 100])
        assert all(math.isnan(v) for v in result.values())

    def test_missing_value_returns_nan(self):
        result = calculate_percentiles([None], [0, 50, 100])
        assert all(math.isnan(v) for v in result.values())

    def test_input_list_is_not_mutated(self):
        data = [9.0, 1.0, 5.0]
        assert calculate_percentiles(data, [50]) == {50: 5.0}
        assert data == [9.0, 1.0, 5.0]

    def test_small_sample_nearest_rank_boundaries(self):
        # n=3: p1 -> ceil(0.03)=1 -> idx 0; p50 -> ceil(1.5)=2 -> idx 1; p99 -> ceil(2.97)=3 -> idx 2.
        assert calculate_percentiles([10.0, 20.0, 30.0], [1, 50, 99]) == {1: 10.0, 50: 20.0, 99: 30.0}

    @pytest.mark.parametrize('n', [1, 2, 3, 7, 10, 100, 257, 1000])
    def test_percentiles_never_exceed_max_or_fall_below_min(self, n):
        data = list(range(n))
        result = calculate_percentiles(data, [1, 5, 25, 50, 75, 95, 99])
        assert all(0 <= v <= n - 1 for v in result.values())


def _create_perf_db(path, rows):
    with closing(sqlite3.connect(str(path))) as con:
        create_result_table(con)
        placeholders = ', '.join('?' for _ in range(19))
        con.executemany(f'INSERT INTO result VALUES ({placeholders})', rows)
        con.commit()


def _make_row(
    *,
    latency: float,
    ttft,
    tpot: float,
    prompt_tokens: int,
    completion_tokens: int,
    itl: list,
    is_stream: int = 1,
):
    return (
        '{}',
        1000.0,
        json.dumps(itl),
        1,
        '',
        1000.0 + latency,
        latency,
        ttft,
        prompt_tokens,
        completion_tokens,
        0.0,
        tpot,
        'req-1',
        is_stream,
        0,
        'stop',
        0,
        completion_tokens,
        'openai',
    )


class TestGetPercentileResults:

    def test_empty_db_returns_nan_columns_without_ttft(self, tmp_path):
        db = tmp_path / 'empty.db'
        _create_perf_db(db, [])

        res = get_percentile_results(str(db), api_type='openai', enable_pd_metrics=False)
        cols = res.to_columns()
        assert PercentileMetrics.TTFT not in cols
        assert PercentileMetrics.STEADY_ITL not in cols
        assert PercentileMetrics.PD_HANDOFF_LATENCY not in cols
        assert all(math.isnan(v) for v in cols[PercentileMetrics.LATENCY])

    def test_pure_non_stream_retains_zero_tpot_and_nan_decode_tps(self, tmp_path):
        db = tmp_path / 'non_stream.db'
        _create_perf_db(
            db,
            [
                _make_row(latency=0.4, ttft=None, tpot=0.0, prompt_tokens=100, completion_tokens=50, itl=[], is_stream=0),
                _make_row(latency=0.8, ttft=0.2, tpot=0.5, prompt_tokens=200, completion_tokens=100, itl=[], is_stream=0),
            ],
        )

        res = get_percentile_results(str(db), api_type='openai', enable_pd_metrics=False)
        cols = res.to_columns()
        # Pure non-stream falls back to all rows: TTFT picks the single non-null value, TPOT keeps 0.0.
        assert cols[PercentileMetrics.TTFT] == [200.0] * 11
        assert cols[PercentileMetrics.TPOT][0] == 0.0
        assert cols[PercentileMetrics.TPOT][-1] == 500.0
        # Only tpot > 0 contributes to decode_throughput -> 1/0.5 = 2.0 tok/s.
        assert cols[PercentileMetrics.DECODE_THROUGHPUT] == [2.0] * 11

    def test_mixed_stream_and_non_stream_uses_only_observed_stream_rows(self, tmp_path):
        db = tmp_path / 'mixed.db'
        _create_perf_db(
            db,
            [
                # Non-stream row with low latency/ttft should NOT pollute stream TTFT/TPOT/decode TPS.
                _make_row(latency=0.1, ttft=0.01, tpot=0.01, prompt_tokens=10, completion_tokens=20, itl=[], is_stream=0),
                # Stream row with unobserved first chunk should be excluded from stream timings.
                _make_row(latency=0.3, ttft=None, tpot=0.02, prompt_tokens=20, completion_tokens=20, itl=[], is_stream=1),
                # Valid stream rows
                _make_row(latency=0.6, ttft=0.1, tpot=0.0, prompt_tokens=30, completion_tokens=1, itl=[0.1], is_stream=1),
                _make_row(latency=1.0, ttft=0.2, tpot=0.4, prompt_tokens=40, completion_tokens=3, itl=[0.2, 0.3, 0.5], is_stream=1),
            ],
        )

        res = get_percentile_results(str(db), api_type='openai', enable_pd_metrics=True)
        cols = res.to_columns()
        # Only the two observed stream rows (0.1s, 0.2s) enter TTFT -> [100ms, 200ms]
        assert cols[PercentileMetrics.TTFT][0] == 100.0
        assert cols[PercentileMetrics.TTFT][-1] == 200.0
        # One-token stream row has tpot=0 so only tpot=0.4 enters stream TPOT & decode TPS
        assert cols[PercentileMetrics.TPOT] == [400.0] * 11
        assert cols[PercentileMetrics.DECODE_THROUGHPUT] == [2.5] * 11
        # Latency covers all 4 rows (0.1, 0.3, 0.6, 1.0)
        assert cols[PercentileMetrics.LATENCY][0] == 0.1
        assert cols[PercentileMetrics.LATENCY][-1] == 1.0
        # PD metrics: ITL=[0.1, 0.2, 0.3, 0.5]s, steady=[0.3, 0.5]s, handoff=[0.1, 0.2]s, overhead=[max(0, 0.2-0.4)]=[0.0]s
        assert cols[PercentileMetrics.PD_HANDOFF_LATENCY][0] == 100.0
        assert cols[PercentileMetrics.PD_HANDOFF_LATENCY][-1] == 200.0
        assert cols[PercentileMetrics.STEADY_ITL][0] == 300.0
        assert cols[PercentileMetrics.STEADY_ITL][-1] == 500.0
        assert cols[PercentileMetrics.PD_HANDOFF_OVERHEAD] == [0.0] * 11
        assert cols[PercentileMetrics.ITL][0] == 100.0
        assert cols[PercentileMetrics.ITL][-1] == 500.0

    def test_pd_metrics_omits_steady_and_overhead_when_all_rows_single_chunk(self, tmp_path):
        db = tmp_path / 'single_chunk.db'
        _create_perf_db(
            db,
            [
                _make_row(latency=0.2, ttft=0.2, tpot=0.0, prompt_tokens=10, completion_tokens=1, itl=[0.2], is_stream=1),
                _make_row(latency=0.5, ttft=0.5, tpot=0.0, prompt_tokens=10, completion_tokens=1, itl=[0.5], is_stream=1),
            ],
        )

        res = get_percentile_results(str(db), api_type='openai', enable_pd_metrics=True)
        cols = res.to_columns()
        assert PercentileMetrics.STEADY_ITL not in cols
        assert PercentileMetrics.PD_HANDOFF_OVERHEAD not in cols
        assert cols[PercentileMetrics.PD_HANDOFF_LATENCY] == [200.0, 200.0, 200.0, 200.0, 200.0, 200.0, 500.0, 500.0, 500.0, 500.0, 500.0]
        assert cols[PercentileMetrics.ITL][0] == 200.0
        assert cols[PercentileMetrics.ITL][-1] == 500.0

    def test_large_partition_path_matches_sorted_reference(self, tmp_path):
        db = tmp_path / 'large.db'
        n_rows = 300
        rows = [
            _make_row(
                latency=0.5 + i * 0.001,
                ttft=0.05 + (i % 50) * 0.001,
                tpot=0.01 + (i % 20) * 0.001,
                prompt_tokens=100 + i,
                completion_tokens=10 + (i % 100),
                itl=[0.02 + (i % 10) * 0.001, 0.01 + ((i + 3) % 10) * 0.001, 0.03],
                is_stream=1,
            )
            for i in range(n_rows)
        ]
        _create_perf_db(db, rows)

        res = get_percentile_results(str(db), api_type='openai', enable_pd_metrics=True)
        cols = res.to_columns()
        # p0 = min, p100 = max; for n=300, p50 -> rank ceil(150)=150 -> idx 149
        lat_sorted = sorted(0.5 + i * 0.001 for i in range(n_rows))
        assert cols[PercentileMetrics.LATENCY][0] == round(lat_sorted[0], 4)
        assert cols[PercentileMetrics.LATENCY][5] == round(lat_sorted[149], 4)  # 50%
        assert cols[PercentileMetrics.LATENCY][-1] == round(lat_sorted[-1], 4)

    def test_embedding_rerank_metrics(self, tmp_path):
        db = tmp_path / 'emb.db'
        _create_perf_db(
            db,
            [
                _make_row(latency=0.1, ttft=None, tpot=0.0, prompt_tokens=100, completion_tokens=0, itl=[], is_stream=0),
                _make_row(latency=0.2, ttft=None, tpot=0.0, prompt_tokens=400, completion_tokens=0, itl=[], is_stream=0),
            ],
        )

        res = get_percentile_results(str(db), api_type='openai_embedding', enable_pd_metrics=False)
        cols = res.to_columns()
        assert set(cols.keys()) == {
            PercentileMetrics.PERCENTILES,
            PercentileMetrics.LATENCY,
            PercentileMetrics.INPUT_TOKENS,
            PercentileMetrics.INPUT_THROUGHPUT,
        }
        assert cols[PercentileMetrics.LATENCY][0] == 0.1
        assert cols[PercentileMetrics.LATENCY][-1] == 0.2
        assert cols[PercentileMetrics.INPUT_THROUGHPUT][0] == 1000.0
        assert cols[PercentileMetrics.INPUT_THROUGHPUT][-1] == 2000.0

"""Unit and numerical-equivalence tests for PerfCollector."""
import math

import numpy as np
import pandas as pd
import pytest

from evalscope.api.messages.perf_metrics import PerformanceMetrics
from evalscope.evaluator.perf_collector import PerfCollector


def _pandas_reference_summary(records):
    """Reference implementation using pandas Series.describe()."""
    percentiles = [0.25, 0.5, 0.75, 0.9, 0.99]
    keys = ['mean', 'std', 'min', '25%', '50%', '75%', '90%', '99%', 'max']

    def stats(vals):
        desc = pd.Series(vals, dtype=float).describe(percentiles=percentiles)
        out = {}
        for k in keys:
            v = float(desc[k])
            out[k] = None if math.isnan(v) else round(v, 6)
        return out

    samples = [r.perf for r in records]
    latencies = pd.Series([s.latency for s in samples], dtype=float)
    ttfts_raw = [s.ttft for s in samples if s.ttft is not None]
    tpots_raw = [s.tpot for s in samples if s.tpot is not None]
    input_tokens = pd.Series([s.input_tokens for s in samples], dtype=float)
    output_tokens = pd.Series([s.output_tokens for s in samples], dtype=float)
    total_tokens = input_tokens + output_tokens

    avg_latency = float(latencies.mean())
    avg_output = float(output_tokens.mean())
    return {
        'n_samples': len(samples),
        'latency': stats(latencies),
        'throughput': {
            'avg_output_tps': round(avg_output / avg_latency, 2) if avg_latency > 0 else 0.0,
            'avg_req_ps': round(1.0 / avg_latency, 4) if avg_latency > 0 else 0.0,
        },
        'usage': {
            'input_tokens': stats(input_tokens),
            'output_tokens': stats(output_tokens),
            'total_tokens': stats(total_tokens),
            'total_input_tokens': int(input_tokens.sum()),
            'total_output_tokens': int(output_tokens.sum()),
            'total_tokens_count': int(total_tokens.sum()),
        },
        'ttft': stats(ttfts_raw) if ttfts_raw else None,
        'tpot': stats(tpots_raw) if tpots_raw else None,
    }


def _assert_summary_matches_reference(actual, expected):
    assert actual.n_samples == expected['n_samples']
    assert actual.throughput == expected['throughput']
    assert actual.ttft == expected['ttft']
    assert actual.tpot == expected['tpot']
    for k in ('total_input_tokens', 'total_output_tokens', 'total_tokens_count'):
        assert actual.usage[k] == expected['usage'][k]
    for section in ('input_tokens', 'output_tokens', 'total_tokens'):
        for stat_k, ref_v in expected['usage'][section].items():
            act_v = actual.usage[section][stat_k]
            if ref_v is None:
                assert act_v is None
            else:
                assert act_v == pytest.approx(ref_v, abs=1e-6)
    for stat_k, ref_v in expected['latency'].items():
        act_v = actual.latency[stat_k]
        if ref_v is None:
            assert act_v is None
        else:
            assert act_v == pytest.approx(ref_v, abs=1e-6)


class TestPerfCollector:

    def test_empty_collector_returns_none(self):
        collector = PerfCollector()
        assert collector.get_summary() is None
        assert collector.get_perf_dict() == {}
        assert collector.get_per_sample_records() == []

    def test_single_sample_non_stream_and_stream(self):
        collector = PerfCollector()
        collector.record(PerformanceMetrics(latency=0.5, input_tokens=100, output_tokens=20), sample_index='s0')
        summary = collector.get_summary()
        assert summary is not None
        assert summary.n_samples == 1
        assert summary.ttft is None
        assert summary.tpot is None
        assert summary.latency['std'] is None
        assert summary.latency['mean'] == 0.5
        assert summary.latency['50%'] == 0.5
        assert summary.usage['total_input_tokens'] == 100
        assert summary.usage['total_output_tokens'] == 20
        assert summary.usage['total_tokens_count'] == 120

        records = collector.get_per_sample_records()
        assert records == [
            {
                'sample_index': 's0',
                'turn_index': None,
                'latency': 0.5,
                'input_tokens': 100,
                'output_tokens': 20,
            }
        ]

    @pytest.mark.parametrize('n', [2, 17, 255, 256, 500, 1025])
    def test_exact_equivalence_with_pandas_describe(self, n):
        rng = np.random.default_rng(1234 + n)
        collector = PerfCollector()
        for i in range(n):
            ttft = float(rng.exponential(0.05))
            lat = ttft + float(rng.exponential(0.4))
            in_tok = int(rng.integers(32, 4096))
            out_tok = int(rng.integers(1, 512))
            collector.record(
                PerformanceMetrics(latency=lat, ttft=ttft, input_tokens=in_tok, output_tokens=out_tok),
                sample_index=i,
                turn_index=0,
            )

        actual = collector.get_summary()
        expected = _pandas_reference_summary(collector._get_records())
        _assert_summary_matches_reference(actual, expected)

        per_sample = collector.get_per_sample_records()
        assert len(per_sample) == n
        for rec, rec_obj in zip(per_sample, collector._get_records()):
            assert rec['latency'] == rec_obj.perf.latency
            assert rec['ttft'] == rec_obj.perf.ttft
            if rec_obj.perf.tpot is None:
                assert 'tpot' not in rec
            else:
                assert rec['tpot'] == rec_obj.perf.tpot

    def test_mixed_none_ttft_and_edge_tpot_cases(self):
        collector = PerfCollector()
        samples = [
            # Non-streaming (ttft=None)
            PerformanceMetrics(latency=0.5, ttft=None, input_tokens=100, output_tokens=50),
            # Single output token (ttft present, tpot=None)
            PerformanceMetrics(latency=0.2, ttft=0.2, input_tokens=100, output_tokens=1),
            # Negative decode time (lat < ttft -> tpot=None)
            PerformanceMetrics(latency=0.1, ttft=0.3, input_tokens=100, output_tokens=10),
            # Zero decode time (lat == ttft -> tpot=0.0)
            PerformanceMetrics(latency=0.3, ttft=0.3, input_tokens=100, output_tokens=10),
            # Normal streaming sample
            PerformanceMetrics(latency=0.8, ttft=0.2, input_tokens=200, output_tokens=61),
        ]
        for idx, s in enumerate(samples):
            collector.record(s, sample_index=idx, turn_index=idx % 2)

        actual = collector.get_summary()
        expected = _pandas_reference_summary(collector._get_records())
        _assert_summary_matches_reference(actual, expected)

        per_sample = collector.get_per_sample_records()
        assert 'ttft' not in per_sample[0] and 'tpot' not in per_sample[0]
        assert per_sample[1]['ttft'] == 0.2 and 'tpot' not in per_sample[1]
        assert per_sample[2]['ttft'] == 0.3 and 'tpot' not in per_sample[2]
        assert per_sample[3]['tpot'] == 0.0
        assert per_sample[4]['tpot'] == pytest.approx(0.6 / 60)

    def test_large_token_counts_fallback_beyond_histogram_range(self):
        collector = PerfCollector()
        for i in range(300):
            collector.record(
                PerformanceMetrics(latency=0.1 + i * 0.001, input_tokens=200_000 + i * 10, output_tokens=50 + i),
                sample_index=i,
            )
        actual = collector.get_summary()
        expected = _pandas_reference_summary(collector._get_records())
        _assert_summary_matches_reference(actual, expected)

    def test_nan_latency_and_zero_latency_throughput(self):
        collector = PerfCollector()
        collector.record(PerformanceMetrics(latency=0.0, input_tokens=10, output_tokens=5), sample_index=0)
        collector.record(PerformanceMetrics(latency=float('nan'), input_tokens=20, output_tokens=10), sample_index=1)
        summary = collector.get_summary()
        assert summary is not None
        assert summary.throughput == {'avg_output_tps': 0.0, 'avg_req_ps': 0.0}
        assert summary.latency['mean'] == 0.0
        assert summary.latency['std'] is None

# Copyright (c) Alibaba, Inc. and its affiliates.
"""Unit tests for SLA metric units.

A threshold either carries its own unit or is read in the unit the perf reports use, so it can be
copied off a report without conversion.
"""
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evalscope.perf.arguments import Arguments
from evalscope.perf.sla.sla_run import SLA_METRIC_FIELDS, SLAAutoTuner, check_sla, get_metric_values, parse_sla_params
from evalscope.perf.utils.perf_constants import Metrics, PercentileMetrics


def _results(ttft_ms: float, tpot_ms: float, latency_s: float = 2.0) -> dict:
    """Benchmark results in the units the perf contract reports them in."""
    return {
        'metrics': {
            Metrics.TOTAL_REQUESTS: 10,
            Metrics.SUCCEED_REQUESTS: 10,
            Metrics.FAILED_REQUESTS: 0,
            Metrics.AVERAGE_LATENCY: latency_s,
            Metrics.AVERAGE_TIME_TO_FIRST_TOKEN: ttft_ms,
            Metrics.AVERAGE_TIME_PER_OUTPUT_TOKEN: tpot_ms,
        },
        'percentiles': {
            PercentileMetrics.PERCENTILES: ['50%', '90%', '95%', '99%'],
            PercentileMetrics.LATENCY: [latency_s] * 4,
            PercentileMetrics.TTFT: [ttft_ms] * 4,
            PercentileMetrics.TPOT: [tpot_ms] * 4,
        },
    }


class TestSLAMetricUnits(unittest.TestCase):

    def test_values_keep_their_reported_units(self):
        values = get_metric_values(_results(ttft_ms=40.0, tpot_ms=20.0))

        for key in ('avg_ttft', 'p50_ttft', 'p90_ttft', 'p99_ttft'):
            self.assertAlmostEqual(values[key], 40.0)
        for key in ('avg_tpot', 'p50_tpot', 'p90_tpot', 'p99_tpot'):
            self.assertAlmostEqual(values[key], 20.0)
        self.assertAlmostEqual(values['p99_latency'], 2.0)

    def test_unit_suffix_is_converted_to_the_metric_unit(self):
        self.assertAlmostEqual(parse_sla_params('[{"avg_ttft": "<=2s"}]')[0]['avg_ttft'].target, 2000.0)
        self.assertAlmostEqual(parse_sla_params('[{"avg_latency": "<=500ms"}]')[0]['avg_latency'].target, 0.5)
        self.assertEqual(str(parse_sla_params('[{"avg_ttft": "<=2s"}]')[0]['avg_ttft']), '<= 2000 ms')

    def test_equivalent_time_units_give_the_same_boundary_decision(self) -> None:
        results = _results(ttft_ms=1001.0, tpot_ms=20.0, latency_s=0.35)
        for metric, threshold, expected in (
            ('avg_latency', '<350ms', False),
            ('avg_latency', '<0.35s', False),
            ('avg_ttft', '<=1.001s', True),
            ('avg_ttft', '<=1001ms', True),
        ):
            with self.subTest(metric=metric, threshold=threshold):
                self.assertEqual(check_sla(results, parse_sla_params([{metric: threshold}])), expected)

    def test_bare_number_is_read_in_the_reported_unit(self):
        results = _results(ttft_ms=40.0, tpot_ms=20.0)

        self.assertTrue(check_sla(results, parse_sla_params('[{"avg_ttft": "<=50"}]')))
        self.assertFalse(check_sla(results, parse_sla_params('[{"avg_ttft": "<=30"}]')))
        self.assertTrue(check_sla(results, parse_sla_params('[{"p99_latency": "<=2"}]')))

    def test_documented_thresholds(self):
        results = _results(ttft_ms=40.0, tpot_ms=20.0)

        self.assertTrue(check_sla(results, parse_sla_params('[{"avg_ttft": "<=2s", "avg_tpot": "<=50ms"}]')))
        self.assertTrue(check_sla(results, parse_sla_params('[{"p99_ttft": "<50ms"}]')))
        self.assertFalse(check_sla(results, parse_sla_params('[{"p99_ttft": "<10ms"}]')))

    def test_auto_tuner_requires_explicit_seconds(self):
        def run_stub(_args: Arguments, _output_path: str) -> dict:
            return {'run': _results(ttft_ms=40.0, tpot_ms=20.0)}

        cases = (
            ([{'avg_ttft': '<=2', 'avg_tpot': '<=0.05'}], None),
            ([{'avg_ttft': '<=2s', 'avg_tpot': '<=50ms'}], 8),
        )
        for sla_params, expected in cases:
            with self.subTest(sla_params=sla_params), TemporaryDirectory() as output_dir:
                args = Arguments(
                    model='mock',
                    outputs_dir=output_dir,
                    sla_auto_tune=True,
                    sla_params=sla_params,
                    parallel=1,
                    sla_upper_bound=8,
                    sla_num_runs=1,
                )
                tuner = SLAAutoTuner(args, run_stub)
                tuner.tune()

                self.assertEqual(tuner.selections[0].selected_value, expected)

    def test_unit_of_another_dimension_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_sla_params('[{"rps": ">=5ms"}]')

    def test_check_log_preserves_comparison_precision(self):
        results = _results(ttft_ms=40.0, tpot_ms=40.004)
        criteria = parse_sla_params('[{"avg_tpot": "<=40.003ms"}]')

        with patch('evalscope.perf.sla.sla_run.logger.info') as log_info:
            self.assertFalse(check_sla(results, criteria))

        self.assertIn(
            'avg_tpot = 40.004 ms | Expect <= 40.003 ms | FAILED',
            log_info.call_args_list[0].args[0],
        )

    def test_nonfinite_threshold_is_rejected(self):
        for value in ('<=1e309ms', '<=1e308s'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_sla_params([{'avg_tpot': value}])

    def test_unknown_metric_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_sla_params('[{"avg_ttf": "<=2s"}]')

    def test_metric_names_cover_the_compared_values(self):
        self.assertEqual(set(SLA_METRIC_FIELDS) - {'rps', 'tps'}, set(get_metric_values(_results(1.0, 1.0))))


if __name__ == '__main__':
    unittest.main()


class TestSLAP95Metrics(unittest.TestCase):
    """P95 latency/ttft/tpot are available as SLA criteria."""

    def test_p95_metrics_are_in_field_map(self):
        for name in ('p95_latency', 'p95_ttft', 'p95_tpot'):
            self.assertIn(name, SLA_METRIC_FIELDS)

    def test_p95_values_are_extracted_from_percentiles(self):
        values = get_metric_values(_results(ttft_ms=40.0, tpot_ms=20.0))
        self.assertAlmostEqual(values['p95_ttft'], 40.0)
        self.assertAlmostEqual(values['p95_tpot'], 20.0)
        self.assertAlmostEqual(values['p95_latency'], 2.0)

    def test_p95_ttft_passes_and_fails_correctly(self):
        results = _results(40.0, 20.0)
        self.assertTrue(check_sla(results, parse_sla_params('[{"p95_ttft": "<=50ms"}]')))
        self.assertFalse(check_sla(results, parse_sla_params('[{"p95_ttft": "<=30ms"}]')))

    def test_p95_latency_with_seconds_suffix(self):
        results = _results(40.0, 20.0, 2.0)
        self.assertTrue(check_sla(results, parse_sla_params('[{"p95_latency": "<=2s"}]')))
        self.assertFalse(check_sla(results, parse_sla_params('[{"p95_latency": "<=1s"}]')))


class TestSLASuccessRateCriterion(unittest.TestCase):
    """success_rate can be used as a configurable SLA threshold."""

    def _results(self, total, succeed):
        return {
            'metrics': {
                Metrics.TOTAL_REQUESTS: total,
                Metrics.SUCCEED_REQUESTS: succeed,
                Metrics.FAILED_REQUESTS: total - succeed,
            },
            'percentiles': {},
        }

    def test_success_rate_is_in_field_map(self):
        self.assertIn('success_rate', SLA_METRIC_FIELDS)

    def test_success_rate_with_percent_suffix(self):
        criterion = parse_sla_params('[{"success_rate": ">=95%"}]')[0]['success_rate']
        self.assertAlmostEqual(criterion.target, 95.0)
        self.assertEqual(criterion.display, '95%')

    def test_success_rate_without_percent_suffix(self):
        criterion = parse_sla_params('[{"success_rate": ">=95"}]')[0]['success_rate']
        self.assertAlmostEqual(criterion.target, 95.0)

    def test_default_100_percent_gate_still_applies(self):
        """Without a success_rate criterion, the 100% gate is enforced."""
        self.assertFalse(check_sla(self._results(100, 98), []))

    def test_configurable_threshold_passes(self):
        """98% success passes when threshold is >=95%."""
        results = self._results(100, 98)
        self.assertTrue(check_sla(results, parse_sla_params('[{"success_rate": ">=95%"}]')))

    def test_configurable_threshold_fails(self):
        """90% success fails when threshold is >=95%."""
        results = self._results(100, 90)
        self.assertFalse(check_sla(results, parse_sla_params('[{"success_rate": ">=95%"}]')))

    def test_success_rate_combined_with_p95(self):
        """success_rate and p95_ttft can be used together."""
        results = {
            'metrics': {
                Metrics.TOTAL_REQUESTS: 100,
                Metrics.SUCCEED_REQUESTS: 98,
                Metrics.FAILED_REQUESTS: 2,
                Metrics.AVERAGE_TIME_TO_FIRST_TOKEN: 40.0,
            },
            'percentiles': {
                PercentileMetrics.PERCENTILES: ['95%'],
                PercentileMetrics.TTFT: [40.0],
            },
        }
        self.assertTrue(check_sla(results, parse_sla_params('[{"success_rate": ">=95%", "p95_ttft": "<=50ms"}]')))
        self.assertFalse(check_sla(results, parse_sla_params('[{"success_rate": ">=99%", "p95_ttft": "<=50ms"}]')))


class TestSLASuccessRateFloatCounts(unittest.TestCase):
    """success_rate must work when request counts are floats from average_results."""

    def test_success_rate_with_float_counts(self):
        """average_results returns float counts (e.g. 8.0); success_rate must still work."""
        results = {
            'metrics': {
                Metrics.TOTAL_REQUESTS: 10.0,
                Metrics.SUCCEED_REQUESTS: 9.0,
                Metrics.FAILED_REQUESTS: 1.0,
            },
            'percentiles': {},
        }
        values = get_metric_values(results)
        self.assertIn('success_rate', values)
        self.assertAlmostEqual(values['success_rate'], 90.0)

    def test_success_rate_with_averaged_results(self):
        """Simulate average_results across multiple runs with float counts."""
        from evalscope.perf.utils.db_util import average_results
        runs = [
            {'metrics': {Metrics.TOTAL_REQUESTS: 10, Metrics.SUCCEED_REQUESTS: 10, Metrics.FAILED_REQUESTS: 0}, 'percentiles': {}},
            {'metrics': {Metrics.TOTAL_REQUESTS: 10, Metrics.SUCCEED_REQUESTS: 9, Metrics.FAILED_REQUESTS: 1}, 'percentiles': {}},
            {'metrics': {Metrics.TOTAL_REQUESTS: 10, Metrics.SUCCEED_REQUESTS: 10, Metrics.FAILED_REQUESTS: 0}, 'percentiles': {}},
        ]
        averaged = average_results(runs)
        values = get_metric_values(averaged)
        self.assertIn('success_rate', values)
        # (10+9+10) / (10+10+10) = 29/30 = 96.67%
        self.assertAlmostEqual(values['success_rate'], 96.667, places=1)

    def test_check_sla_with_averaged_float_counts(self):
        """check_sla with success_rate criterion and float counts from averaging."""
        from evalscope.perf.utils.db_util import average_results
        runs = [
            {'metrics': {Metrics.TOTAL_REQUESTS: 10, Metrics.SUCCEED_REQUESTS: 10, Metrics.FAILED_REQUESTS: 0}, 'percentiles': {}},
            {'metrics': {Metrics.TOTAL_REQUESTS: 10, Metrics.SUCCEED_REQUESTS: 9, Metrics.FAILED_REQUESTS: 1}, 'percentiles': {}},
            {'metrics': {Metrics.TOTAL_REQUESTS: 10, Metrics.SUCCEED_REQUESTS: 10, Metrics.FAILED_REQUESTS: 0}, 'percentiles': {}},
        ]
        averaged = average_results(runs)
        # 96.67% should pass >=95%
        self.assertTrue(check_sla(averaged, parse_sla_params('[{"success_rate": ">=95%"}]')))
        # 96.67% should fail >=99%
        self.assertFalse(check_sla(averaged, parse_sla_params('[{"success_rate": ">=99%"}]')))


class TestSLAPerGroupGate(unittest.TestCase):
    """100% success gate is enforced per group, not globally."""

    def _results(self, total, succeed, ttft=40.0):
        return {
            'metrics': {
                Metrics.TOTAL_REQUESTS: total,
                Metrics.SUCCEED_REQUESTS: succeed,
                Metrics.FAILED_REQUESTS: total - succeed,
                Metrics.AVERAGE_TIME_TO_FIRST_TOKEN: ttft,
            },
            'percentiles': {
                PercentileMetrics.PERCENTILES: ['95%'],
                PercentileMetrics.TTFT: [ttft],
            },
        }

    def test_or_group_without_success_rate_still_enforces_100_gate(self):
        """p95_ttft group should fail when success < 100%, even if another group has success_rate."""
        results = self._results(100, 50)  # 50% success
        # Group 1: p95_ttft (no success_rate) — should fail 100% gate
        # Group 2: success_rate >= 95% — should fail (50% < 95%)
        # OR: both fail → overall FAIL
        self.assertFalse(check_sla(results, parse_sla_params('[{"p95_ttft": "<=500ms"}, {"success_rate": ">=95%"}]')))

    def test_or_group_with_success_rate_can_pass_independently(self):
        """If success_rate group passes, it should pass even when p95 group fails 100% gate."""
        results = self._results(100, 98)  # 98% success
        # Group 1: p95_ttft <= 500ms — 100% gate fails (98/100)
        # Group 2: success_rate >= 95% — passes (98% >= 95%)
        # OR: group 2 passes → overall PASS
        self.assertTrue(check_sla(results, parse_sla_params('[{"p95_ttft": "<=500ms"}, {"success_rate": ">=95%"}]')))

    def test_and_group_with_success_rate_passes_with_non_100_success(self):
        """Same group (AND): success_rate + p95_ttft both pass with 98% success."""
        results = self._results(100, 98)
        self.assertTrue(check_sla(results, parse_sla_params('[{"p95_ttft": "<=500ms", "success_rate": ">=95%"}]')))

    def test_and_group_with_success_rate_fails_when_p95_fails(self):
        """Same group (AND): success_rate passes but p95 fails → group fails."""
        results = self._results(100, 98, ttft=600.0)  # p95_ttft=600ms > 500ms
        self.assertFalse(check_sla(results, parse_sla_params('[{"p95_ttft": "<=500ms", "success_rate": ">=95%"}]')))


class TestSLAOrGroupOrder(unittest.TestCase):
    """OR group evaluation must be order-independent."""

    def _results(self, total=100, succeed=98):
        return {
            'metrics': {
                Metrics.TOTAL_REQUESTS: total,
                Metrics.SUCCEED_REQUESTS: succeed,
                Metrics.FAILED_REQUESTS: total - succeed,
                Metrics.AVERAGE_TIME_TO_FIRST_TOKEN: 40.0,
            },
            'percentiles': {
                PercentileMetrics.PERCENTILES: ['95%'],
                PercentileMetrics.TTFT: [40.0],
            },
        }

    def test_success_rate_first_then_p95(self):
        """success_rate group first, p95 group second — should still pass via OR."""
        results = self._results(100, 98)
        self.assertTrue(check_sla(results, parse_sla_params('[{"success_rate": ">=95%"}, {"p95_ttft": "<=500ms"}]')))

    def test_p95_first_then_success_rate(self):
        """p95 group first, success_rate group second — should still pass via OR."""
        results = self._results(100, 98)
        self.assertTrue(check_sla(results, parse_sla_params('[{"p95_ttft": "<=500ms"}, {"success_rate": ">=95%"}]')))

"""Unit tests for the Python < 3.12 high-concurrency warning in perf.main."""
from unittest.mock import patch

from evalscope.perf import main as perf_main
from evalscope.perf.arguments import Arguments


def _args(**kwargs) -> Arguments:
    return Arguments(
        model='test-model',
        url='http://127.0.0.1:8080/v1/chat/completions',
        no_test_connection=True,
        **kwargs,
    )


class TestPythonBelow312HighConcurrencyWarning:

    def test_warns_on_python_311_with_high_parallel(self):
        args = _args(parallel=[1, 64], number=[1, 64])
        with (
            patch.object(perf_main.sys, 'version_info', (3, 11, 9, 'final', 0)),
            patch.object(perf_main.logger, 'warning') as mock_warn,
        ):
            perf_main._warn_if_python_below_312_high_concurrency(args)
        mock_warn.assert_called_once()
        assert 'eager_start=True' in mock_warn.call_args.args[0]
        assert '3.12' in mock_warn.call_args.args[0]

    def test_does_not_warn_on_python_311_with_low_parallel(self):
        args = _args(parallel=[1, 16], number=[1, 16])
        with (
            patch.object(perf_main.sys, 'version_info', (3, 11, 9, 'final', 0)),
            patch.object(perf_main.logger, 'warning') as mock_warn,
        ):
            perf_main._warn_if_python_below_312_high_concurrency(args)
        mock_warn.assert_not_called()

    def test_does_not_warn_on_python_312_with_high_parallel(self):
        args = _args(parallel=128, number=128)
        with (
            patch.object(perf_main.sys, 'version_info', (3, 12, 1, 'final', 0)),
            patch.object(perf_main.logger, 'warning') as mock_warn,
        ):
            perf_main._warn_if_python_below_312_high_concurrency(args)
        mock_warn.assert_not_called()

    def test_warns_on_python_311_in_open_loop_and_sla_modes(self):
        open_loop_args = _args(open_loop=True, rate=50.0, number=100)
        sla_args = _args(
            sla_auto_tune=True,
            sla_variable='parallel',
            sla_upper_bound=64,
            sla_params=[{'avg_latency': '<=2s'}],
        )
        with (
            patch.object(perf_main.sys, 'version_info', (3, 11, 9, 'final', 0)),
            patch.object(perf_main.logger, 'warning') as mock_warn,
        ):
            perf_main._warn_if_python_below_312_high_concurrency(open_loop_args)
            perf_main._warn_if_python_below_312_high_concurrency(sla_args)
        assert mock_warn.call_count == 2

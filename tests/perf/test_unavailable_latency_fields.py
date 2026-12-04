"""An all-failed perf run must not report -1000 ms latencies."""

from evalscope.perf.utils.benchmark_util import BenchmarkMetrics
from evalscope.perf.utils.perf_constants import Metrics
from evalscope.perf.utils.perf_models import BenchmarkSummary


def test_unavailable_ttft_and_itl_are_omitted_like_tpot():
    # the values to_result() reports when no request succeeded
    message = BenchmarkMetrics(
        total_requests=3,
        failed_requests=3,
        avg_first_chunk_latency=-1,
        avg_inter_token_latency=-1,
        avg_time_per_output_token=-1,
    ).create_message()

    for key in (
        Metrics.AVERAGE_TIME_TO_FIRST_TOKEN,
        Metrics.AVERAGE_INTER_TOKEN_LATENCY,
        Metrics.AVERAGE_TIME_PER_OUTPUT_TOKEN,
    ):
        assert key not in message
    assert BenchmarkSummary.model_validate(message).to_table() is not None


def test_measured_ttft_and_itl_are_reported_in_milliseconds():
    message = BenchmarkMetrics(
        total_requests=1,
        succeed_requests=1,
        avg_first_chunk_latency=0.25,
        avg_inter_token_latency=0.0,
    ).create_message()

    assert message[Metrics.AVERAGE_TIME_TO_FIRST_TOKEN] == 250.0
    assert message[Metrics.AVERAGE_INTER_TOKEN_LATENCY] == 0.0

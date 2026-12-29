"""Percentile table cells must stay aligned with their column headers."""

from evalscope.perf.utils.perf_constants import PercentileMetrics
from evalscope.perf.utils.perf_models import BenchmarkSummary, PercentileResult, PercentileRow, RunData
from evalscope.perf.utils.report.generate_report import _build_run_section


def test_perf_report_percentile_rows_align_with_columns() -> None:
    """An aggregated SLA point can have different measured fields per percentile label."""
    run = RunData(
        dir_name='parallel_1_number_2',
        parallel=1,
        number=2,
        summary=BenchmarkSummary(),
        percentiles=PercentileResult(
            rows=[
                PercentileRow(percentile='min', latency=0.1, ttft=5.0),
                PercentileRow(percentile='max', latency=0.9),
            ]
        ),
        repeats=2,
    )

    section = _build_run_section(run, False)
    columns = section['percentile_columns']
    rows = section['percentile_rows']

    assert len(columns) == len(rows[0]) == len(rows[1])
    ttft_index = columns.index(PercentileMetrics.TTFT)
    assert rows[0][ttft_index] == 5.0
    assert rows[1][ttft_index] == '—'

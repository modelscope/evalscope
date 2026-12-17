# Copyright (c) Alibaba, Inc. and its affiliates.
"""SLA repeats at one pressure must aggregate before the dashboard reads them.

Network-free and Flask-free. The perf CI job installs ``.[dev,perf]`` and does
not collect modules that skip on a missing Flask import, so these assertions
stay on ``RunLoader`` (the same summaries ``list_run_summaries`` sums).
"""
import json
import os
import sqlite3

from evalscope.perf.utils.perf_constants import Metrics, PercentileMetrics
from evalscope.perf.utils.report.perf_data import RunLoader


def _write_json(path: str, payload: object) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle)


def _write_db(run_dir: str, *, success: bool) -> None:
    os.makedirs(run_dir, exist_ok=True)
    with sqlite3.connect(os.path.join(run_dir, 'benchmark_data.db')) as conn:
        conn.execute(
            'CREATE TABLE result ('
            'start_time REAL, completed_time REAL, latency REAL, '
            'first_chunk_latency REAL, prompt_tokens INTEGER, completion_tokens INTEGER, '
            'inter_token_latencies TEXT, time_per_output_token REAL, success INTEGER, is_stream INTEGER)'
        )
        conn.execute(
            'INSERT INTO result (start_time, completed_time, latency, first_chunk_latency, '
            'prompt_tokens, completion_tokens, inter_token_latencies, time_per_output_token, '
            'success, is_stream) VALUES (0, 1, 0.2, 0.05, 8, 16, ?, 0.01, ?, 1)',
            ('[]', 1 if success else 0),
        )


def _write_probe(
    parent: str,
    dir_name: str,
    *,
    parallel: int,
    number: int,
    succeed: int,
    rps: float,
    latency: float,
    success_row: bool,
) -> None:
    run_dir = os.path.join(parent, dir_name)
    _write_json(
        os.path.join(run_dir, 'benchmark_summary.json'),
        {
            Metrics.TOTAL_REQUESTS: number,
            Metrics.SUCCEED_REQUESTS: succeed,
            Metrics.FAILED_REQUESTS: number - succeed,
            Metrics.AVERAGE_LATENCY: latency,
            Metrics.REQUEST_THROUGHPUT: rps,
            Metrics.NUMBER_OF_CONCURRENCY: parallel,
            Metrics.REQUEST_RATE: -1,
        },
    )
    _write_json(os.path.join(run_dir, 'benchmark_percentile.json'), [])
    _write_json(
        os.path.join(run_dir, 'benchmark_args.json'),
        {'model': 'sla-model', 'api': 'openai', 'dataset': 'openqa', 'parallel': parallel, 'number': number},
    )
    _write_db(run_dir, success=success_row)


def _dashboard_totals(runs) -> dict:
    """Match ``list_run_summaries``: one point per loaded run, then sum."""
    total_requests = sum(run.summary.total_requests for run in runs)
    total_succeed = sum(run.summary.succeed_requests for run in runs)
    success_rate = round(total_succeed / total_requests * 100, 1) if total_requests else 0.0
    best_rps = max(run.summary.request_throughput for run in runs)
    return {
        'num_runs': len(runs),
        'total_requests': total_requests,
        'success_rate': success_rate,
        'best_rps': round(best_rps, 4),
    }


def test_three_repeats_aggregate_to_the_sla_success_rate(tmp_path) -> None:
    """run_0 all succeeded and run_1/run_2 all failed must not list as 100% / 50 rps.

    Three repeats of 8 requests: 8 successes and 16 failures. Keeping only the
    first probe reports total_requests 8, success_rate 100 and best_rps 50.
    """
    tuning = tmp_path / 'sla_tuning'
    _write_probe(
        str(tuning),
        'sla_parallel_4_run_0',
        parallel=4,
        number=8,
        succeed=8,
        rps=50.0,
        latency=0.2,
        success_row=True,
    )
    _write_probe(
        str(tuning),
        'sla_parallel_4_run_1',
        parallel=4,
        number=8,
        succeed=0,
        rps=0.0,
        latency=-1,
        success_row=False,
    )
    _write_probe(
        str(tuning),
        'sla_parallel_4_run_2',
        parallel=4,
        number=8,
        succeed=0,
        rps=0.0,
        latency=-1,
        success_row=False,
    )

    runs = RunLoader.load_all(str(tmp_path), with_requests=True)
    assert len(runs) == 1
    run = runs[0]
    assert run.dir_name == 'sla_tuning/sla_parallel_4_run_0'
    assert run.parallel == 4
    assert run.number == 8
    assert run.summary.total_requests == 24
    assert run.summary.succeed_requests == 8
    assert run.summary.failed_requests == 16
    assert run.success_rate == 33.3
    assert run.summary.request_throughput == 50 / 3
    # Latency stays the successful repeat's measurement, not a mean with the -1 sentinels.
    assert run.summary.avg_latency == 0.2
    assert [record.success for record in run.requests] == [True, False, False]
    assert run.name == 'Parallel 4 / Number 8 · 3 repeats / request gate failed'
    assert run.source_dirs == [
        'sla_tuning/sla_parallel_4_run_0',
        'sla_tuning/sla_parallel_4_run_1',
        'sla_tuning/sla_parallel_4_run_2',
    ]

    # The list card sums loaded points. One aggregated point is the whole card.
    assert _dashboard_totals(runs) == {
        'num_runs': 1,
        'total_requests': 24,
        'success_rate': 33.3,
        'best_rps': round(50 / 3, 4),
    }

    paged, total = RunLoader.query_requests_across(
        [os.path.join(str(tmp_path), name) for name in run.source_dirs],
        status=None,
        offset=0,
        limit=10,
    )
    assert total == 3
    assert [record.success for record in paged] == [True, False, False]


def test_failed_repeat_with_unmeasured_throughput_still_counts_as_zero(tmp_path) -> None:
    """An all-failed repeat records throughput -1 when it has no wall clock. It must not be dropped."""
    tuning = tmp_path / 'sla_tuning'
    _write_probe(
        str(tuning),
        'sla_parallel_4_run_0',
        parallel=4,
        number=8,
        succeed=8,
        rps=50.0,
        latency=0.2,
        success_row=True,
    )
    for index in (1, 2):
        _write_probe(
            str(tuning),
            f'sla_parallel_4_run_{index}',
            parallel=4,
            number=8,
            succeed=0,
            rps=-1,
            latency=-1,
            success_row=False,
        )

    runs = RunLoader.load_all(str(tmp_path), with_requests=False)
    assert len(runs) == 1
    assert runs[0].success_rate == 33.3
    assert runs[0].summary.request_throughput == 50 / 3


def test_distinct_pressures_stay_separate_points(tmp_path) -> None:
    tuning = tmp_path / 'sla_tuning'
    _write_probe(
        str(tuning), 'sla_parallel_1_run_0', parallel=1, number=2, succeed=2, rps=3.0, latency=0.1, success_row=True
    )
    _write_probe(
        str(tuning), 'sla_parallel_4_run_0', parallel=4, number=8, succeed=8, rps=5.0, latency=0.4, success_row=True
    )
    _write_probe(
        str(tuning), 'sla_parallel_4_run_1', parallel=4, number=8, succeed=0, rps=0.0, latency=-1, success_row=False
    )

    runs = RunLoader.load_all(str(tmp_path), with_requests=False)
    by_parallel = {run.parallel: run for run in runs}
    assert set(by_parallel) == {1, 4}
    assert by_parallel[1].success_rate == 100.0
    assert by_parallel[1].name == 'Parallel 1 / Number 2'
    assert by_parallel[4].summary.total_requests == 16
    assert by_parallel[4].success_rate == 50.0
    assert by_parallel[4].name == 'Parallel 4 / Number 8 · 2 repeats / request gate failed'
    # The healthy pressure must not hide the failed repeats of the other point.
    assert _dashboard_totals(runs)['success_rate'] == 55.6
    assert _dashboard_totals(runs)['best_rps'] == 3.0


def test_sla_run_name_helper_accepts_only_probe_paths() -> None:
    from evalscope.perf.utils.report.perf_data import _is_perf_run_name

    assert _is_perf_run_name('sla_tuning/sla_parallel_4_run_0')
    assert _is_perf_run_name('sla_tuning/sla_rate_2.5_run_1')
    assert _is_perf_run_name('parallel_1_number_2')
    assert not _is_perf_run_name('sla_parallel_4_run_0')
    assert not _is_perf_run_name('sla_tuning/../parallel_1_number_2')
    assert not _is_perf_run_name('sla_tuning/sla_parallel_4_run_0/extra')


def _set_tpot(run_dir: str, avg_tpot, p99_tpot) -> None:
    summary_path = os.path.join(run_dir, 'benchmark_summary.json')
    with open(summary_path, encoding='utf-8') as handle:
        summary = json.load(handle)
    if avg_tpot is not None:
        summary[Metrics.AVERAGE_TIME_PER_OUTPUT_TOKEN] = avg_tpot
    _write_json(summary_path, summary)
    row = {PercentileMetrics.PERCENTILES: '99%', PercentileMetrics.LATENCY: 0.2}
    if p99_tpot is not None:
        row[PercentileMetrics.TPOT] = p99_tpot
    _write_json(os.path.join(run_dir, 'benchmark_percentile.json'), [row])


def test_repeat_without_decode_interval_leaves_point_tpot_unmeasured(tmp_path) -> None:
    """One repeat of two-token replies, one of one-token replies: the tuner omits TPOT, so the point must too."""
    tuning = tmp_path / 'sla_tuning'
    _write_probe(str(tuning), 'sla_parallel_1_run_0', parallel=1, number=2, succeed=2, rps=1.0, latency=0.2, success_row=True)
    _write_probe(str(tuning), 'sla_parallel_1_run_1', parallel=1, number=2, succeed=2, rps=1.0, latency=0.2, success_row=True)
    _set_tpot(str(tuning / 'sla_parallel_1_run_0'), 5.0, 6.0)
    _set_tpot(str(tuning / 'sla_parallel_1_run_1'), None, None)

    [point] = RunLoader.load_all(str(tmp_path), with_requests=False)

    assert point.summary.avg_tpot is None
    assert all(row.tpot is None for row in point.percentiles.rows)


def test_measured_zero_tpot_is_kept_across_repeats(tmp_path) -> None:
    tuning = tmp_path / 'sla_tuning'
    _write_probe(str(tuning), 'sla_parallel_1_run_0', parallel=1, number=2, succeed=2, rps=1.0, latency=0.2, success_row=True)
    _write_probe(str(tuning), 'sla_parallel_1_run_1', parallel=1, number=2, succeed=2, rps=1.0, latency=0.2, success_row=True)
    _set_tpot(str(tuning / 'sla_parallel_1_run_0'), 0.0, 0.0)
    _set_tpot(str(tuning / 'sla_parallel_1_run_1'), 4.0, 5.0)

    [point] = RunLoader.load_all(str(tmp_path), with_requests=False)

    assert point.summary.avg_tpot == 2.0
    assert point.get_p99('tpot') == 2.5

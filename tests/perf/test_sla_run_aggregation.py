# Copyright (c) Alibaba, Inc. and its affiliates.
"""SLA repeats at one pressure must aggregate before the dashboard reads them.

Network-free and Flask-free. The perf CI job installs ``.[dev,perf]`` and does
not collect modules that skip on a missing Flask import, so these assertions
stay on ``RunLoader`` (the same summaries ``list_run_summaries`` sums).
"""
import json
import os
import sqlite3
from pathlib import Path

import pytest

from evalscope.perf.arguments import Arguments
from evalscope.perf.sla.sla_run import run_sla_auto_tune
from evalscope.perf.utils.perf_constants import Metrics, PercentileMetrics
from evalscope.perf.utils.perf_models import RunData
from evalscope.perf.utils.report.perf_data import RunLoader
from evalscope.perf.utils.report.summary import build_basic_info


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


@pytest.mark.parametrize(
    ('variable', 'last_output', 'expected_output', 'expected_total'),
    [('parallel', 30, 28, '280'), ('rate', 0, 1, '10'), ('parallel', None, None, '—'), ('rate', -1, None, '—')],
)
def test_sla_tokens_per_successful_request(
    tmp_path: Path, variable: str, last_output: int | None, expected_output: int | None, expected_total: str
) -> None:
    args = Arguments(
        model='mock', outputs_dir=str(tmp_path), parallel=4, rate=4 if variable == 'rate' else -1,
        sla_auto_tune=True, sla_variable=variable, sla_lower_bound=4, sla_upper_bound=4,
        sla_number_multiplier=2.5, sla_num_runs=3, sla_params=[{'success_rate': '>=30%'}], sleep_interval=0,
    )
    attempts = iter([(0, -1, -1, -1), (1, 100, 10, 0.5), (9, 300, last_output, 1.5)])

    def runner(run_args: Arguments, output_path: str) -> dict:
        succeeded, inputs, outputs, latency = next(attempts)
        summary = {
            Metrics.TOTAL_REQUESTS: run_args.number,
            Metrics.SUCCEED_REQUESTS: succeeded,
            Metrics.FAILED_REQUESTS: run_args.number - succeeded,
            Metrics.NUMBER_OF_CONCURRENCY: run_args.parallel,
            Metrics.AVERAGE_INPUT_TOKENS_PER_REQUEST: inputs,
            Metrics.AVERAGE_LATENCY: latency,
        }
        if outputs is not None:
            summary[Metrics.AVERAGE_OUTPUT_TOKENS_PER_REQUEST] = outputs
        _write_json(os.path.join(output_path, 'benchmark_summary.json'), summary)
        return {'run': {'metrics': summary, 'percentiles': {}}}

    result = run_sla_auto_tune(args, runner)
    assert result.selections[0].selected_value == 4
    saved = json.loads((tmp_path / 'sla_summary.json').read_text(encoding='utf-8'))[f'{variable}_4']['metrics']
    assert saved[Metrics.SUCCEED_REQUESTS] == 10
    assert saved[Metrics.AVERAGE_INPUT_TOKENS_PER_REQUEST] == 280
    assert saved.get(Metrics.AVERAGE_OUTPUT_TOKENS_PER_REQUEST) == expected_output
    cli = (tmp_path / 'performance_summary.txt').read_text(encoding='utf-8')
    total_line = next(line for line in cli.splitlines() if 'Total Generated' in line)
    assert (f'{expected_total}.0 tokens' if expected_output is not None else 'N/A') in total_line

    [point] = RunLoader.load_all(str(tmp_path), with_requests=False)
    assert point.success_rate == 33.3
    assert point.summary.avg_latency == 1.0
    assert point.summary.avg_input_tokens == 280
    assert point.summary.measured_average('avg_output_tokens') == expected_output
    assert build_basic_info({}, [point], False)['Total Output Tokens'] == expected_total
    assert build_basic_info({}, [point], True)['Total Input Tokens'] == '2,800'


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


def _set_ttft(run_dir: str, avg_ttft, p99_ttft) -> None:
    summary_path = os.path.join(run_dir, 'benchmark_summary.json')
    with open(summary_path, encoding='utf-8') as handle:
        summary = json.load(handle)
    if avg_ttft is not None:
        summary[Metrics.AVERAGE_TIME_TO_FIRST_TOKEN] = avg_ttft
    _write_json(summary_path, summary)
    with open(os.path.join(run_dir, 'benchmark_percentile.json'), encoding='utf-8') as handle:
        rows = json.load(handle) or [{PercentileMetrics.PERCENTILES: '99%', PercentileMetrics.LATENCY: 0.2}]
    if p99_ttft is not None:
        rows[0][PercentileMetrics.TTFT] = p99_ttft
    _write_json(os.path.join(run_dir, 'benchmark_percentile.json'), rows)


def _two_repeats(tmp_path) -> str:
    tuning = tmp_path / 'sla_tuning'
    for index in (0, 1):
        _write_probe(
            str(tuning),
            f'sla_parallel_1_run_{index}',
            parallel=1,
            number=2,
            succeed=2,
            rps=1.0,
            latency=0.2,
            success_row=True,
        )
    return str(tuning)


def test_unrecorded_sla_tokens_survive_serialization(tmp_path: Path) -> None:
    _two_repeats(tmp_path)
    [point] = RunLoader.load_all(str(tmp_path), with_requests=False)
    restored = RunData.model_validate_json(point.model_dump_json())
    assert build_basic_info({}, [restored], False)['Total Output Tokens'] == '—'
    assert build_basic_info({}, [restored], True)['Total Input Tokens'] == '—'


def test_repeats_match_percentiles_by_label(tmp_path) -> None:
    tuning = _two_repeats(tmp_path)
    for index, labels in enumerate([['95%', '99%'], ['99%', '95%']]):
        run_dir = os.path.join(tuning, f'sla_parallel_1_run_{index}')
        rows = [
            {PercentileMetrics.PERCENTILES: label, PercentileMetrics.LATENCY: (2 if label == '99%' else 1) + index}
            for label in labels
        ]
        _write_json(os.path.join(run_dir, 'benchmark_percentile.json'), rows)

    [point] = RunLoader.load_all(str(tmp_path), with_requests=False)
    assert point.get_p99('latency') == 2.5


def test_repeat_without_first_token_leaves_point_ttft_unmeasured(tmp_path) -> None:
    """The second repeat only sent a finish event and usage: the tuner omits TTFT, so the point must too."""
    tuning = _two_repeats(tmp_path)
    _set_ttft(os.path.join(tuning, 'sla_parallel_1_run_0'), 15.11, 15.1069)
    _set_ttft(os.path.join(tuning, 'sla_parallel_1_run_1'), None, None)

    [point] = RunLoader.load_all(str(tmp_path), with_requests=False)

    assert point.summary.measured_average('avg_ttft') is None
    assert all(row.ttft is None for row in point.percentiles.rows)


def test_measured_ttft_in_every_repeat_is_averaged(tmp_path) -> None:
    tuning = _two_repeats(tmp_path)
    _set_ttft(os.path.join(tuning, 'sla_parallel_1_run_0'), 10.0, 12.0)
    _set_ttft(os.path.join(tuning, 'sla_parallel_1_run_1'), 20.0, 22.0)

    [point] = RunLoader.load_all(str(tmp_path), with_requests=False)

    assert point.summary.measured_average('avg_ttft') == 15.0
    assert point.get_p99('ttft') == 17.0


def test_tpot_charts_keep_unmeasured_points_missing(tmp_path) -> None:
    pytest = __import__('pytest')
    charts = pytest.importorskip('evalscope.perf.utils.report.perf_charts')
    tuning = _two_repeats(tmp_path)
    _set_tpot(os.path.join(tuning, 'sla_parallel_1_run_0'), 5.0, 6.0)
    _set_tpot(os.path.join(tuning, 'sla_parallel_1_run_1'), None, None)
    [point] = RunLoader.load_all(str(tmp_path), with_requests=False)

    chart = json.loads(_plotly_json(charts.build_tpot_chart([point])))
    assert [trace['y'] for trace in chart['data']] == [[None], [None]]
    percentile = json.loads(_plotly_json(charts.build_percentile_chart(point, False)[1]))
    tpot = next(trace for trace in percentile['data'] if trace['name'] == 'TPOT')
    assert all(value is None for value in tpot['y'])

    # Control: a genuinely measured zero stays zero.
    zero_dir = tmp_path / 'zero'
    tuning = _two_repeats(zero_dir)
    _set_tpot(os.path.join(tuning, 'sla_parallel_1_run_0'), 0.0, 0.0)
    _set_tpot(os.path.join(tuning, 'sla_parallel_1_run_1'), 0.0, 0.0)
    [zero] = RunLoader.load_all(str(zero_dir), with_requests=False)
    chart = json.loads(_plotly_json(charts.build_tpot_chart([zero])))
    assert [trace['y'] for trace in chart['data']] == [[0.0], [0.0]]
    percentile = json.loads(_plotly_json(charts.build_percentile_chart(zero, False)[1]))
    tpot = next(trace for trace in percentile['data'] if trace['name'] == 'TPOT')
    assert all(value == 0 for value in tpot['y'])


def _plotly_json(html: str) -> str:
    """Pull the figure JSON out of a plotly div by evaluating nothing: read the Plotly.newPlot call."""
    import re

    match = re.search(r'Plotly\.newPlot\(\s*"[^"]+",\s*(\[.*?\]),\s*(\{.*?\}),\s*\{', html, re.S)
    assert match, html[:500]
    return json.dumps({'data': json.loads(match.group(1))})


def test_single_directory_keeps_observed_ttft_count(tmp_path) -> None:
    """Two successes, one without a first-chunk latency: only one TTFT observation."""
    run_dir = str(tmp_path / 'parallel_1_number_2')
    _write_db(run_dir, success=True)
    with sqlite3.connect(os.path.join(run_dir, 'benchmark_data.db')) as conn:
        conn.execute(
            'INSERT INTO result (start_time, completed_time, latency, first_chunk_latency, prompt_tokens, '
            'completion_tokens, inter_token_latencies, time_per_output_token, success, is_stream) '
            'VALUES (0, 1, 0.2, NULL, 8, 0, ?, NULL, 1, 1)',
            ('[]', ),
        )
        conn.execute('UPDATE result SET first_chunk_latency = 0.01791 WHERE rowid = 1')

    samples = RunLoader.count_request_samples_across([run_dir])
    single = RunLoader.count_request_samples(run_dir)

    assert single['ttft'] == 1
    assert samples['ttft'] == 1
    assert samples['successful'] == 2


def test_run_detail_omits_ttft_when_a_repeat_has_no_first_token(tmp_path) -> None:
    pytest = __import__('pytest')
    archive = pytest.importorskip('evalscope.service.perf_archive')
    tuning = _two_repeats(tmp_path)
    _set_ttft(os.path.join(tuning, 'sla_parallel_1_run_0'), 15.11, 15.1069)
    _set_ttft(os.path.join(tuning, 'sla_parallel_1_run_1'), None, None)
    rel = os.path.relpath(str(tmp_path), str(tmp_path.parent))

    detail = archive.build_run_detail(str(tmp_path.parent), rel)

    [row] = detail['summary_rows']
    assert row['values'].get('avg_ttft') is None
    assert row['values'].get('p99_ttft') is None

    # Control: TTFT measured in both repeats is averaged in the run detail.
    measured = tmp_path / 'measured'
    tuning = _two_repeats(measured)
    _set_ttft(os.path.join(tuning, 'sla_parallel_1_run_0'), 10.0, 12.0)
    _set_ttft(os.path.join(tuning, 'sla_parallel_1_run_1'), 20.0, 22.0)
    [row] = archive.build_run_detail(str(tmp_path), 'measured')['summary_rows']
    assert row['values']['avg_ttft'] == 15.0
    assert row['values']['p99_ttft'] == 17.0

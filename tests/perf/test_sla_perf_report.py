# Copyright (c) Alibaba, Inc. and its affiliates.
"""SLA auto-tune runs must show up in the perf archive with a viewable report.

Network-free: the benchmark runner is mocked, and archive cases use a fake
output directory. No model endpoint is contacted.
"""
import json
import os
import re
import sqlite3
from pathlib import Path

import pytest

flask = pytest.importorskip('flask')  # noqa: F841  (service extra not installed → skip)

from evalscope.perf.arguments import Arguments
from evalscope.perf.main import run_perf_benchmark
from evalscope.perf.utils.perf_constants import Metrics, PercentileMetrics
from evalscope.perf.utils.report.generate_report import is_current_perf_report
from evalscope.perf.utils.report.perf_data import RunLoader
from evalscope.service.app import create_app
from evalscope.service.perf_archive import (
    build_run_detail,
    ensure_history_report,
    is_run_dir,
    list_run_items,
    list_run_summaries,
    query_request_page,
    render_chart,
)


def _write_json(path: str, payload: object) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle)


def _write_request_db(run_dir: str, *, success: bool = True) -> None:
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
            'prompt_tokens, completion_tokens, inter_token_latencies, time_per_output_token, success, is_stream) '
            'VALUES (0, 1, 0.2, 0.05, 8, 16, ?, 0.01, ?, 1)',
            ('[]', success),
        )


def _write_probe(
    parent: str,
    dir_name: str,
    *,
    parallel: int,
    number: int,
    rps: float,
    latency: float,
    rate: float | None = None,
    with_db: bool = False,
    success: bool = True,
) -> str:
    """Write one benchmark artifact directory under *parent*."""
    run_dir = os.path.join(parent, dir_name)
    summary = {
        Metrics.TOTAL_REQUESTS: number,
        Metrics.SUCCEED_REQUESTS: number if success else 0,
        Metrics.FAILED_REQUESTS: 0 if success else number,
        Metrics.AVERAGE_LATENCY: latency,
        Metrics.REQUEST_THROUGHPUT: rps,
        Metrics.NUMBER_OF_CONCURRENCY: parallel,
        Metrics.REQUEST_RATE: -1 if rate is None else rate,
    }
    _write_json(os.path.join(run_dir, 'benchmark_summary.json'), summary)
    _write_json(
        os.path.join(run_dir, 'benchmark_percentile.json'),
        [{PercentileMetrics.PERCENTILES: '99%', PercentileMetrics.LATENCY: latency}],
    )
    args = {
        'model': 'sla-model',
        'api': 'openai',
        'dataset': 'openqa',
        'number': number,
        'parallel': parallel,
        'url': 'http://127.0.0.1:9/v1/chat/completions',
    }
    if rate is not None:
        args['rate'] = rate
    _write_json(os.path.join(run_dir, 'benchmark_args.json'), args)
    if with_db:
        _write_request_db(run_dir, success=success)
    return run_dir


def _sla_result(latency: float) -> dict:
    return {
        'metrics': {
            Metrics.TOTAL_REQUESTS: 4,
            Metrics.SUCCEED_REQUESTS: 4,
            Metrics.FAILED_REQUESTS: 0,
            Metrics.AVERAGE_LATENCY: latency,
        },
        'percentiles': {
            PercentileMetrics.PERCENTILES: ['99%'],
            PercentileMetrics.LATENCY: [latency],
        },
    }


def _success_trace(chart: str) -> dict:
    args = chart.split('Plotly.newPlot(', 1)[1].split(',', 1)[1].lstrip()
    traces, _ = json.JSONDecoder().raw_decode(args)
    return traces[0]


def test_normal_perf_directory_is_unchanged(tmp_path) -> None:
    """Closed-loop discovery must keep matching parallel_* directories only."""
    normal = tmp_path / 'normal'
    run_name = 'parallel_1_number_1'
    _write_probe(str(normal), run_name, parallel=1, number=1, rps=1.5, latency=0.2, with_db=True)
    noise = tmp_path / 'notes'
    noise.mkdir()
    (noise / 'readme.txt').write_text('not a run', encoding='utf-8')

    assert is_run_dir(str(normal))
    assert not is_run_dir(str(noise))
    listed = list_run_summaries(str(tmp_path))
    assert [item['path'] for item in listed] == ['normal']
    assert listed[0]['num_runs'] == 1
    assert listed[0]['model'] == 'sla-model'
    chart = render_chart(str(tmp_path), 'normal', 'req_success', run_name, 'dark')
    assert _success_trace(chart)['customdata'] == ['OK']

    # The SLA token correction does not invalidate a regular sweep's report.
    cached = normal / 'perf_report.html'
    cached.write_text('<!DOCTYPE html>\n<!-- evalscope-perf-render:v6 -->\n', encoding='utf-8')
    assert is_current_perf_report(str(cached))


def test_incomplete_probe_cannot_win_best_latency(tmp_path: Path) -> None:
    tuning = tmp_path / 'task' / 'sla_tuning'
    for parallel, repeat, latency in [(1, 0, 0.2), (1, 1, -1.0), (2, 0, 0.4)]:
        _write_probe(
            str(tuning), f'sla_parallel_{parallel}_run_{repeat}',
            parallel=parallel, number=2, rps=1.0, latency=latency,
        )
    [summary] = list_run_summaries(str(tmp_path))
    assert summary['best_latency'] == 0.4


def test_sla_summary_without_probe_artifacts_is_not_listed(tmp_path) -> None:
    perf_dir = tmp_path / 'only-summary' / 'perf'
    perf_dir.mkdir(parents=True)
    (perf_dir / 'sla_summary.json').write_text('{}', encoding='utf-8')

    assert not is_run_dir(str(perf_dir))
    assert list_run_summaries(str(tmp_path)) == []


def _write_token_probe(
    task: Path, parallel: int, index: int, succeeded: int, inputs: int | None, outputs: int | None
) -> None:
    summary = {Metrics.TOTAL_REQUESTS: 10, Metrics.SUCCEED_REQUESTS: succeeded}
    if inputs is not None:
        summary[Metrics.AVERAGE_INPUT_TOKENS_PER_REQUEST] = inputs
    if outputs is not None:
        summary[Metrics.AVERAGE_OUTPUT_TOKENS_PER_REQUEST] = outputs
    probe = task / 'sla_tuning' / f'sla_parallel_{parallel}_run_{index}'
    _write_json(str(probe / 'benchmark_summary.json'), summary)


@pytest.mark.parametrize(
    ('repeats', 'expected', 'total'),
    [
        ([(1, 100, 10), (9, 300, None)], (280, None), '—'),
        ([(1, 100, 10), (9, None, 30)], (None, 28), '280'),
        ([(1, 0, None), (9, 0, None)], (0, None), '—'),
        ([(1, None, 0), (9, None, 0)], (None, 0), '0'),
        ([(0, -1, -1), (0, -1, -1)], (None, None), '0'),
    ],
    ids=['missing-output', 'missing-input', 'zero-input', 'zero-output', 'all-failed'],
)
def test_sla_list_reports_token_means_independently(
    tmp_path: Path,
    repeats: list[tuple[int, int | None, int | None]],
    expected: tuple[int | None, int | None],
    total: str,
) -> None:
    for index, repeat in enumerate(repeats):
        _write_token_probe(tmp_path / 'task', 4, index, *repeat)

    client = create_app().test_client()
    params = {'root_path': str(tmp_path)}
    listing = client.get('/api/v1/perf/list', query_string=params)
    detail = client.get('/api/v1/perf/detail', query_string={**params, 'path': 'task'})
    assert listing.status_code == detail.status_code == 200
    [item] = listing.get_json()['runs']
    data = detail.get_json()
    [row] = data['summary_rows']
    for field, value in zip(('avg_input_tokens', 'avg_output_tokens'), expected):
        assert row['values'].get(field) == value
        if value is None:
            assert field not in item
        else:
            assert item[field] == value
    assert data['basic_info']['Total Output Tokens'] == total


@pytest.mark.parametrize(
    ('last_output', 'single_probe', 'listed_input', 'output_mean', 'total'),
    [(30, None, 280, 28, '280'), (None, (0, -1, -1), 280, None, '—'), (30, (2, 40, None), 240, 28, '—')],
)
def test_repeated_token_counts_in_archive_and_cached_report(
    tmp_path: Path,
    last_output: int | None,
    single_probe: tuple[int, int, int | None] | None,
    listed_input: int,
    output_mean: int | None,
    total: str,
) -> None:
    task = tmp_path / 'task'
    _write_token_probe(task, 4, 0, 1, 100, 10)
    _write_token_probe(task, 4, 1, 9, 300, last_output)
    if single_probe is not None:
        # A second pressure can have just one failed or incompletely recorded probe.
        _write_token_probe(task, 8, 0, *single_probe)

    [item] = list_run_summaries(str(tmp_path))
    if single_probe is None:
        assert item['success_rate'] == 50
    assert item.get('avg_output_tokens') == output_mean
    assert item['avg_input_tokens'] == listed_input
    detail = build_run_detail(str(tmp_path), 'task')
    row = detail['summary_rows'][0]
    assert row['values']['avg_input_tokens'] == 280
    assert row['values'].get('avg_output_tokens') == output_mean
    assert row['sample_counts'].get('avg_output_tokens', 0) == (10 if output_mean is not None else 0)
    assert detail['basic_info']['Total Output Tokens'] == total

    cached = task / 'perf_report.html'
    cached.write_text(
        '<!DOCTYPE html>\n<!-- evalscope-perf-render:v6 -->\n'
        '<table><tr><td>Total Output Tokens</td><td>200</td></tr></table>',
        encoding='utf-8',
    )
    report = ensure_history_report(str(tmp_path), 'task')
    html = Path(report).read_text(encoding='utf-8')
    assert re.search(rf'Total Output Tokens</td>\s*<td>{total}</td>', html)


def test_sla_output_is_listed_and_report_opens(tmp_path) -> None:
    """A finished SLA directory is listed and its report can be opened.

    Repeats of one pressure stay one chart point, with metrics folded together
    rather than taken from the first probe alone.
    """
    perf_dir = tmp_path / 'sla-task' / 'perf'
    _write_probe(
        str(perf_dir / 'sla_tuning'),
        'sla_parallel_1_run_0',
        parallel=1,
        number=2,
        rps=3.0,
        latency=0.4,
        with_db=True,
    )
    # A later repetition must not add a second chart point. It is included in the average.
    _write_probe(
        str(perf_dir / 'sla_tuning'),
        'sla_parallel_1_run_1',
        parallel=1,
        number=2,
        rps=1000.0,
        latency=0.01,
    )
    _write_probe(
        str(perf_dir / 'sla_tuning'),
        'sla_parallel_4_run_0',
        parallel=4,
        number=8,
        rps=5.0,
        latency=0.8,
    )
    (perf_dir / 'sla_summary.json').write_text('{"parallel_4": {}}', encoding='utf-8')

    rel = os.path.join('sla-task', 'perf')
    assert is_run_dir(str(perf_dir))
    listed = list_run_summaries(str(tmp_path))
    assert [item['path'] for item in listed] == [rel]
    summary = listed[0]
    assert summary['model'] == 'sla-model'
    assert summary['dataset'] == 'openqa'
    assert summary['num_runs'] == 2
    # parallel 1 is the mean of 3 and 1000 rps; parallel 4 is a single 5 rps probe.
    assert summary['best_rps'] == 501.5
    assert summary['total_requests'] == 12
    assert summary['success_rate'] == 100.0
    assert summary['concurrency'] == [1, 4]

    detail = build_run_detail(str(tmp_path), rel)
    assert detail['model'] == 'sla-model'
    assert detail['num_runs'] == 2
    assert detail['has_html'] is False
    p99_column = next(column for column in detail['summary_columns'] if column['key'] == 'p99_latency')
    assert p99_column['label'] == 'P99 Lat.(s) (avg of per-run P99s for repeated SLA points)'

    run_name = 'sla_tuning/sla_parallel_1_run_0'
    page = query_request_page(str(tmp_path), rel, run_name, None, 1, 50)
    assert page['total'] == 1
    assert page['rows'][0]['Success'] == 'OK'

    chart = render_chart(str(tmp_path), rel, 'latency', None, 'dark')
    assert 'P99 Latency (avg of per-run P99s for repeated SLA points)' in chart

    report = ensure_history_report(str(tmp_path), rel)
    assert os.path.isfile(report)
    assert is_current_perf_report(report)
    html = open(report, encoding='utf-8').read()
    assert 'sla-model' in html
    assert 'Parallel 1 / Number 2' in html
    assert 'Parallel 4 / Number 8' in html
    assert p99_column['label'] in html

    listed_again = list_run_summaries(str(tmp_path))
    assert listed_again[0]['has_html'] is True
    assert build_run_detail(str(tmp_path), rel)['has_html'] is True


def test_sla_rate_probe_loads_as_open_loop(tmp_path) -> None:
    perf_dir = tmp_path / 'rate-sla'
    _write_probe(
        str(perf_dir / 'sla_tuning'),
        'sla_rate_2_run_0',
        parallel=7,
        number=4,
        rps=2.0,
        latency=0.3,
        rate=2.0,
    )
    _write_probe(
        str(perf_dir / 'sla_tuning'),
        'sla_rate_2_run_1',
        parallel=7,
        number=4,
        rps=9.0,
        latency=0.3,
        rate=2.0,
    )

    runs = RunLoader.load_all(str(perf_dir), with_requests=False)
    assert [run.dir_name for run in runs] == ['sla_tuning/sla_rate_2_run_0']
    run = runs[0]
    assert run.is_open_loop
    assert run.rate == 2.0
    # The directory encodes the swept rate (2). Concurrency is the fixed parallel.
    assert run.parallel == 7
    assert run.number == 4
    assert run.summary.request_throughput == 5.5
    assert run.name == 'Rate 2.0 rps / Number 4 · 2 repeats / request gate passed'
    assert is_run_dir(str(perf_dir))


def test_sla_request_chart_matches_request_page(tmp_path: Path) -> None:
    for index, success in enumerate((True, False, False)):
        _write_probe(
            str(tmp_path / 'sla-task' / 'sla_tuning'),
            f'sla_parallel_1_run_{index}',
            parallel=1,
            number=1,
            rps=float(success),
            latency=0.2,
            with_db=True,
            success=success,
        )

    run_name = 'sla_tuning/sla_parallel_1_run_0'
    page = query_request_page(str(tmp_path), 'sla-task', run_name, None, 1, 50)
    statuses = [row['Success'] for row in page['rows']]
    assert page['total'] == 3
    assert statuses == ['OK', 'FAIL', 'FAIL']

    chart = render_chart(str(tmp_path), 'sla-task', 'req_success', run_name, 'dark')
    trace = _success_trace(chart)
    assert trace['customdata'] == statuses
    assert trace['y'] == [int(status == 'OK') for status in statuses]

    percentile_label = 'Percentile (values averaged across runs)'
    assert list_run_items(str(tmp_path), 'sla-task')[0]['percentile_columns'][0] == percentile_label
    assert percentile_label in render_chart(str(tmp_path), 'sla-task', 'percentile_latency', run_name, 'dark')


def test_sla_benchmark_writes_viewable_report(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """run_perf_benchmark must not return before the HTML report is written."""
    monkeypatch.setattr('evalscope.perf.sla.sla_run.time.sleep', lambda _seconds: None)
    args = Arguments(
        model='sla-model',
        outputs_dir=str(tmp_path),
        no_timestamp=True,
        sla_auto_tune=True,
        sla_params=[{'avg_latency': '<=1s'}],
        sla_lower_bound=1,
        sla_upper_bound=2,
        sla_num_runs=2,
        sleep_interval=0,
        dataset='openqa',
        url='http://127.0.0.1:9/v1/chat/completions',
    )

    def runner(run_args: Arguments, output_path: str) -> dict:
        repetition = int(os.path.basename(output_path).rsplit('_', 1)[-1])
        # The second repetition is huge so taking the max, or only the first probe, is visible.
        rps = 1000.0 if repetition else float(run_args.parallel)
        _write_probe(
            os.path.dirname(output_path),
            os.path.basename(output_path),
            parallel=int(run_args.parallel),
            number=int(run_args.number),
            rps=rps,
            latency=0.01,
            with_db=repetition == 0,
        )
        return {'run': _sla_result(0.01)}

    monkeypatch.setattr('evalscope.perf.main.run_one_benchmark', runner)
    result = run_perf_benchmark(args)

    assert result.selections[0].selected_value == 2
    output_dir = os.path.join(str(tmp_path), 'sla-model')
    report = os.path.join(output_dir, 'perf_report.html')
    assert os.path.isfile(report)
    assert is_current_perf_report(report)
    html = open(report, encoding='utf-8').read()
    assert 'sla-model' in html
    assert 'Parallel 1 / Number 2' in html
    assert 'Parallel 2 / Number 4' in html
    summary = (Path(output_dir) / 'performance_summary.txt').read_text(encoding='utf-8')
    assert 'P99 is the average of per-run P99s.' in summary

    listed = list_run_summaries(str(tmp_path))
    assert [item['path'] for item in listed] == ['sla-model']
    assert listed[0]['num_runs'] == 2
    # Means of (1, 1000) and (2, 1000). The max of those means is 501, not 1000 and not 2.
    assert listed[0]['best_rps'] == 501.0
    assert listed[0]['has_html'] is True

    detail = build_run_detail(str(tmp_path), 'sla-model')
    assert detail['num_runs'] == 2
    assert detail['has_html'] is True
    page = query_request_page(
        str(tmp_path),
        'sla-model',
        'sla_tuning/sla_parallel_1_run_0',
        None,
        1,
        50,
    )
    assert page['total'] == 1

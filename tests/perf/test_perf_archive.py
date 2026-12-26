# Copyright (c) Alibaba, Inc. and its affiliates.
"""Unit tests for the historical perf-run archive service endpoints.

These tests build fake perf output directories in both the CLI layout
(``<ts>/<model>/parallel_*``) and the service layout (``<task_id>/perf/parallel_*``)
and exercise the ``/api/v1/perf/{list,detail,chart,history/report}`` endpoints.

Skipped automatically when Flask (service extra) is not installed.
"""
import json
import os
import shutil
import sqlite3
import tempfile
import unittest

import pytest

flask = pytest.importorskip('flask')  # noqa: F841  (service extra not installed → skip)


def _chart_figure(html: str) -> tuple[list[dict], dict]:
    """Read the trace data and layout Plotly receives in the chart iframe."""
    args = html.split('Plotly.newPlot(', 1)[1].lstrip()
    decoder = json.JSONDecoder()
    _, end = decoder.raw_decode(args)  # chart div id
    args = args[end:].lstrip(', \r\n\t')
    traces, end = decoder.raw_decode(args)
    layout, _ = decoder.raw_decode(args[end:].lstrip(', \r\n\t'))
    return traces, layout


def _write_json(path: str, obj: object) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f)


def _make_run(
    run_dir: str,
    *,
    with_html: bool,
    with_tokens: bool = True,
    with_pd: bool = False,
    sub_name: str = 'parallel_1_number_2',
    args: dict | None = None,
    summary_values: dict | None = None,
    summary_payload: dict | None = None,
) -> None:
    """Create a run, using an exact summary payload when provided instead of merging fixture defaults."""
    sub = os.path.join(run_dir, sub_name)
    summary = {
        'Total Requests': 2,
        'Success Requests': 2,
        'Avg Latency (s)': 0.5,
        'Avg TTFT (ms)': 100.0,
    }
    if with_tokens:
        summary.update({
            'Avg Input Tokens': 10000.0,
            'Avg Output Tokens': 300.0,
        })
    if with_pd:
        summary.update({
            'Avg Steady ITL (ms)': 12.0,
            'Avg PD Handoff Latency (ms)': 30.0,
            'Avg PD Handoff Overhead (ms)': 5.0,
        })
    if summary_values:
        summary.update(summary_values)
    _write_json(os.path.join(sub, 'benchmark_summary.json'), summary if summary_payload is None else summary_payload)
    _write_json(os.path.join(sub, 'benchmark_percentile.json'), [])
    run_args = {
        'model': 'my-model',
        'api': 'openai',
        'dataset': 'openqa',
        'url': 'https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions',
    }
    if args:
        run_args.update(args)
    _write_json(os.path.join(sub, 'benchmark_args.json'), run_args)
    if with_html:
        with open(os.path.join(run_dir, 'perf_report.html'), 'w', encoding='utf-8') as f:
            f.write('<html><body>perf report</body></html>')


def _make_db(sub_dir: str, *, n_success: int, n_failed: int) -> None:
    """Create a minimal ``benchmark_data.db`` with a ``result`` table."""
    os.makedirs(sub_dir, exist_ok=True)
    conn = sqlite3.connect(os.path.join(sub_dir, 'benchmark_data.db'))
    try:
        conn.execute(
            'CREATE TABLE result ('
            'start_time REAL, completed_time REAL, latency REAL, '
            'first_chunk_latency REAL, prompt_tokens INTEGER, completion_tokens INTEGER, '
            'inter_token_latencies TEXT, time_per_output_token REAL, success INTEGER, is_stream INTEGER)'
        )
        rows = [(0.0, 1.0, 0.5, 0.1, 10, 20, '[]', 0.01, 1, 1) for _ in range(n_success)]
        rows += [(0.0, 1.0, 0.5, None, 10, 0, '[]', None, 0, 1) for _ in range(n_failed)]
        conn.executemany(
            'INSERT INTO result (start_time, completed_time, latency, first_chunk_latency, '
            'prompt_tokens, completion_tokens, inter_token_latencies, time_per_output_token, success, is_stream) '
            'VALUES (?,?,?,?,?,?,?,?,?,?)',
            rows,
        )
        conn.commit()
    finally:
        conn.close()


# Avg and p99 columns of the optional generation metrics.
_OPTIONAL_KEYS = (
    'avg_tpot',
    'p99_tpot',
    'avg_pd_handoff_latency',
    'p99_pd_handoff_latency',
    'avg_pd_handoff_overhead',
    'p99_pd_handoff_overhead',
    'avg_steady_itl',
    'p99_steady_itl',
)


class TestPerfArchive(unittest.TestCase):

    def setUp(self):
        from evalscope.service.app import create_app

        self.tmp = tempfile.mkdtemp()
        # CLI layout: <ts>/<model>/  (with generated HTML report)
        self.cli_rel = os.path.join('20260101_120000', 'my-model')
        _make_run(os.path.join(self.tmp, self.cli_rel), with_html=True)
        # Give the CLI run a per-request DB so /runs + /requests can be exercised.
        self.n_success, self.n_failed = 5, 2
        self.n_total = self.n_success + self.n_failed
        _make_db(
            os.path.join(self.tmp, self.cli_rel, 'parallel_1_number_2'),
            n_success=self.n_success,
            n_failed=self.n_failed,
        )
        # Service layout: <task_id>/perf/  (no pre-generated HTML)
        self.svc_rel = os.path.join('task_abc', 'perf')
        _make_run(os.path.join(self.tmp, self.svc_rel), with_html=False)

        app = create_app()
        app.config['ALLOW_RESULT_DELETION'] = True
        self.client = app.test_client()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _assert_optional_columns_pruned(self, body):
        # The p99 siblings matter most: a missing percentile row reads back as 0.0,
        # not None, so a p99 column left behind would look like a real measurement.
        column_keys = {column['key'] for column in body['summary_columns']}
        for key in _OPTIONAL_KEYS:
            self.assertNotIn(key, column_keys)
            for row in body['summary_rows']:
                self.assertNotIn(key, row['values'])
                self.assertNotIn(key, row['sample_counts'])

    def test_trace_without_global_model_preserves_mixed_history(self) -> None:
        path = 'trace_task/perf'
        directory = 'rate_-1.0_number_1000'
        _make_run(
            os.path.join(self.tmp, path),
            sub_name=directory,
            with_html=False,
            args={'dataset': 'workload_trace', 'model': None, 'number': 1000, 'max_tokens': 2048, 'parallel': -1},
        )
        params = {'root_path': self.tmp, 'path': path}
        listing = self.client.get('/api/v1/perf/list', query_string=params)
        self.assertEqual(listing.status_code, 200, listing.text)
        models = {run['path']: run['model'] for run in listing.json['runs']}
        self.assertEqual(models[self.cli_rel], 'my-model')
        self.assertEqual(models[path], 'workload_trace')
        detail = self.client.get('/api/v1/perf/detail', query_string=params)
        self.assertEqual(detail.status_code, 200, detail.text)
        self.assertEqual(detail.json['model'], models[path])
        self.assertEqual(detail.json['basic_info']['Model'], models[path])
        self.assertEqual(detail.json['configuration'], {'api': 'openai', 'dataset': 'workload_trace'})
        run = self.client.get('/api/v1/perf/runs', query_string=params).json['runs'][0]
        self.assertEqual(run['dir_name'], directory)
        self.assertEqual(run['number'], 2)
        self.assertNotIn('1000', run['name'])

    def test_list_finds_both_layouts(self):
        res = self.client.get('/api/v1/perf/list', query_string={'root_path': self.tmp})
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        paths = {r['path'] for r in body['runs']}
        self.assertIn(self.cli_rel, paths)
        self.assertIn(self.svc_rel, paths)
        self.assertEqual(body['total'], 2)
        cli_run = next(run for run in body['runs'] if run['path'] == self.cli_rel)
        self.assertEqual(cli_run['api_host'], 'dashscope.aliyuncs.com')
        self.assertEqual(cli_run['concurrency'], [1])

    def test_open_loop_run_without_fixed_rate_is_served(self):
        # `--open-loop` trace replay runs with --rate -1, so its sub-run is named rate_-1_number_<N>.
        rel = os.path.join('20260104_120000', 'trace-model')
        sub_name = 'rate_-1_number_2'
        _make_run(os.path.join(self.tmp, rel), with_html=False, sub_name=sub_name)
        _make_db(os.path.join(self.tmp, rel, sub_name), n_success=2, n_failed=0)
        query = {'root_path': self.tmp, 'path': rel, 'run': sub_name}

        listed = self.client.get('/api/v1/perf/list', query_string={'root_path': self.tmp}).get_json()
        self.assertIn(rel, {run['path'] for run in listed['runs']})

        runs = self.client.get('/api/v1/perf/runs', query_string=query).get_json()
        self.assertEqual([run['dir_name'] for run in runs['runs']], [sub_name])

        requests = self.client.get('/api/v1/perf/requests', query_string=query)
        self.assertEqual(requests.status_code, 200)
        self.assertEqual(requests.get_json()['total'], 2)

        chart = self.client.get('/api/v1/perf/chart', query_string={**query, 'chart_type': 'req_latency'})
        self.assertEqual(chart.status_code, 200)

    def test_detail_returns_summary_fields(self):
        res = self.client.get('/api/v1/perf/detail', query_string={'root_path': self.tmp, 'path': self.cli_rel})
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body['model'], 'my-model')
        self.assertIn('summary_columns', body)
        self.assertIn('summary_rows', body)
        self.assertEqual(body['summary_columns'][0], {
            'key': 'concurrency', 'label': 'Conc.', 'semantics': None
        })
        latency = next(column for column in body['summary_columns'] if column['key'] == 'avg_latency')
        self.assertEqual(latency['label'], 'Avg Lat.(s)')
        self.assertEqual(latency['semantics']['semantic_id'], 'perf.latency.seconds')
        self.assertIsInstance(body['summary_rows'][0]['values']['avg_latency'], (int, float))
        self.assertEqual(body['summary_rows'][0]['sample_counts']['avg_latency'], self.n_success)
        self.assertEqual(body['summary_rows'][0]['sample_counts']['p99_ttft'], self.n_success)
        self.assertEqual(body['summary_rows'][0]['sample_counts']['success_rate'], self.n_total)
        # Row values mirror the pruned columns exactly and never carry None for
        # metrics this non-PD run did not measure.
        values = body['summary_rows'][0]['values']
        column_keys = {column['key'] for column in body['summary_columns']}
        self.assertEqual(set(values), column_keys)
        self.assertNotIn(None, list(values.values()))
        self._assert_optional_columns_pruned(body)
        self.assertEqual(body['total_requests'], 2)
        self.assertNotIn('summary_sample_counts', body)
        self.assertNotIn('metric_semantics', body)
        self.assertEqual(body['num_runs'], 1)
        self.assertEqual(body['basic_info']['API Host'], 'dashscope.aliyuncs.com')

    def test_summary_preserves_each_runs_duration_in_api_and_html(self) -> None:
        import re
        from pathlib import Path
        from types import SimpleNamespace

        from evalscope.perf.utils.report.generate_report import gen_perf_html_report

        for api_type in ('openai', 'openai_embedding'):
            with self.subTest(api=api_type):
                rel = os.path.join('durations', api_type)
                run_dir = os.path.join(self.tmp, rel)
                for parallel, duration in enumerate((12.5, 0.0, None, float('nan'), float('inf'), -1.0), start=1):
                    _make_run(
                        run_dir,
                        with_html=False,
                        sub_name=f'parallel_{parallel}_number_2',
                        args={'api': api_type},
                        summary_values={} if duration is None else {'Test Duration (s)': duration},
                    )

                response = self.client.get('/api/v1/perf/detail', query_string={'root_path': self.tmp, 'path': rel})
                self.assertEqual(response.status_code, 200)
                body = response.get_json()
                columns = body['summary_columns']
                duration_column = next(column for column in columns if column['key'] == 'time_taken')
                self.assertEqual(duration_column['label'], 'Test Duration (s)')
                self.assertEqual(duration_column['semantics']['raw_unit'], 's')
                self.assertEqual(duration_column['semantics']['kind'], 'diagnostic')
                self.assertEqual(
                    [row['values']['time_taken'] for row in body['summary_rows']], [12.5, 0.0, None, None, None, None]
                )
                self.assertEqual([row['sample_counts']['time_taken'] for row in body['summary_rows']], [1, 1, 0, 0, 0, 0])

                report = gen_perf_html_report(run_dir, {}, SimpleNamespace(api=api_type))
                html = Path(report).read_text(encoding='utf-8')
                table = next(table for table in re.findall(r'<table>(.*?)</table>', html, re.S)
                             if '<th>Test Duration (s)</th>' in table)
                column_index = re.findall(r'<th>(.*?)</th>', table).index('Test Duration (s)')
                cells = re.findall(r'<td class="num-cell">([^<]*)</td>', table)
                self.assertEqual(cells[column_index::len(columns)], ['12.5', '0', '—', '—', '—', '—'])

    def test_summary_omits_unrecorded_durations(self) -> None:
        response = self.client.get('/api/v1/perf/detail', query_string={'root_path': self.tmp, 'path': self.cli_rel})
        body = response.get_json()
        self.assertNotIn('time_taken', {column['key'] for column in body['summary_columns']})
        self.assertNotIn('time_taken', body['summary_rows'][0]['values'])

    def test_history_report_refreshes_before_duration_column(self) -> None:
        from pathlib import Path

        run_dir = os.path.join(self.tmp, self.cli_rel)
        _make_run(run_dir, with_html=False, summary_values={'Test Duration (s)': 12.5})
        Path(run_dir, 'perf_report.html').write_text(
            '<!DOCTYPE html>\n<!-- evalscope-perf-render:v3 -->\n<html>old report</html>', encoding='utf-8'
        )
        response = self.client.get('/api/v1/perf/history/report', query_string={'root_path': self.tmp, 'path': self.cli_rel})
        self.assertEqual(response.status_code, 200)
        self.assertIn('<th>Test Duration (s)</th>', response.get_data(as_text=True))
        self.assertIn('<td class="num-cell">12.5</td>', response.get_data(as_text=True))

    def test_decision_reports_use_input_metrics_without_generation_timings(self) -> None:
        for api_type in ('systemone', 'autotrust'):
            with self.subTest(api=api_type):
                _write_json(
                    os.path.join(self.tmp, self.cli_rel, 'parallel_1_number_2', 'benchmark_args.json'),
                    {'model': 'my-model', 'api': api_type, 'dataset': 'line_by_line'},
                )
                query = {'root_path': self.tmp, 'path': self.cli_rel}
                response = self.client.get('/api/v1/perf/detail', query_string=query)
                self.assertEqual(response.status_code, 200)
                body = response.get_json()
                columns = {column['key'] for column in body['summary_columns']}
                self.assertIn('input_token_throughput', columns)
                self.assertIn('Total Input Tokens', body['basic_info'])
                self.assertNotIn('Total Output Tokens', body['basic_info'])
                self.assertNotIn('avg_ttft', columns)
                self.assertNotIn('p99_tpot', columns)
                self.assertNotIn('output_token_throughput', columns)
                self.assertFalse(body['is_embedding'])
                for chart_type in ('ttft', 'tpot', 'req_ttft_tpot', 'percentile_token'):
                    chart = self.client.get('/api/v1/perf/chart', query_string={**query, 'chart_type': chart_type})
                    self.assertEqual(chart.status_code, 404)

    def test_decision_html_uses_the_same_metric_mode_as_the_web_archive(self) -> None:
        from pathlib import Path
        from types import SimpleNamespace

        from evalscope.perf.utils.report.generate_report import gen_perf_html_report

        run_dir = os.path.join(self.tmp, self.cli_rel)
        _write_json(
            os.path.join(run_dir, 'parallel_1_number_2', 'benchmark_summary.json'),
            {'Total Requests': 2, 'Success Requests': 2, 'Request Rate (req/s)': -1},
        )
        for api_type in ('systemone', 'autotrust'):
            with self.subTest(api=api_type):
                _write_json(
                    os.path.join(run_dir, 'parallel_1_number_2', 'benchmark_args.json'),
                    {'model': 'my-model', 'api': api_type, 'dataset': 'line_by_line'},
                )
                report = Path(gen_perf_html_report(run_dir, {}, SimpleNamespace(api=api_type))).read_text()
                self.assertIn('Avg Inp.TPS', report)
                self.assertNotIn('data-i18n="TTFT"', report)
                self.assertNotIn('data-i18n="TPOT"', report)
                self.assertNotIn('data-i18n="card.percentile_curves_token_lat"', report)

    def test_detail_includes_pd_metrics_when_measured(self):
        pd_rel = os.path.join('20260103_120000', 'pd-model')
        _make_run(os.path.join(self.tmp, pd_rel), with_html=False, with_pd=True)
        res = self.client.get('/api/v1/perf/detail', query_string={'root_path': self.tmp, 'path': pd_rel})
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        column_keys = {column['key'] for column in body['summary_columns']}
        self.assertIn('avg_pd_handoff_latency', column_keys)
        values = body['summary_rows'][0]['values']
        self.assertEqual(values['avg_pd_handoff_latency'], 30.0)
        self.assertNotIn(None, list(values.values()))

    def test_detail_prunes_tpot_and_pd_columns_when_partially_measured(self):
        # Only one run measured PD handoff and TPOT, so omit both groups from the table.
        mixed_rel = os.path.join('20260104_120000', 'mixed-model')
        mixed_dir = os.path.join(self.tmp, mixed_rel)
        _make_run(
            mixed_dir,
            with_html=False,
            with_pd=True,
            sub_name='parallel_1_number_2',
            summary_values={'Avg TPOT (ms)': 30.0},
        )
        _make_run(mixed_dir, with_html=False, with_pd=False, sub_name='parallel_2_number_4')
        res = self.client.get('/api/v1/perf/detail', query_string={'root_path': self.tmp, 'path': mixed_rel})
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        column_keys = {column['key'] for column in body['summary_columns']}
        self.assertNotIn('avg_pd_handoff_latency', column_keys)
        self.assertEqual(len(body['summary_rows']), 2)
        for row in body['summary_rows']:
            self.assertEqual(set(row['values']), column_keys)
            self.assertNotIn(None, list(row['values'].values()))
        self._assert_optional_columns_pruned(body)

    def test_detail_keeps_measured_zero_tpot_in_a_sweep(self) -> None:
        run_dir = os.path.join(self.tmp, self.svc_rel)
        for parallel, avg, p99 in [(1, 0.0, 0.0), (2, 10.0, 15.0)]:
            name = f'parallel_{parallel}_number_2'
            _make_run(run_dir, with_html=False, sub_name=name, summary_values={'Avg TPOT (ms)': avg})
            _write_json(os.path.join(run_dir, name, 'benchmark_percentile.json'), [
                {'Percentiles': '99%', 'TPOT (ms)': p99},
            ])
        response = self.client.get('/api/v1/perf/detail', query_string={'root_path': self.tmp, 'path': self.svc_rel})
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertTrue({'avg_tpot', 'p99_tpot'} <= {col['key'] for col in body['summary_columns']})
        rows = [row['values'] for row in body['summary_rows']]
        self.assertEqual(sorted((row['avg_tpot'], row['p99_tpot']) for row in rows), [(0.0, 0.0), (10.0, 15.0)])

    def test_detail_includes_itl_and_decode_columns(self) -> None:
        path = 'generation-itl-decode'
        run_dir = os.path.join(self.tmp, path)
        _make_run(
            run_dir,
            with_html=False,
            sub_name='parallel_1_number_2',
            summary_values={'Avg TPOT (ms)': 20.0, 'Avg ITL (ms)': 18.0},
        )
        response = self.client.get('/api/v1/perf/detail', query_string={'root_path': self.tmp, 'path': path})
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        columns = {column['key']: column for column in body['summary_columns']}
        self.assertIn('avg_itl', columns)
        self.assertIn('decode_throughput', columns)
        self.assertEqual(columns['decode_throughput']['label'], 'Decode (tok/s) @ Avg TPOT')
        self.assertEqual(columns['decode_throughput']['semantics']['semantic_id'], 'perf.throughput.tokens_per_second')
        self.assertEqual(columns['avg_itl']['semantics']['semantic_id'], 'perf.latency.milliseconds')
        values = body['summary_rows'][0]['values']
        self.assertEqual(values['avg_itl'], 18.0)
        self.assertEqual(values['decode_throughput'], 50.0)
        self.assertEqual(body['summary_rows'][0]['sample_counts']['decode_throughput'], 2)
        self.assertEqual(body['summary_rows'][0]['sample_counts']['avg_itl'], 2)

    def test_detail_prunes_decode_with_tpot_and_keeps_itl_partially_measured(self) -> None:
        path = 'partial-itl-decode'
        run_dir = os.path.join(self.tmp, path)
        _make_run(
            run_dir,
            with_html=False,
            sub_name='parallel_1_number_2',
            summary_values={'Avg TPOT (ms)': 20.0, 'Avg ITL (ms)': 18.0},
        )
        _make_run(run_dir, with_html=False, sub_name='parallel_2_number_2')
        response = self.client.get('/api/v1/perf/detail', query_string={'root_path': self.tmp, 'path': path})
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        column_keys = {column['key'] for column in body['summary_columns']}
        # TPOT was not recorded by every run, so the TPOT group (decode included) is pruned.
        for key in ('avg_tpot', 'p99_tpot', 'decode_throughput'):
            self.assertNotIn(key, column_keys)
        # ITL was recorded by one run, so its column survives with a missing cell.
        self.assertIn('avg_itl', column_keys)
        rows = body['summary_rows']
        self.assertEqual([row['values']['avg_itl'] for row in rows], [18.0, None])
        self.assertEqual([row['sample_counts']['avg_itl'] for row in rows], [2, 0])

    def test_detail_treats_zero_itl_sentinel_as_missing(self) -> None:
        # Historical benchmark_summary.json files persisted 'Avg ITL (ms)': 0.0
        # for runs with no inter-token interval. The 0 ms value is a sentinel,
        # not a measurement, and must render as missing instead of a real 0 ms.
        path = 'zero-itl-sentinel'
        run_dir = os.path.join(self.tmp, path)
        _make_run(run_dir, with_html=False, summary_values={'Avg ITL (ms)': 0.0})
        response = self.client.get('/api/v1/perf/detail', query_string={'root_path': self.tmp, 'path': path})
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        column_keys = {column['key'] for column in body['summary_columns']}
        self.assertNotIn('avg_itl', column_keys)
        self.assertNotIn('avg_itl', body['summary_rows'][0]['values'])

    def test_detail_keeps_token_averages_per_sub_run(self) -> None:
        from evalscope.perf.utils.benchmark_util import MetricsAccumulator
        from evalscope.perf.utils.perf_constants import Metrics

        path = 'mixed-token-averages'
        run_dir = os.path.join(self.tmp, path)
        failed = MetricsAccumulator(concurrency=3, rate=-1, n_total=2).to_result().create_message(api_type='openai')
        for parallel, token_values in (
            (1, {Metrics.AVERAGE_INPUT_TOKENS_PER_REQUEST: 0.0, Metrics.AVERAGE_OUTPUT_TOKENS_PER_REQUEST: 300.0}),
            (2, {Metrics.AVERAGE_INPUT_TOKENS_PER_REQUEST: 250.0}),
            (3, failed),
        ):
            _make_run(
                run_dir,
                with_html=False,
                with_tokens=False,
                sub_name=f'parallel_{parallel}_number_2',
                summary_values={Metrics.NUMBER_OF_CONCURRENCY: parallel, Metrics.REQUEST_RATE: -1, **token_values},
                summary_payload=failed if parallel == 3 else None,
            )
        query = {'root_path': self.tmp, 'path': path}
        response = self.client.get('/api/v1/perf/detail', query_string=query)
        self.assertEqual(response.status_code, 200)
        rows = response.get_json()['summary_rows']
        tokens = ('avg_input_tokens', 'avg_output_tokens')
        self.assertEqual(
            [tuple(row['values'][key] for key in tokens) for row in rows], [(0.0, 300.0), (250.0, None), (None, None)]
        )
        self.assertEqual([tuple(row['sample_counts'][key] for key in tokens) for row in rows], [(2, 2), (2, 0), (0, 0)])
        self.assertIsNone(rows[2]['values']['avg_latency'])
        self.assertIsNone(rows[2]['values']['avg_ttft'])
        self.assertEqual(rows[2]['values']['success_rate'], 0.0)

    def test_all_failed_report_has_no_latency_measurement(self) -> None:
        from evalscope.perf.utils.benchmark_util import MetricsAccumulator

        path = 'all-failed'
        failed = MetricsAccumulator(concurrency=1, rate=-1, n_total=2).to_result().create_message(api_type='openai')
        _make_run(os.path.join(self.tmp, path), with_html=False, summary_payload=failed)
        query = {'root_path': self.tmp, 'path': path}
        response = self.client.get('/api/v1/perf/detail', query_string=query)
        self.assertEqual(response.status_code, 200)
        detail = response.get_json()
        self.assertNotIn('Lowest Latency', detail['best_config'])
        values = detail['summary_rows'][0]['values']
        self.assertFalse({'avg_input_tokens', 'avg_output_tokens'}.intersection(values))
        for metric, average in (('latency', 0.5), ('ttft', 100.0)):
            with self.subTest(metric=metric):
                single = self.client.get('/api/v1/perf/chart', query_string={**query, 'chart_type': metric})
                self.assertEqual(single.status_code, 200)
                traces, _ = _chart_figure(single.get_data(as_text=True))
                self.assertEqual(traces[0]['y'], [None])
                compare = self._compare([self.cli_rel, path], chart_type=metric)
                self.assertEqual(compare.status_code, 200)
                traces, _ = _chart_figure(compare.get_data(as_text=True))
                self.assertEqual([trace['y'] for trace in traces], [[average], [None]])

    def test_history_report_serves_existing_html(self):
        res = self.client.get('/api/v1/perf/history/report', query_string={'root_path': self.tmp, 'path': self.cli_rel})
        self.assertEqual(res.status_code, 200)
        self.assertIn(b'perf report', res.data)

    def test_path_traversal_is_rejected(self):
        res = self.client.get('/api/v1/perf/detail', query_string={'root_path': self.tmp, 'path': '../../etc'})
        self.assertEqual(res.status_code, 400)

    def test_chart_returns_plotly_html(self):
        pytest.importorskip('plotly')
        res = self.client.get(
            '/api/v1/perf/chart',
            query_string={
                'root_path': self.tmp,
                'path': self.cli_rel,
                'chart_type': 'latency'
            },
        )
        self.assertEqual(res.status_code, 200)
        self.assertIn('text/html', res.headers.get('Content-Type', ''))

    def test_runs_reports_request_count(self):
        res = self.client.get('/api/v1/perf/runs', query_string={'root_path': self.tmp, 'path': self.cli_rel})
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body['total'], 1)
        run = body['runs'][0]
        self.assertEqual(run['dir_name'], 'parallel_1_number_2')
        self.assertTrue(run['has_requests'])
        self.assertEqual(run['num_requests'], self.n_total)

    def test_requests_pagination_and_status_filter(self):
        base = {'root_path': self.tmp, 'path': self.cli_rel, 'run': 'parallel_1_number_2'}
        # First page of size 3 out of 7 total.
        res = self.client.get('/api/v1/perf/requests', query_string={**base, 'page': 1, 'page_size': 3})
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body['total'], self.n_total)
        self.assertEqual(len(body['rows']), 3)
        self.assertTrue(body['has_db'])
        self.assertEqual(body['rows'][0]['#'], 1)
        # Last page carries the remainder.
        res2 = self.client.get('/api/v1/perf/requests', query_string={**base, 'page': 3, 'page_size': 3})
        self.assertEqual(len(res2.get_json()['rows']), 1)
        # Status filter narrows the total (but has_db stays True).
        res3 = self.client.get('/api/v1/perf/requests', query_string={**base, 'status': 'failed'})
        self.assertEqual(res3.get_json()['total'], self.n_failed)
        self.assertTrue(res3.get_json()['has_db'])

    def test_request_usage_and_finish_do_not_change_success(self) -> None:
        from evalscope.perf.utils.db_util import encode_data

        run = 'parallel_1_number_2'
        chunks = [
            {'choices': [{'finish_reason': 'length', 'delta': {'content': 'private answer'}}]},
            {'choices': [], 'usage': {'completion_tokens_details': {'reasoning_tokens': 15, 'text_tokens': 4}}},
        ]
        zero = {'choices': [{'finish_reason': 'stop'}], 'usage': {'completion_tokens_details': {'reasoning_tokens': 0}}}
        with sqlite3.connect(os.path.join(self.tmp, self.cli_rel, run, 'benchmark_data.db')) as db:
            db.execute('ALTER TABLE result ADD COLUMN response_messages TEXT')
            db.executemany('UPDATE result SET response_messages = ? WHERE rowid = ?', [
                (encode_data(chunks), 1), (encode_data(zero), 2), ('invalid', 3), (encode_data([ValueError]), 4),
                (encode_data([{'type': 'message_delta', 'delta': {'stop_reason': 'max_tokens'}}]), 5),
            ])
        params = {'root_path': self.tmp, 'path': self.cli_rel, 'run': run, 'status': 'success'}
        body = self.client.get('/api/v1/perf/requests', query_string=params).get_json()
        self.assertEqual(body['total'], self.n_success)
        rows = body['rows']
        self.assertEqual(rows[0]['Success'], 'OK')
        self.assertEqual(rows[0]['Finish'], 'length')
        self.assertEqual(rows[0]['Completion'], 20)
        self.assertEqual(rows[0]['Reasoning'], 15)
        self.assertEqual(rows[0]['Text'], 4)
        self.assertNotIn('private answer', json.dumps(body))
        self.assertEqual(rows[1]['Finish'], 'stop')
        self.assertEqual(rows[1]['Reasoning'], 0)
        self.assertIsNone(rows[1]['Text'])
        self.assertTrue(all(row['Finish'] is None and row['Reasoning'] is None for row in rows[2:4]))
        self.assertEqual(rows[4]['Finish'], 'length')

    def test_requests_rejects_unknown_run(self):
        res = self.client.get(
            '/api/v1/perf/requests',
            query_string={
                'root_path': self.tmp,
                'path': self.cli_rel,
                'run': 'not_a_run'
            },
        )
        self.assertEqual(res.status_code, 404)

    def test_metadata_only_load_skips_requests(self):
        from evalscope.perf.utils.report.perf_data import RunLoader
        run_dir = os.path.join(self.tmp, self.cli_rel)
        runs = RunLoader.load_all(run_dir, with_requests=False)
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0].requests, [])
        sub = os.path.join(run_dir, 'parallel_1_number_2')
        self.assertEqual(RunLoader.count_requests(sub), self.n_total)
        recs, total = RunLoader.query_requests(sub, offset=0, limit=3)
        self.assertEqual(total, self.n_total)
        self.assertEqual(len(recs), 3)
        failed, failed_total = RunLoader.query_requests(sub, status='failed', offset=0, limit=100)
        self.assertEqual(failed_total, self.n_failed)
        self.assertTrue(all(not r.success for r in failed))

    def test_list_includes_token_fields(self):
        res = self.client.get('/api/v1/perf/list', query_string={'root_path': self.tmp})
        self.assertEqual(res.status_code, 200)
        cli_run = next(run for run in res.get_json()['runs'] if run['path'] == self.cli_rel)
        self.assertEqual(cli_run['avg_input_tokens'], 10000.0)
        self.assertEqual(cli_run['avg_output_tokens'], 300.0)

    def test_list_omits_missing_token_fields(self):
        legacy_rel = os.path.join('20260102_120000', 'legacy-model')
        _make_run(os.path.join(self.tmp, legacy_rel), with_html=False, with_tokens=False)

        res = self.client.get('/api/v1/perf/list', query_string={'root_path': self.tmp})
        self.assertEqual(res.status_code, 200)
        legacy_run = next(run for run in res.get_json()['runs'] if run['path'] == legacy_rel)
        self.assertNotIn('avg_input_tokens', legacy_run)
        self.assertNotIn('avg_output_tokens', legacy_run)

    def test_delete_run(self):
        res = self.client.delete('/api/v1/perf/run', query_string={'root_path': self.tmp, 'path': self.svc_rel})
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertTrue(body['success'])
        self.assertEqual(body['path'], self.svc_rel)
        self.assertFalse(os.path.isdir(os.path.join(self.tmp, self.svc_rel)))
        # The now-empty task_id parent directory is pruned as well.
        self.assertFalse(os.path.isdir(os.path.join(self.tmp, 'task_abc')))
        # The outputs root itself is never removed.
        self.assertTrue(os.path.isdir(self.tmp))
        # The deleted run no longer shows up in the list.
        res2 = self.client.get('/api/v1/perf/list', query_string={'root_path': self.tmp})
        paths = {run['path'] for run in res2.get_json()['runs']}
        self.assertNotIn(self.svc_rel, paths)
        self.assertIn(self.cli_rel, paths)

    def test_delete_rejects_traversal_and_non_run_dirs(self):
        # Path traversal outside the root is rejected.
        res = self.client.delete('/api/v1/perf/run', query_string={'root_path': self.tmp, 'path': '../../etc'})
        self.assertEqual(res.status_code, 400)
        # A directory that is not a perf run (the task_id parent) is rejected.
        res2 = self.client.delete('/api/v1/perf/run', query_string={'root_path': self.tmp, 'path': 'task_abc'})
        self.assertEqual(res2.status_code, 400)
        self.assertTrue(os.path.isdir(os.path.join(self.tmp, 'task_abc')))
        # Missing path is rejected.
        res3 = self.client.delete('/api/v1/perf/run', query_string={'root_path': self.tmp})
        self.assertEqual(res3.status_code, 400)

    def test_delete_rejects_running_task(self):
        from unittest import mock
        with mock.patch('evalscope.service.blueprints.perf.active_task_ids', return_value={'task_abc'}):
            res = self.client.delete('/api/v1/perf/run', query_string={'root_path': self.tmp, 'path': self.svc_rel})
        self.assertEqual(res.status_code, 409)
        self.assertTrue(os.path.isdir(os.path.join(self.tmp, self.svc_rel)))

    def _compare(self, rel_paths: list[str], **params):
        query = {'root_path': self.tmp, 'paths': ';'.join(rel_paths), 'chart_type': 'latency'}
        query.update(params)
        return self.client.get('/api/v1/perf/compare/chart', query_string=query)

    def _make_input_length_run(
        self,
        rel: str,
        length: int = 1024,
        *,
        sub_name: str = 'parallel_1_number_2',
        args: dict | None = None,
    ) -> None:
        run_args = {
            'dataset': 'random',
            'min_prompt_length': length,
            'max_prompt_length': length,
            'rate': -1,
        }
        if args:
            run_args.update(args)
        _make_run(os.path.join(self.tmp, rel), with_html=False, sub_name=sub_name, args=run_args)

    def test_compare_chart_default_axis_is_backward_compatible(self):
        default = self._compare([self.cli_rel, self.svc_rel])
        explicit = self._compare([self.cli_rel, self.svc_rel], x_axis='workload')
        self.assertEqual(default.status_code, 200)
        self.assertEqual(default.data, explicit.data)
        traces, _ = _chart_figure(default.get_data(as_text=True))
        self.assertEqual(traces[0]['name'], 'R1 · my-model')
        self.assertIn(b'connectgaps', default.data)

        invalid = self._compare([self.cli_rel, self.svc_rel], x_axis='tokens')
        self.assertEqual(invalid.status_code, 400)
        self.assertIn('Unknown x_axis', invalid.get_json()['error'])

    def test_workload_chart_separates_concurrency_and_rate_axes(self):
        from evalscope.perf.utils.perf_constants import Metrics

        for path, sub, rate, latency in [
            ('closed', 'parallel_8_number_2', 4.0, 0.4),
            ('open', 'rate_8_number_2', 8.0, 0.8),
            ('mixed', 'parallel_8_number_2', 4.0, 0.4),
            ('mixed', 'rate_8_number_2', 8.0, 0.8),
        ]:
            _make_run(os.path.join(self.tmp, path), with_html=False, sub_name=sub,
                      summary_values={Metrics.REQUEST_RATE: rate, Metrics.AVERAGE_LATENCY: latency})

        for paths in (['closed', 'open'], ['open', 'closed'], ['mixed'], ['closed'], ['open']):
            with self.subTest(paths=paths):
                result = self._compare(paths)
                self.assertEqual(result.status_code, 200)
                traces, layout = _chart_figure(result.get_data(as_text=True))
                axes = {}
                for trace in traces:
                    self.assertEqual(trace['x'], [8])
                    self.assertEqual(trace.get('yaxis', 'y'), 'y')
                    axis = trace.get('xaxis', 'x').replace('x', 'xaxis', 1)
                    title = layout[axis]['title']['text']
                    run_id = trace['name'].split(' · ', 1)[0]
                    self.assertEqual(trace['hovertemplate'], f'%{{y}}<extra>{run_id}</extra>')
                    axes[trace['y'][0]] = title

                if paths in (['closed'], ['open']):
                    self.assertNotIn('xaxis2', layout)
                    self.assertEqual(axes, {0.4: 'Concurrency'} if paths == ['closed'] else {0.8: 'Rate (req/s)'})
                else:
                    self.assertEqual(axes, {0.4: 'Concurrency', 0.8: 'Rate (req/s)'})
                    self.assertEqual(layout['xaxis']['title']['text'], 'Concurrency')
                    self.assertEqual(layout['xaxis']['dtick'], 1)
                    self.assertLess(layout['xaxis']['domain'][1], layout['xaxis2']['domain'][0])
                    self.assertEqual(sum(trace.get('showlegend', True) for trace in traces), len(paths))

    def test_compare_chart_input_length_mode(self):
        rels = []
        for length in (4096, 1024, 8192, 2048):
            rel = f'input-{length}'
            self._make_input_length_run(rel, length)
            rels.append(rel)

        response = self._compare(rels, x_axis='input_length')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Configured input length', response.data)
        self.assertIn(b'C=1', response.data)
        traces, _ = _chart_figure(response.get_data(as_text=True))
        self.assertNotIn('R1 · my-model', [trace['name'] for trace in traces])

    def test_compare_chart_input_length_accepts_rate_limited_concurrency_run(self):
        self._make_input_length_run(
            'rated-closed-loop',
            1024,
            sub_name='parallel_8_number_16',
            args={'parallel': 8, 'rate': 10},
        )

        response = self._compare(['rated-closed-loop'], x_axis='input_length')

        self.assertEqual(response.status_code, 200)
        self.assertIn(b'C=8', response.data)

    def test_compare_chart_input_length_rejects_ineligible_runs(self):
        self._make_input_length_run('valid-input', 2048)
        cases = (
            ('non-random', {'dataset': 'openqa'}, 'parallel_1_number_2'),
            ('range-length', {'max_prompt_length': 2048}, 'parallel_1_number_2'),
            ('missing-length', {'min_prompt_length': None}, 'parallel_1_number_2'),
            ('open-loop', {}, 'rate_10_number_2'),
        )
        for name, args, sub_name in cases:
            with self.subTest(case=name):
                self._make_input_length_run(name, 1024, sub_name=sub_name, args=args)
                response = self._compare(['valid-input', name], x_axis='input_length')
                self.assertEqual(response.status_code, 400)

    def test_detail_exposes_mixed_sub_run_input_length_configuration(self):
        self._make_input_length_run('mixed-config', 1024)
        self._make_input_length_run('mixed-config', 2048, sub_name='parallel_2_number_2', args={'dataset': 'openqa'})
        response = self.client.get(
            '/api/v1/perf/detail', query_string={'root_path': self.tmp, 'path': 'mixed-config'}
        )

        self.assertEqual(response.status_code, 200)
        configuration = response.get_json()['configuration']
        self.assertEqual(configuration['dataset'], 'random, openqa')
        self.assertEqual(configuration['min_prompt_length'], '1024, 2048')
        self.assertEqual(configuration['max_prompt_length'], '1024, 2048')

        self._make_input_length_run('consistent-config', 1024)
        self._make_input_length_run('consistent-config', 1024, sub_name='parallel_2_number_2')
        response = self.client.get(
            '/api/v1/perf/detail', query_string={'root_path': self.tmp, 'path': 'consistent-config'}
        )
        self.assertEqual(response.get_json()['configuration']['min_prompt_length'], '1024')

    def test_compare_chart_input_length_rejects_duplicate_and_inconsistent_points(self):
        self._make_input_length_run('duplicate-a', 1024)
        self._make_input_length_run('duplicate-b', 1024)
        duplicate = self._compare(['duplicate-a', 'duplicate-b'], x_axis='input_length')
        self.assertEqual(duplicate.status_code, 400)
        self.assertIn('Duplicate input-length and concurrency', duplicate.get_json()['error'])

        self._make_input_length_run('inconsistent', 1024)
        self._make_input_length_run('inconsistent', 2048, sub_name='parallel_2_number_2')
        inconsistent = self._compare(['inconsistent', 'duplicate-a'], x_axis='input_length')
        self.assertEqual(inconsistent.status_code, 400)
        self.assertIn('inconsistent within', inconsistent.get_json()['error'])

    def test_compare_chart_input_length_preserves_input_only_rules(self):
        self._make_input_length_run('decision-input', 1024, args={'api': 'systemone'})
        self._make_input_length_run('decision-reference', 2048, args={'api': 'systemone'})
        latency = self._compare(['decision-input', 'decision-reference'], x_axis='input_length')
        self.assertEqual(latency.status_code, 200)
        ttft = self._compare(['decision-input', 'decision-reference'], x_axis='input_length', chart_type='ttft')
        self.assertEqual(ttft.status_code, 404)


if __name__ == '__main__':
    unittest.main()

import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from evalscope.perf.arguments import Arguments
from evalscope.perf.main import run_multi_benchmark
from evalscope.perf.utils.perf_constants import Metrics
from evalscope.perf.utils.perf_models import BenchmarkSummary, PercentileResult, RunData
from evalscope.perf.utils.report.generate_report import gen_perf_html_report
from evalscope.perf.utils.report.perf_data import RunLoader
from evalscope.perf.utils.report.summary import (
    build_recommendations,
    build_summary_table,
    format_summary_rows,
    has_mixed_prompt_lengths,
)
from evalscope.perf.utils.rich_display import print_summary


class TestPerfDashboardSweeps(unittest.TestCase):
    def test_prompt_length_sweep_arguments_validation(self):
        args = Arguments(
            model='qwen',
            parallel=[1, 4],
            number=[10, 40],
            max_prompt_length='1024, 4096',
            min_prompt_length='1024, 4096',
        )
        self.assertEqual(args.prompt_length_pairs(), [(1024, 1024), (4096, 4096)])

        broadcast_args = Arguments(
            model='qwen',
            parallel=[1, 4],
            number=[10, 40],
            max_prompt_length=[1024, 4096],
        )
        self.assertEqual(broadcast_args.prompt_length_pairs(), [(0, 1024), (0, 4096)])

        for low, high in [([512, 2048], [1024, 1024]), ([1, 2], [3, 4, 5]), (0, []), (0, [4, 4]), (-1, 4)]:
            with self.subTest(low=low, high=high), self.assertRaises(ValueError):
                Arguments(model='qwen', min_prompt_length=low, max_prompt_length=high)

    def test_run_multi_benchmark_cartesian_product_prompt_lengths(self):
        args = Arguments(
            model='qwen',
            parallel=[1, 4],
            number=[10, 40],
            max_prompt_length=[1024, 4096],
            min_prompt_length=[1024, 4096],
            sleep_interval=0,
        )
        recorded = []

        def fake_run_one(run_args, output_path=None):
            recorded.append((
                os.path.basename(output_path),
                run_args.parallel,
                run_args.number,
                run_args.min_prompt_length,
                run_args.max_prompt_length,
            ))
            return {'run': {}}

        with tempfile.TemporaryDirectory() as tmp:
            with patch('evalscope.perf.main.run_one_benchmark', side_effect=fake_run_one), patch(
                'evalscope.perf.main.print_summary'
            ):
                run_multi_benchmark(args, output_path=tmp)

        self.assertEqual(
            recorded,
            [
                ('parallel_1_number_10_prompt_1024', 1, 10, 1024, 1024),
                ('parallel_1_number_10_prompt_4096', 1, 10, 4096, 4096),
                ('parallel_4_number_40_prompt_1024', 4, 40, 1024, 1024),
                ('parallel_4_number_40_prompt_4096', 4, 40, 4096, 4096),
            ],
        )
        self.assertEqual(args.min_prompt_length, [1024, 4096])
        self.assertEqual(args.max_prompt_length, [1024, 4096])

    def test_open_loop_prompt_sweep(self):
        args = Arguments(model='qwen', open_loop=True, rate=[2], number=[1], max_prompt_length=[64, 128], sleep_interval=0)
        with tempfile.TemporaryDirectory() as tmp, patch('evalscope.perf.main.print_summary'), patch(
            'evalscope.perf.main.run_one_benchmark', return_value={'run': {}}
        ):
            results = run_multi_benchmark(args, output_path=tmp)
        self.assertEqual(set(results), {'rate_2.0_number_1_prompt_0_64', 'rate_2.0_number_1_prompt_0_128'})

    def _prompt_runs(self) -> list[RunData]:
        runs = []
        for parallel, prompt_len, duration in [(1, 1024, 12.5), (1, 4096, 28.0)]:
            summary = BenchmarkSummary.from_dict({
                Metrics.TIME_TAKEN_FOR_TESTS: duration,
                Metrics.NUMBER_OF_CONCURRENCY: parallel,
                Metrics.REQUEST_RATE: -1,
                Metrics.TOTAL_REQUESTS: 10,
                Metrics.SUCCEED_REQUESTS: 10,
                Metrics.REQUEST_THROUGHPUT: 2.0,
                Metrics.AVERAGE_LATENCY: 0.1 if prompt_len == 1024 else 0.5,
            })
            runs.append(
                RunData(
                    dir_name=f'parallel_{parallel}_number_10_prompt_{prompt_len}',
                    parallel=parallel,
                    number=10,
                    rate=None,
                    summary=summary,
                    percentiles=PercentileResult(rows=[]),
                    args={'max_prompt_length': prompt_len, 'min_prompt_length': prompt_len},
                )
            )

        return runs

    def test_prompt_lengths_in_console_and_saved_summary(self):
        runs = self._prompt_runs()
        results = {run.dir_name: {'metrics': run.summary} for run in runs}
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as console:
            print_summary(results, Arguments(model='qwen', outputs_dir=tmp))
            saved = (Path(tmp) / 'performance_summary.txt').read_text()
        for report in (console.getvalue(), saved):
            self.assertIn('Prompt length: 1024', report)
            self.assertIn('Prompt length: 4096', report)

    def test_mixed_ranges_do_not_imply_a_load_trend(self):
        runs = self._prompt_runs()
        for order in (runs, runs[::-1]):
            self.assertEqual(build_recommendations(order), [])

    def test_same_range_keeps_load_recommendations(self):
        first, second = self._prompt_runs()
        second.parallel = 4
        second.dir_name = 'parallel_4_number_10_prompt_1024'
        second.args = first.args
        self.assertTrue(build_recommendations([first, second]))

    def test_missing_archived_prompt_lengths(self):
        runs = self._prompt_runs()
        runs[0].args = {}
        columns, rows = build_summary_table(runs, is_embedding_flag=False)
        formatted = format_summary_rows(columns, rows)
        for i, column in enumerate(columns):
            if column['key'] in ('min_prompt_length', 'max_prompt_length'):
                self.assertEqual([row[i] for row in formatted], ['—', '4096'])

    def test_summary_table_includes_prompt_length_and_duration_for_sweeps(self):
        columns, rows = build_summary_table(self._prompt_runs(), is_embedding_flag=False)
        keys = [c['key'] for c in columns]
        self.assertIn('concurrency', keys)
        self.assertIn('min_prompt_length', keys)
        self.assertIn('max_prompt_length', keys)
        self.assertIn('time_taken', keys)
        self.assertEqual([r['values']['max_prompt_length'] for r in rows], [1024, 4096])
        self.assertEqual([r['values']['time_taken'] for r in rows], [12.5, 28.0])

    def test_legacy_archive_mixed_prompt_bounds_without_dir_suffix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            specs = [
                ('parallel_1_number_10', 10, 1024, 0.1, 12.5),
                ('parallel_1_number_11', 11, 4096, 0.5, 28.0),
            ]
            for dir_name, number, prompt_len, avg_lat, duration in specs:
                sub = root / dir_name
                sub.mkdir()
                (sub / 'benchmark_summary.json').write_text(
                    json.dumps({
                        Metrics.TIME_TAKEN_FOR_TESTS: duration,
                        Metrics.NUMBER_OF_CONCURRENCY: 1,
                        Metrics.REQUEST_RATE: -1,
                        Metrics.TOTAL_REQUESTS: number,
                        Metrics.SUCCEED_REQUESTS: number,
                        Metrics.REQUEST_THROUGHPUT: 2.0,
                        Metrics.AVERAGE_LATENCY: avg_lat,
                    }),
                    encoding='utf-8',
                )
                (sub / 'benchmark_percentile.json').write_text('[]', encoding='utf-8')
                (sub / 'benchmark_args.json').write_text(
                    json.dumps({
                        'api': 'openai',
                        'model': 'qwen',
                        'dataset': 'random',
                        'min_prompt_length': prompt_len,
                        'max_prompt_length': prompt_len,
                    }),
                    encoding='utf-8',
                )

            runs = RunLoader.load_all(tmp, with_requests=False)
            self.assertEqual([run.dir_name for run in runs], ['parallel_1_number_10', 'parallel_1_number_11'])
            self.assertTrue(has_mixed_prompt_lengths(runs))
            for order in (runs, runs[::-1]):
                self.assertEqual(build_recommendations(order), [])

            columns, rows = build_summary_table(runs, is_embedding_flag=False)
            formatted = format_summary_rows(columns, rows)
            for key in ('min_prompt_length', 'max_prompt_length'):
                col_idx = next(i for i, col in enumerate(columns) if col['key'] == key)
                self.assertEqual([row[col_idx] for row in formatted], ['1024', '4096'])

            report_path = gen_perf_html_report(tmp, {}, Arguments(model='qwen', api='openai'))
            html = Path(report_path).read_text(encoding='utf-8')
            self.assertNotIn('data-tabgroup="latency"', html)
            self.assertNotIn('data-tabgroup="throughput"', html)
            self.assertIn('Min Prompt Length', html)
            self.assertIn('Max Prompt Length', html)
            self.assertIn('1024', html)
            self.assertIn('4096', html)
            self.assertIn('Parallel 1 / Number 10', html)
            self.assertIn('Parallel 1 / Number 11', html)

    def test_prompt_bounds_fallback_to_directory_suffix_when_args_missing(self):
        runs = self._prompt_runs()
        for run in runs:
            run.args = {}
        self.assertTrue(has_mixed_prompt_lengths(runs))

        first, second = self._prompt_runs()
        first.dir_name = 'parallel_1_number_10_prompt_0_32'
        first.args = {'min_prompt_length': 0, 'max_prompt_length': 32}
        second.dir_name = 'parallel_4_number_40_prompt_0_32'
        second.parallel = 4
        second.args = {}
        self.assertFalse(has_mixed_prompt_lengths([first, second]))

        legacy_a, legacy_b = self._prompt_runs()
        legacy_a.dir_name = 'parallel_1_number_10'
        legacy_b.dir_name = 'parallel_4_number_40'
        legacy_b.parallel = 4
        legacy_a.args = {'min_prompt_length': 0, 'max_prompt_length': 131072}
        legacy_b.args = {'min_prompt_length': 0, 'max_prompt_length': 131072}
        self.assertFalse(has_mixed_prompt_lengths([legacy_a, legacy_b]))
        self.assertTrue(build_recommendations([legacy_a, legacy_b]))

    def test_prompt_length_sweep_rejects_inputs_bypassing_length_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            json_obj_path = Path(tmp) / 'replay_obj.jsonl'
            json_obj_path.write_text('{"messages":[{"role":"user","content":"ok"}]}\n', encoding='utf-8')
            json_arr_path = Path(tmp) / 'replay_arr.jsonl'
            json_arr_path.write_text('[{"role":"user","content":"ok"}]\n', encoding='utf-8')
            plain_path = Path(tmp) / 'plain.txt'
            plain_path.write_text('hello world\nsecond prompt\n', encoding='utf-8')

            for bad_path in (json_obj_path, json_arr_path):
                with self.subTest(bad_path=bad_path.name):
                    with self.assertRaises(ValueError):
                        Arguments(
                            model='qwen',
                            dataset='line_by_line',
                            dataset_path=str(bad_path),
                            min_prompt_length=[64, 256],
                            max_prompt_length=[64, 256],
                        )

            # Mutated dataset_path after construction is also rejected before running.
            post_args = Arguments(
                model='qwen',
                dataset='line_by_line',
                min_prompt_length=[64, 256],
                max_prompt_length=[64, 256],
                sleep_interval=0,
            )
            post_args.dataset_path = str(json_obj_path)
            with patch('evalscope.perf.main.run_one_benchmark') as mock_run_one:
                with self.assertRaises(ValueError):
                    run_multi_benchmark(post_args, output_path=tmp)
            mock_run_one.assert_not_called()

            # Single-run JSON replay and plain-text sweeps remain allowed.
            single_json = Arguments(
                model='qwen',
                dataset='line_by_line',
                dataset_path=str(json_obj_path),
                min_prompt_length=64,
                max_prompt_length=64,
            )
            self.assertEqual(single_json.prompt_length_pairs(), [(64, 64)])
            plain_sweep = Arguments(
                model='qwen',
                dataset='line_by_line',
                dataset_path=str(plain_path),
                min_prompt_length=[64, 256],
                max_prompt_length=[64, 256],
            )
            self.assertEqual(plain_sweep.prompt_length_pairs(), [(64, 64), (256, 256)])

        # Fixed --prompt bypasses dataset length filtering.
        with self.assertRaises(ValueError):
            Arguments(
                model='qwen',
                prompt='hello',
                min_prompt_length=[64, 256],
                max_prompt_length=[64, 256],
            )

        # target_input_len overrides min/max_prompt_length.
        with self.assertRaises(ValueError):
            Arguments(
                model='qwen',
                dataset='openqa',
                dataset_args={'target_input_len': 128},
                min_prompt_length=[64, 256],
                max_prompt_length=[64, 256],
            )

        # Datasets that do not enforce min/max_prompt_length cannot run length sweeps.
        for dataset in (
            'workload_trace',
            'custom_multi_turn',
            'speed_benchmark',
            'open_decisions',
            'trie_agentic_coding',
            'rerank',
        ):
            with self.subTest(dataset=dataset), self.assertRaises(ValueError):
                Arguments(
                    model='qwen',
                    dataset=dataset,
                    dataset_path='dummy.jsonl',
                    tokenizer_path='dummy-tok',
                    min_prompt_length=[64, 256],
                    max_prompt_length=[64, 256],
                )

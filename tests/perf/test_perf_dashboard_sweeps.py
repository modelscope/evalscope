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
from evalscope.perf.utils.report.summary import build_recommendations, build_summary_table, format_summary_rows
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

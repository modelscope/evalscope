import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from evalscope.perf.arguments import Arguments
from evalscope.perf.main import run_multi_benchmark
from evalscope.perf.utils.perf_constants import Metrics
from evalscope.perf.utils.perf_models import BenchmarkSummary, PercentileResult, RunData
from evalscope.perf.utils.report.summary import build_summary_table
from evalscope.service import perf_archive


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

        with self.assertRaises(ValueError):
            Arguments(
                model='qwen',
                parallel=[1],
                number=[10],
                min_prompt_length=[512, 2048],
                max_prompt_length=[1024, 1024],
            )

        with self.assertRaises(ValueError):
            Arguments(
                model='qwen',
                parallel=[1],
                number=[10],
                min_prompt_length=[100, 200],
                max_prompt_length=[512, 1024, 2048],
            )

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
            return {}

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

    def test_summary_table_includes_prompt_length_and_duration_for_sweeps(self):
        runs = []
        for parallel, prompt_len, duration in [(1, 1024, 12.5), (4, 4096, 28.0)]:
            summary = BenchmarkSummary.from_dict({
                Metrics.TIME_TAKEN_FOR_TESTS: duration,
                Metrics.NUMBER_OF_CONCURRENCY: parallel,
                Metrics.REQUEST_RATE: -1,
                Metrics.TOTAL_REQUESTS: 10,
                Metrics.SUCCEED_REQUESTS: 10,
                Metrics.REQUEST_THROUGHPUT: 2.0,
                Metrics.AVERAGE_LATENCY: 0.5,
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

        columns, rows = build_summary_table(runs, is_embedding_flag=False)
        keys = [c['key'] for c in columns]
        self.assertIn('concurrency', keys)
        self.assertIn('prompt_length', keys)
        self.assertIn('time_taken', keys)
        self.assertEqual([r['values']['prompt_length'] for r in rows], [1024, 4096])
        self.assertEqual([r['values']['time_taken'] for r in rows], [12.5, 28.0])

    def test_archive_recognizes_prompt_sweep_dirs_and_spec_acceptance_rates(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = os.path.join(tmp, 'exp')
            sub1 = os.path.join(run_dir, 'parallel_1_number_10_prompt_1024')
            sub2 = os.path.join(run_dir, 'parallel_4_number_10_prompt_4096')
            os.makedirs(sub1)
            os.makedirs(sub2)

            base_summary = {
                Metrics.TIME_TAKEN_FOR_TESTS: 5.0,
                Metrics.NUMBER_OF_CONCURRENCY: 1,
                Metrics.REQUEST_RATE: -1,
                Metrics.TOTAL_REQUESTS: 10,
                Metrics.SUCCEED_REQUESTS: 10,
            }
            with open(os.path.join(sub1, 'benchmark_summary.json'), 'w') as f:
                json.dump({**base_summary, Metrics.SPECULATIVE_ACCEPTANCE_RATES_PER_POSITION: [0.85, 0.62]}, f)
            with open(os.path.join(sub2, 'benchmark_summary.json'), 'w') as f:
                json.dump({**base_summary, Metrics.NUMBER_OF_CONCURRENCY: 4}, f)
            with open(os.path.join(sub1, 'benchmark_args.json'), 'w') as f:
                json.dump({'max_prompt_length': 1024, 'api': 'openai', 'model': 'm', 'dataset': 'random'}, f)
            with open(os.path.join(sub2, 'benchmark_args.json'), 'w') as f:
                json.dump({'max_prompt_length': 4096, 'api': 'openai', 'model': 'm', 'dataset': 'random'}, f)

            self.assertTrue(perf_archive.is_run_dir(run_dir))
            items = perf_archive.list_run_items(tmp, 'exp')
            self.assertEqual(len(items), 2)
            by_dir = {item['dir_name']: item for item in items}
            self.assertEqual(by_dir['parallel_1_number_10_prompt_1024']['spec_acceptance_rates'], [0.85, 0.62])
            self.assertIsNone(by_dir['parallel_4_number_10_prompt_4096']['spec_acceptance_rates'])
            self.assertIn('Prompt 1024', by_dir['parallel_1_number_10_prompt_1024']['name'])

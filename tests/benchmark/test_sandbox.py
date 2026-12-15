# Copyright (c) Alibaba, Inc. and its affiliates.
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from dotenv import dotenv_values

env = dotenv_values('.env')

from evalscope.config import TaskConfig
from evalscope.constants import EvalType, JudgeStrategy, OutputType
from evalscope.run import run_task
from evalscope.utils.io_utils import jsonl_to_list
from evalscope.utils.logger import get_logger
from tests.common import TestBenchmark

logger = get_logger()


class TestCodeBenchmark(TestBenchmark):
    """Benchmark evaluation test cases."""

    def setUp(self):
        """Setup common test configuration."""
        self.base_config = {
            'model': 'qwen3.8-flash',
            'api_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
            'api_key': env.get('DASHSCOPE_API_KEY'),
            'eval_type': EvalType.OPENAI_API,
            'eval_batch_size': 5,
            'limit': 5,
            'generation_config': {
                'max_tokens': 4096,
                'temperature': 0.0,
                'seed': 42,
                'parallel_tool_calls': True,
                'stream': True,
            },
            'judge': {
                'strategy': JudgeStrategy.AUTO,
                'models': {
                'model_id': 'qwen3.8-flash',
                'api_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
                'api_key': env.get('DASHSCOPE_API_KEY'),
                'generation_config': {
                    'temperature': 0.0,
                    'max_tokens': 4096,
                }
                },
            },
            'use_sandbox': True,
            'sandbox_type': 'docker',
            'debug': True,
        }

    def test_humaneval(self):
        """Test Humaneval dataset."""
        self._run_dataset_test('humaneval', limit=5, repeats=2)

    def test_humaneval_remote_sandbox(self):
        """Test Humaneval dataset with remote sandbox manager."""
        sandbox_manager_config = {'base_url': 'http://localhost:8000'}
        self._run_dataset_test('humaneval', limit=5, sandbox_manager_config=sandbox_manager_config)

    def test_humaneval_volcengine_sandbox(self):
        sandbox_type='volcengine'
        use_sandbox=True
        sandbox_manager_config={
            'base_url': 'http://127.0.0.1:8080',
        }
        self._run_dataset_test('humaneval', limit=5, sandbox_type=sandbox_type, use_sandbox=use_sandbox, sandbox_manager_config=sandbox_manager_config)

    def test_live_code_bench(self):
        """Test Live Code Bench dataset."""
        dataset_args = {
            'subset_list': ['v5'],
            'review_timeout': 6,
            'extra_params': {
                'start_date': '2024-08-01',
                'end_date': '2025-02-28'
            },
        }
        self._run_dataset_test('live_code_bench', limit=5, dataset_args=dataset_args, use_cache='outputs/20250918_200232', rerun_review=True)

    def test_live_code_bench_remote_sandbox(self):
        """Test Live Code Bench dataset."""
        dataset_args = {
            'subset_list': ['v5'],
            'review_timeout': 6,
            'extra_params': {
                'start_date': '2024-08-01',
                'end_date': '2025-02-28'
            },
        }
        sandbox_manager_config = {'base_url': 'http://localhost:8000'}
        self._run_dataset_test('live_code_bench', limit=20, dataset_args=dataset_args, sandbox_manager_config=sandbox_manager_config, use_cache='outputs/20250918_200232_2', rerun_review=True)

    def test_scicode(self):
        """Test SciCode dataset."""
        dataset_args = {
            'extra_params': {
                'provide_background': False
            }
        }

        self._run_dataset_test('scicode', dataset_args, repeats=2, limit=3, stream=True, rerun_review=True)

    def test_scicode_verified(self) -> None:
        """Test SciCode-Verified (problem 62: its first step is the inserted reference code)."""
        api_key = os.getenv('DASHSCOPE_API_KEY') or env.get('DASHSCOPE_API_KEY')
        if not api_key:
            self.skipTest('SciCode-Verified live smoke requires DASHSCOPE_API_KEY.')
        model = 'qwen3.8-flash'
        with TemporaryDirectory() as work_dir:
            config = TaskConfig(
                datasets=['scicode_verified'],
                dataset_args={'scicode_verified': {'extra_params': {'problem_ids': ['62']}}},
                model=model,
                api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
                api_key=api_key,
                eval_type=EvalType.OPENAI_API,
                generation_config={'max_tokens': 4096, 'temperature': 0, 'extra_body': {'enable_thinking': False}},
                sandbox={'enabled': True, 'engine': 'docker', 'pool_size': 1, 'default_config': {'network_enabled': False}},
                work_dir=work_dir,
                no_timestamp=True,
            )
            run_task(config)

            prediction, = jsonl_to_list(str(Path(work_dir) / 'predictions' / model / 'scicode_verified_default.jsonl'))
            review, = jsonl_to_list(str(Path(work_dir) / 'reviews' / model / 'scicode_verified_default.jsonl'))
            self.assertEqual(prediction['metadata']['problem_id'], '62')
            self.assertEqual(prediction['model_output']['choices'][0]['stop_reason'], 'stop')
            step_scores = review['sample_score']['score']['metadata']
            self.assertEqual(set(step_scores), {f'62.{step}' for step in range(2, 7)})
            self.assertTrue(all(step['per_env'] for step in step_scores.values()))

    def test_mbpp(self):
        """Test MBPP dataset."""
        dataset_args = {
            # 'metric_list': ['Pass@1']
        }
        self._run_dataset_test('mbpp', dataset_args, limit=20, debug=False)

    def test_multipl_e_mbpp(self):
        """Test MultiPL-E MBPP dataset."""
        dataset_args = {
            'subset_list': [
                'mbpp-cpp', # ok
                'mbpp-ts', # ok
                'mbpp-sh', # ok
                # 'mbpp-cs', # need x86_64 docker image
                'mbpp-go', # ok
                'mbpp-java', # ok
                'mbpp-lua', # ok
                'mbpp-js', # ok
                'mbpp-php', # ok
                'mbpp-pl', # ok
                'mbpp-rkt', # ok
                'mbpp-r', # ok
                'mbpp-rs', # ok
                'mbpp-scala', # ok
                'mbpp-swift', # ok
                'mbpp-rb', # ok
                'mbpp-d', # ok
                'mbpp-jl', # ok
        ],
        }
        self._run_dataset_test('multiple_mbpp', dataset_args, limit=10, use_cache='outputs/20251210_150606', rerun_review=True, debug=False, eval_batch_size=2)

    def test_multipl_e_humaneval(self):
        """Test MultiPL-E HumanEval dataset."""
        dataset_args = {
            'subset_list': [
                'humaneval-cpp', # ok
                'humaneval-ts', # ok
                'humaneval-sh', # ok
                'humaneval-cs', # need x86_64 docker image
                'humaneval-go', # ok
                'humaneval-java', # ok
                'humaneval-lua', # ok
                'humaneval-js', # ok
                'humaneval-php', # ok
                'humaneval-pl', # ok
                'humaneval-rkt', # ok
                'humaneval-r', # ok
                'humaneval-rs', # ok
                'humaneval-scala', # ok
                'humaneval-swift', # ok
                'humaneval-rb', # ok
                'humaneval-d', # ok
                'humaneval-jl', # ok
        ],
        }
        self._run_dataset_test('multiple_humaneval', dataset_args, limit=10, use_cache='outputs/20251212_102548', rerun_review=True, debug=False, eval_batch_size=2)

    def test_terminal_bench_v2(self):
        """Test Terminal-Bench v2 dataset."""
        dataset_args = {
            'extra_params': {
                # 'agent_name': 'oracle',
                'timeout_multiplier': 3
            },
        }
        self._run_dataset_test('terminal_bench_v2', dataset_args, limit=5, use_sandbox=False, rerun_review=True, model='qwen3-coder-plus', eval_batch_size=2)

    def test_terminal_bench_v2_1(self):
        """Test Terminal-Bench v2.1 dataset with environment_kwargs."""
        dataset_args = {
            'extra_params': {
                'timeout_multiplier': 3,
                'environment_kwargs': {'override_cpus': 2},
            },
        }
        self._run_dataset_test('terminal_bench_v2_1', dataset_args, limit=5, use_sandbox=False, rerun_review=True, model='qwen3-coder-plus', eval_batch_size=2)

    def test_humaneval_plus(self):
        """Test Humaneval+ dataset."""
        self._run_dataset_test('humaneval_plus', limit=10)

    def test_mbpp_plus(self):
        """Test MBPP+ dataset."""
        self._run_dataset_test('mbpp_plus', limit=10)

    def test_multipl_e_humaneval_volcengine_sandbox(self):
        sandbox_type='volcengine'
        use_sandbox=True
        sandbox_manager_config={
            'base_url': 'http://127.0.0.1:8080',
        }
        dataset_args = {
            'subset_list': [
                'humaneval-cpp', # ok
                # 'humaneval-ts', # ok
                # 'humaneval-sh', # ok
                # 'humaneval-cs', # need x86_64 docker image
                # 'humaneval-go', # ok
                # 'humaneval-java', # ok
                # 'humaneval-lua', # ok
                # 'humaneval-js', # ok
                # 'humaneval-php', # ok
                # 'humaneval-pl', # ok
                # 'humaneval-rkt', # ok
                # 'humaneval-r', # ok
                # 'humaneval-rs', # ok
                # 'humaneval-scala', # ok
                # 'humaneval-swift', # ok
                # 'humaneval-rb', # ok
                # 'humaneval-d', # ok
                # 'humaneval-jl', # ok
        ],
        }
        self._run_dataset_test('multiple_humaneval', dataset_args=dataset_args, limit=10, sandbox_type=sandbox_type, use_sandbox=use_sandbox, sandbox_manager_config=sandbox_manager_config)

    def test_bigcodebench(self):
        """Test BigCodeBench dataset (instruct mode)."""
        dataset_args = {
            'extra_params': {
                'split': 'instruct',
                'calibrate': True,
            }
        }
        self._run_dataset_test('bigcodebench', dataset_args=dataset_args, limit=5)

    def test_bigcodebench_complete(self):
        """Test BigCodeBench dataset (complete mode)."""
        dataset_args = {
            'extra_params': {
                'split': 'complete',
                'calibrate': True,
            }
        }
        self._run_dataset_test('bigcodebench', dataset_args=dataset_args, limit=5)

    def test_bigcodebench_hard(self):
        """Test BigCodeBench-Hard dataset."""
        dataset_args = {
            'extra_params': {
                'split': 'instruct',
                'calibrate': True,
            }
        }
        self._run_dataset_test('bigcodebench_hard', dataset_args=dataset_args, limit=5)

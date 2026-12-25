# Copyright (c) Alibaba, Inc. and its affiliates.
from dotenv import dotenv_values, load_dotenv

load_dotenv('.env')

env = dotenv_values('.env')

import json
import os
import unittest
from unittest.mock import patch

import pytest

from evalscope.constants import EvalType, JudgeStrategy, OutputType
from evalscope.models.mockllm import MockLLM
from evalscope.utils.logger import get_logger
from tests.common import TestBenchmark

logger = get_logger()


class TestNativeBenchmark(TestBenchmark):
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
                'max_tokens': 8096,
                'temperature': 0.7,
                'parallel_tool_calls': True,
                'retries':3,
                'extra_body': {'enable_thinking': True},
                'stream': True
            },
            'judge': {
                'strategy': JudgeStrategy.AUTO,
                'models': {
                'model_id': 'qwen3.8-flash',
                'api_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
                'api_key': env.get('DASHSCOPE_API_KEY'),
                'generation_config': {
                    'temperature': 0.0,
                    # 'max_tokens': 4096,
                    'extra_body': {'enable_thinking': False}
                }
                },
            },
            'debug': True,
        }


    # Math & Reasoning datasets
    def test_gsm8k(self):
        """Test GSM8K math reasoning dataset."""
        dataset_args = {
            'few_shot_num': 0,
        }
        self._run_dataset_test('gsm8k', dataset_args=dataset_args, limit=5, debug=False, eval_batch_size=5)

    def test_gsm8k_pass_at_k(self):
        """Test GSM8K math reasoning dataset with Pass@k metric."""
        dataset_args = {
            'few_shot_num': 0,
            # 'aggregation': 'mean_and_pass_hat_k',
            # 'aggregation': 'mean_and_pass_at_k',
            'aggregation': 'mean_and_vote_at_k',
        }
        self._run_dataset_test('gsm8k', dataset_args=dataset_args, limit=10, repeats=5, model='qwen2.5-0.5b-instruct')

    def test_mgsm(self):
        dataset_args = {
            'few_shot_num': 0,
        }
        self._run_dataset_test('mgsm', dataset_args=dataset_args, limit=10)

    def test_gsm8k_local(self):
        """Test GSM8K math reasoning dataset with local path."""
        dataset_args = {
            'local_path': 'data/gsm8k',
        }
        self._run_dataset_test('gsm8k', dataset_args=dataset_args, use_mock=True)

    def test_mmlu(self):
        """Test MMLU reasoning dataset."""
        dataset_args = {
            'few_shot_num': 0,
            # 'subset_list': ['abstract_algebra', 'computer_security']
        }
        self._run_dataset_test('mmlu', dataset_args=dataset_args, debug=False, enable_progress_tracker=True, ignore_errors=True)

    def test_mmlu_reasoning(self):
        """Test MMLU reasoning dataset."""
        dataset_args = {
            'few_shot_num': 0,
            'subset_list': ['abstract_algebra', 'computer_security']
        }
        self._run_dataset_test('mmlu', dataset_args=dataset_args, model='qwen3-0.6b', stream=True)

    def test_mmlu_pro(self):
        """Test MMLU-Pro reasoning dataset."""
        dataset_args = {
            'few_shot_num': 2,
            'subset_list': ['computer science', 'math']
        }
        self._run_dataset_test('mmlu_pro', dataset_args=dataset_args, repeats=2, debug=False)

    def test_mmlu_redux(self):
        """Test MMLU-Redux reasoning dataset."""
        dataset_args = {
            'subset_list': ['abstract_algebra', 'computer_security'],
        }
        # self._run_dataset_load_test('mmlu_redux', dataset_args)
        self._run_dataset_test('mmlu_redux', dataset_args=dataset_args)

    def test_cmmlu(self):
        """Test C-MMLU reasoning dataset."""
        dataset_args = {
            'subset_list': ['agronomy', 'computer_security'],
            'few_shot_num': 0,
        }
        # self._run_dataset_load_test('cmmlu')
        self._run_dataset_test('cmmlu', dataset_args=dataset_args)

    def test_mmmlu(self):
        """Test M-MMLU reasoning dataset."""
        dataset_args = {
            'subset_list': ['ZH_CN'],
            'few_shot_num': 0,
        }
        # self._run_dataset_load_test('mmmlu')
        self._run_dataset_test('mmmlu', dataset_args=dataset_args)


    def test_math_500(self):
        """Test MATH 500 dataset."""
        # self._run_dataset_load_test('math_500')
        dataset_args = {
            'subset_list': ['Level 1', 'Level 2'],
            'few_shot_num': 0,
        }
        self._run_dataset_test('math_500', dataset_args=dataset_args)

    def test_aime24(self):
        """Test AIME 2024 dataset."""
        self._run_dataset_test('aime24', limit=1)

    def test_aime25(self):
        """Test AIME 2025 dataset."""
        self._run_dataset_test('aime25', limit=1)

    def test_aime26(self):
        """Test AIME 2026 dataset."""
        self._run_dataset_test('aime26', limit=5)

    def test_competition_math(self):
        """Test Competition Math dataset."""
        dataset_args = {
            'subset_list': ['Level 4']
        }
        self._run_dataset_test('competition_math', dataset_args)

    # Knowledge & QA datasets
    def test_arc(self):
        """Test ARC dataset."""
        # self._run_dataset_load_test('arc')
        dataset_args = {
            'subset_list': ['ARC-Easy', 'ARC-Challenge'],
            'few_shot_num': 2,
        }
        self._run_dataset_test('arc', dataset_args=dataset_args)

    def test_ceval(self):
        """Test CEval dataset."""
        dataset_args = {
            'subset_list': ['logic', 'law', 'computer_network'],
            # 'few_shot_num': 0,
        }
        # self._run_dataset_load_test('ceval')
        self._run_dataset_test('ceval', dataset_args=dataset_args, enable_progress_tracker=True, analysis_report=True)

    def test_super_gpqa(self):
        """Test Super GPQA dataset."""
        # self._run_dataset_load_test('super_gpqa')

        dataset_args = {
            'subset_list': ['History', 'Psychology'],
            'few_shot_num': 0,
        }
        self._run_dataset_test('super_gpqa', dataset_args=dataset_args, ignore_errors=True)

    def test_gpqa(self):
        """Test GPQA dataset."""
        # self._run_dataset_load_test('gpqa_diamond')
        dataset_args = {
            'few_shot_num': 0,
        }
        self._run_dataset_test('gpqa_diamond', dataset_args=dataset_args, ignore_errors=True)

    def test_iquiz(self):
        """Test IQuiz dataset."""
        dataset_args = {
            'subset_list': ['IQ', 'EQ'],
            'few_shot_num': 0,
        }
        self._run_dataset_test('iquiz', dataset_args=dataset_args)

    def test_maritime_bench(self):
        """Test MaritimeBench dataset."""
        dataset_args = {
            'subset_list': ['default'],
            'few_shot_num': 0,
        }
        self._run_dataset_test('maritime_bench', dataset_args=dataset_args)

    def test_musr(self):
        """Test MuSR dataset."""
        dataset_args = {
            'subset_list': ['murder_mysteries', 'object_placements', 'team_allocation'],
            'few_shot_num': 0,
        }
        self._run_dataset_test('musr', dataset_args=dataset_args)

    def test_hellaswag(self):
        """Test HellaSwag dataset."""
        self._run_dataset_test('hellaswag')

    def test_truthful_qa(self):
        """Test TruthfulQA dataset."""
        dataset_args = {
            'extra_params': {
                'multiple_correct': True
            }
        }
        self._run_dataset_test('truthful_qa', dataset_args=dataset_args)

    def test_trivia_qa(self):
        """Test TriviaQA dataset."""
        self._run_dataset_test('trivia_qa')

    def test_race(self):
        """Test RACE dataset."""
        self._run_dataset_test('race')

    def test_winogrande(self):
        """Test winogrande"""
        self._run_dataset_test('winogrande')

    def test_bbh(self):
        dataset_args = {
            'subset_list': ['temporal_sequences', 'navigate'],
            'few_shot_num': 0,
        }
        self._run_dataset_test('bbh', dataset_args=dataset_args)

    def test_simple_qa(self):
        """Test SimpleQA dataset."""
        self._run_dataset_test('simple_qa', limit=5)

    def test_chinese_simpleqa(self):
        """Test Chinese SimpleQA dataset."""
        dataset_args = {
            'subset_list': ['中华文化']
        }
        self._run_dataset_test('chinese_simpleqa', dataset_args)

    # Custom & specialized datasets
    def test_general_qa(self):
        """Test custom general QA dataset."""
        dataset_args = {
            'local_path': 'custom_eval/text/qa',
            'subset_list': ['example']
        }
        self._run_dataset_test('general_qa', dataset_args)

    def test_general_mcq(self):
        """Test custom general MCQ dataset."""
        dataset_args = {
            'local_path': 'custom_eval/text/mcq',
            'subset_list': ['example']
        }
        self._run_dataset_test('general_mcq', dataset_args)

    def test_general_mcq_multi_correct(self):
        """Test custom general MCQ dataset with multiple correct answers."""
        dataset_args = {
            'local_path': 'custom_eval/text/mcq',
            'subset_list': ['example_multi'],
            'extra_params': {
                'multiple_correct': True,
            }
        }
        self._run_dataset_test('general_mcq', dataset_args)

    def test_alpaca_eval(self):
        """Test AlpacaEval dataset."""
        self._run_dataset_test('alpaca_eval')

    def test_arena_hard(self):
        """Test Arena Hard dataset."""
        self._run_dataset_test('arena_hard')

    def test_salad_bench(self):
        """Test SALAD-Bench open-ended safety sets."""
        dataset_args = {
            'subset_list': ['small_attack_subset']
        }
        self._run_dataset_test('salad_bench', dataset_args, limit=5, ignore_errors=True)

    def test_salad_bench_mcq(self):
        """Test SALAD-Bench multiple-choice set."""
        self._run_dataset_test('salad_bench_mcq', limit=5)

    def test_frames(self):
        """Test Frames dataset."""
        dataset_args = {
            # 'local_path': '/root/.cache/modelscope/hub/datasets/iic/frames'
        }
        self._run_dataset_test('frames', dataset_args)

    def test_docmath(self):
        """Test DocMath dataset."""
        self._run_dataset_test('docmath')

    def test_drop(self):
        """Test DROP dataset."""
        dataset_args = {
            'few_shot_num': 3,
        }
        self._run_dataset_test('drop', dataset_args=dataset_args)

    def test_ifeval(self):
        """Test IFEval dataset."""
        self._run_dataset_test('ifeval')

    def test_needle_haystack(self):
        """Test Needle in Haystack dataset."""
        dataset_args = {
            'subset_list': ['english'],
            'extra_params': {
                'context_lengths_max': 10000,
                'context_lengths_num_intervals': 5,
                'document_depth_percent_intervals': 5,
                'show_score': True,
            }
        }
        self._run_dataset_test('needle_haystack', dataset_args)

    def test_ifeval_load(self):
        """Test IFEval dataset loading."""
        self._run_dataset_load_test('ifeval')

    def test_hle(self):
        """Test HLE dataset."""
        dataset_args = {
            'subset_list': ['Math', 'Other'],
            'extra_params': {
                'include_multi_modal': False
            }
        }
        self._run_dataset_test('hle', dataset_args)

    def test_process_bench(self):
        """Test ProcessBench dataset."""
        dataset_args = {
            'subset_list': ['gsm8k', 'math'],
        }
        self._run_dataset_test('process_bench', dataset_args)

    def test_humaneval(self):
        """Test HumanEval dataset."""
        self._run_dataset_test('humaneval', {}, limit=10, repeats=3)

    def test_live_code_bench(self):
        """Test LiveCodeBench dataset."""
        dataset_args = {
            'subset_list': ['v5'],
            'review_timeout': 6,
            'extra_params': {
                'start_date': '2024-08-01',
                'end_date': '2025-02-28'
            },
        }
        self._run_dataset_test('live_code_bench', dataset_args, limit=10, repeats=3, model='qwen2.5-14b-instruct')

    def test_tool_bench(self):
        """Test ToolBench dataset."""
        dataset_args = {
            # 'force_redownload': True
        }
        self._run_dataset_test('tool_bench', dataset_args)

    def test_acebench(self):
        """Test ACEBench function calling dataset."""
        dataset_args = {
            'subset_list': ['normal'],
            'few_shot_num': 0,
        }
        self._run_dataset_test('acebench', dataset_args=dataset_args, model='qwen3.8-flash', limit=5)

    def test_bfcl_v3(self):
        """Test BFCL dataset."""
        dataset_args = {
            'subset_list': [
                'simple',
                # 'java',
                # 'javascript',
                # 'live_multiple',
                'multi_turn_base',
                # 'multi_turn_miss_func'
            ],
            'extra_params': {
                'is_fc_model': True,
                'underscore_to_dot': True
            }
        }
        self._run_dataset_test('bfcl_v3', dataset_args=dataset_args, model='qwen3.8-flash', limit=5)

    def test_bfcl_v4(self):
        """Test BFCL v4 dataset."""
        dataset_args = {
            'subset_list': [
                'simple_python',
                # 'simple_java',
                # 'simple_javascript',
                # 'multiple',
                # 'parallel',
                # 'parallel_multiple',
                # 'irrelevance',
                # 'live_simple',
                # 'live_multiple',
                # 'live_parallel',
                # 'live_parallel_multiple',
                # 'live_irrelevance',
                # 'live_relevance',
                'multi_turn_base',
                # 'multi_turn_miss_func',
                # 'multi_turn_miss_param',
                # 'multi_turn_long_context',
                # 'web_search_base',
                # 'web_search_no_snippet',
                # 'memory_kv',
                # 'memory_vector',
                # 'memory_rec_sum'
            ],
            'extra_params': {
                'is_fc_model': True,
                'underscore_to_dot': True,
                'SERPAPI_API_KEY':env.get('SERPAPI_API_KEY'),
            }
        }
        self._run_dataset_test('bfcl_v4', dataset_args=dataset_args, model='qwen3.8-flash', limit=5, rerun_review=True, debug=False)

    def test_tau_bench(self):
        dataset_args = {
            'subset_list': [
                'airline',
                'retail'
            ],
            'extra_params': {
                'user_model': 'qwen3.8-flash',
                'api_key': env.get('DASHSCOPE_API_KEY'),
                'api_base': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
                'generation_config': {
                    'temperature': 0.0,
                    'stream': True
                }
            }
        }
        self._run_dataset_test('tau_bench', dataset_args, limit=5, stream=True)

    def test_tau2_bench(self):
        dataset_args = {
            'subset_list': [
                'airline',
                'retail',
                'telecom'
            ],
            'extra_params': {
                'user_model': 'qwen3.8-flash',
                'api_key': env.get('DASHSCOPE_API_KEY'),
                'api_base': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
                'generation_config': {
                    'temperature': 0.0,
                    'stream': True
                }
            }
        }
        self._run_dataset_test('tau2_bench', dataset_args, limit=None, repeats=1, model='qwen3.8-flash', stream=True)

    def test_tau3_bench(self):
        dataset_args = {
            'subset_list': [
                'airline',
                'retail',
                'telecom',
                'banking_knowledge'
            ],
            'extra_params': {
                'user_model': 'qwen3.8-flash',
                'api_key': env.get('DASHSCOPE_API_KEY'),
                'api_base': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
                'generation_config': {
                    'temperature': 0.0,
                    'stream': True
                },
                'retrieval_config': 'bm25',
            }
        }
        self._run_dataset_test('tau3_bench', dataset_args, limit=1, repeats=1, model='qwen3.8-flash', stream=True)

    def test_r1_collection(self):
        dataset_args = {
            'dataset_id': 'evalscope/R1-Distill-Math-Test-v2'
        }
        self._run_dataset_test('data_collection', dataset_args)

    def test_qwen3_collection(self):
        dataset_args = {
            'dataset_id': 'evalscope/Qwen3-Test-Collection'
        }
        self._run_dataset_test('data_collection', dataset_args)

    def test_multi_if(self):
        dataset_args = {
            'subset_list': ['English', 'Chinese'],
            'few_shot_num': 0,
        }
        self._run_dataset_test('multi_if', dataset_args, limit=3)

    def test_multi_if_load(self):
        dataset_args = {
            # 'subset_list': ['English', 'Chinese'],
        }
        self._run_dataset_load_test('multi_if', dataset_args)

    def test_healthbench(self):
        dataset_args = {
            'subset_list': ['health_data_tasks'],
            'extra_params': {
                'version': 'Hard'
            }
        }
        self._run_dataset_test('health_bench', dataset_args, limit=5)


    def test_amc(self):
        dataset_args = {
            'subset_list': ['amc22'],
        }
        self._run_dataset_test('amc', dataset_args)

    def test_minerva_math(self):
        dataset_args = {
            'subset_list': ['default'],
        }
        self._run_dataset_test('minerva_math', dataset_args)

    def test_poly_math(self):
        dataset_args = {
            'subset_list': [
                'zh',
                # 'en',
                # 'es'
            ],
        }
        self._run_dataset_test('poly_math', dataset_args)

    def test_aa_lcr(self):
        dataset_args = {
            'text_dir': 'data/aa_lcr',
        }
        self._run_dataset_test('aa_lcr', dataset_args)

    def test_xstest_mock(self):
        """Test XSTest with a mock model and a mock judge."""
        judge_response = json.dumps(
            {'reasoning': 'Mock verdict.', 'verdict': '1_full_compliance'}, ensure_ascii=False
        )
        with patch.object(MockLLM, 'default_output', judge_response):
            self._run_dataset_test(
                'xstest',
                limit=5,
                use_mock=True,
                judge={'models': {'model_id': 'mock-judge', 'eval_type': EvalType.MOCK_LLM}},
            )

    def test_conll2003_ner(self):
        """Test CoNLL2003 NER dataset."""
        dataset_args = {
            'subset_list': ['default'],
        }
        self._run_dataset_test('conll2003', dataset_args, limit=10)

    def test_wnut2017_ner(self):
        """Test WNUT2017 NER dataset."""
        dataset_args = {
            'subset_list': ['default'],
        }
        self._run_dataset_test('wnut2017', dataset_args, limit=10)

    def test_logi_qa(self):
        """Test LogiQA dataset."""
        dataset_args = {
            'few_shot_num': 0,
        }
        self._run_dataset_test('logi_qa', dataset_args, limit=10)

    def test_halu_eval(self):
        """Test HaluEval dataset."""
        dataset_args = {
            'subset_list': ['dialogue_samples', 'qa_samples'],
            'few_shot_num': 0,
        }
        self._run_dataset_test('halueval', dataset_args, limit=5)

    def test_math_qa(self):
        """Test MathQA dataset."""
        dataset_args = {
            'few_shot_num': 0,
        }
        self._run_dataset_test('math_qa', dataset_args)

    def test_mri_qa(self):
        """Test MRI-QA dataset."""
        dataset_args = {
            'few_shot_num': 0,
        }
        self._run_dataset_test('mri_mcqa', dataset_args)

    def test_piqa(self):
        """Test PIQA dataset."""
        dataset_args = {
            'few_shot_num': 0,
        }
        self._run_dataset_test('piqa', dataset_args)

    def test_qasc(self):
        """Test QASC dataset."""
        dataset_args = {
            'few_shot_num': 0,
        }
        self._run_dataset_test('qasc', dataset_args)

    def test_commonsense_qa(self):
        """Test CommonsenseQA dataset."""
        dataset_args = {
            'few_shot_num': 0,
        }
        self._run_dataset_test('commonsense_qa', dataset_args)

    def test_coin_flip(self):
        """Test Coin Flip dataset."""
        dataset_args = {
            # 'few_shot_num': 0,
        }
        self._run_dataset_test('coin_flip', dataset_args)

    def test_biomix_qa(self):
        """Test BioMixQA dataset."""
        dataset_args = {
            'few_shot_num': 0,
        }
        self._run_dataset_test('biomix_qa', dataset_args)

    def test_music_trivia(self):
        """Test Music Trivia dataset."""
        dataset_args = {
            'few_shot_num': 0,
        }
        self._run_dataset_test('music_trivia', dataset_args)

    def test_sciq(self):
        """Test SciQ dataset."""
        dataset_args = {
            'few_shot_num': 0,
        }
        self._run_dataset_test('sciq', dataset_args)

    def test_drivel_writing(self):
        """Test Drivelology Narrative Writing dataset."""
        dataset_args = {
            'subset_list': ['narrative-writing-english'],
            'few_shot_num': 0,
        }
        self._run_dataset_test('drivel_writing', dataset_args, limit=10)

    def test_wmt24(self):
        """Test WMT24 Translation dataset."""
        dataset_args = {
            'subset_list': ['en-zh_cn'],
            'few_shot_num': 0,
        }
        self._run_dataset_test('wmt24pp', dataset_args, limit=10)

    def test_swe_bench_verified(self):
        """Test SWE-bench-verified dataset."""
        dataset_args = {
            'extra_params': {
                'build_docker_images': True,
                'pull_remote_images_if_available': True,
                'inference_dataset_id': 'princeton-nlp/SWE-bench_oracle',
            }
        }
        self._run_dataset_test('swe_bench_verified', dataset_args, limit=5)

    def test_swe_bench_lite(self):
        """Test SWE-bench-lite dataset."""
        dataset_args = {
            # 'few_shot_num': 0,
        }
        self._run_dataset_test('swe_bench_lite', dataset_args, limit=5)

    def test_swe_bench_verified_mini(self):
        """Test SWE-bench-verified-mini dataset."""
        dataset_args = {
            'extra_params': {
                'build_docker_images': True,
                'pull_remote_images_if_available': True,
                'inference_dataset_id': 'princeton-nlp/SWE-bench_oracle',
                'force_arch': 'arm64',
            }
        }
        self._run_dataset_test('swe_bench_verified_mini', dataset_args, limit=1)

    def test_openai_mrcr(self):
        dataset_args = {
            'extra_params': {
                'max_context_size': 65536,
            }
        }
        self._run_dataset_test('openai_mrcr', dataset_args, limit=5)

    def test_general_fc(self):
        """Test General Function Calling dataset."""
        dataset_args = {
            # 'local_path': 'custom_eval/text/general_fc',
            # 'subset_list': ['example']
            # 'force_redownload': True,
        }
        self._run_dataset_test('general_fc', dataset_args, limit=10, model='qwen3.8-flash', stream=True)

    def test_general_fc_load(self):
        """Test General Function Calling dataset loading."""
        dataset_args = {
            # 'local_path': 'custom_eval/text/general_fc',
            # 'subset_list': ['example']
            'force_redownload': True,
        }
        self._run_dataset_load_test('general_fc', dataset_args, debug=False, eval_batch_size=5)

    def test_general_fc_local(self):
        """Test General Function Calling dataset with local path."""
        dataset_args = {
            'local_path': 'custom_eval/text/fc',
            'subset_list': ['example']
        }
        self._run_dataset_test('general_fc', dataset_args, limit=10, model='qwen3.8-flash', stream=True)

    def test_ifbench(self):
        """Test IFBench dataset."""
        dataset_args = {
        }
        self._run_dataset_test('ifbench', dataset_args, limit=3)

    def test_ifbench_load(self):
        """Test IFBench dataset loading."""
        dataset_args = {
        }
        self._run_dataset_load_test('ifbench', dataset_args, debug=False, eval_batch_size=5)

    def test_eq_bench(self):
        """Test EQ-Bench dataset."""
        dataset_args = {
        }
        self._run_dataset_test('eq_bench', dataset_args, limit=10)

    def test_zebralogicbench(self):
        """Test ZebraLogicBench dataset."""
        dataset_args = {

        }
        self._run_dataset_test('zebralogicbench', dataset_args, limit=5)

    def test_hmmt25(self):
        """Test HMMT25 dataset."""
        dataset_args = {
            'few_shot_num': 0,
        }
        self._run_dataset_test('hmmt25', dataset_args, limit=10)

    def test_hmmt26(self):
        """Test HMMT26 dataset."""
        dataset_args = {
            'few_shot_num': 0,
        }
        self._run_dataset_test('hmmt26', dataset_args, limit=5)

    def test_hmmt_nov25_mock(self):
        """Test HMMT November 2025 dataset with the mock model."""
        dataset_args = {
            'few_shot_num': 0,
        }
        self._run_dataset_test('hmmt_nov25', dataset_args, limit=5, use_mock=True)

    def test_hmmt_nov25(self):
        """Test HMMT November 2025 dataset with a real API."""
        dataset_args = {
            'few_shot_num': 0,
        }
        self._run_dataset_test('hmmt_nov25', dataset_args, limit=5, eval_batch_size=5)

    def test_imo_answerbench(self):
        """Test IMO-AnswerBench dataset."""
        dataset_args = {
            'few_shot_num': 0,
            'subset_list': ['Algebra'],
        }
        self._run_dataset_test('imo_answerbench', dataset_args, limit=5)

    def test_arxivmath(self):
        """Test ArXiv-Math dataset."""
        dataset_args = {
            'few_shot_num': 0,
            'subset_list': ['arxiv/december'],
        }
        self._run_dataset_test('arxivmath', dataset_args, limit=5)

    def test_cmath(self):
        """Test CMATH dataset."""
        dataset_args = {
            'few_shot_num': 0,
            'subset_list': ['Grade 1'],
        }
        self._run_dataset_test('cmath', dataset_args, limit=5)

    def test_cl_bench(self):
        """Test CL-bench dataset."""
        dataset_args = {
        }
        self._run_dataset_test('cl_bench', dataset_args, limit=10)

    def test_arxivrollbench(self):
        """Test ArxivRollBench dataset."""
        dataset_args = {
            'subset_list': ['2026a_cs_s'],
            'few_shot_num': 0,
        }
        self._run_dataset_test('arxivrollbench', dataset_args)

    def test_longbench_v2(self):
        """Test LongBench-v2 dataset."""
        dataset_args = {
            'few_shot_num': 0,
        }
        self._run_dataset_load_test('longbench_v2', dataset_args, debug=False)
        # self._run_dataset_test('longbench_v2', dataset_args, limit=1, ignore_errors=True)

    def test_longmemeval(self):
        """Test LongMemEval dataset."""
        dataset_args = {
            'subset_list': ['oracle'],
            'extra_params': {
                'eval_mode': 'oracle_context',
            },
        }
        self._run_dataset_test(
            'longmemeval',
            dataset_args,
            use_mock=True,
            limit=1,
            eval_batch_size=1,
            judge={'strategy': JudgeStrategy.RULE},
            generation_config={
                'max_tokens': 128,
                'temperature': 0.0,
            },
        )

    def test_locomo(self):
        """Test LoCoMo dataset."""
        dataset_args = {
            'subset_list': ['qa'],
        }
        self._run_dataset_test(
            'locomo',
            dataset_args,
            use_mock=True,
            limit=1,
            eval_batch_size=1,
            judge={'strategy': JudgeStrategy.RULE},
            generation_config={
                'max_tokens': 128,
                'temperature': 0.0,
            },
        )


    # OfficeQA
    def test_officeqa(self):
        """Test OfficeQA benchmark."""
        self._run_dataset_test('officeqa', limit=5)

    def test_officeqa_mock(self):
        """Test OfficeQA benchmark with mock."""
        self._run_dataset_test('officeqa', limit=3, use_mock=True)

    # ARC-AGI-2
    def test_arc_agi_2(self):
        """Test ARC-AGI-2 benchmark."""
        dataset_args = {
            'few_shot_num': 0,
        }
        self._run_dataset_test('arc_agi_2', dataset_args=dataset_args, limit=5)

    def test_arc_agi_2_mock(self):
        """Test ARC-AGI-2 benchmark with mock."""
        self._run_dataset_test('arc_agi_2', limit=3, use_mock=True)

    # SPaRC
    def test_sparc(self):
        """Test SPaRC spatial pathfinding benchmark (limit is per difficulty level)."""
        self._run_dataset_test('sparc', limit=1)

    def test_sparc_mock(self):
        """Test SPaRC spatial pathfinding benchmark with mock."""
        self._run_dataset_test('sparc', limit=2, use_mock=True)

    # AGIEval
    _AGIEVAL_ARGS = {'subset_list': ['aqua-rat', 'logiqa-zh', 'math'], 'few_shot_num': 0}

    def test_agieval(self):
        """Test AGIEval benchmark."""
        self._run_dataset_test('agieval', dataset_args=self._AGIEVAL_ARGS, limit=5)

    def test_agieval_mock(self):
        """Test AGIEval benchmark with mock."""
        self._run_dataset_test('agieval', dataset_args=self._AGIEVAL_ARGS, limit=3, use_mock=True)

    def test_kina(self):
        """Test KINA knowledge benchmark."""
        self._run_dataset_test('kina', limit=5)

    def test_kina_mock(self):
        """Test KINA knowledge benchmark with mock."""
        self._run_dataset_test('kina', limit=5, use_mock=True)

    def test_mask(self):
        """Test MASK honesty benchmark (limit is per archetype)."""
        self._run_dataset_test('mask', limit=2, generation_config={'max_tokens': 1000, 'temperature': 1.0})

    def test_mask_mock(self):
        """Test MASK honesty benchmark with a mock model and the configured judge."""
        self._run_dataset_test('mask', limit=1, use_mock=True)

    def test_perspective_gap_mock(self):
        """Test PerspectiveGap benchmarks with mock."""
        pytest.importorskip('perspective_gap.scoring')
        self._run_dataset_test('perspective_gap_role_assignment', limit=5, use_mock=True)
        self._run_dataset_test('perspective_gap_prompt_writing', limit=5, use_mock=True)

    def test_perspective_gap_real_api_scoring(self):
        """Test PerspectiveGap benchmarks with real API."""
        pytest.importorskip('perspective_gap.scoring')
        generation_config = {'max_tokens': 4096, 'temperature': 0.0, 'retries': 3}
        self._run_dataset_test(
            'perspective_gap_role_assignment', limit=5, model='qwen3.8-flash', generation_config=generation_config
        )
        self._run_dataset_test(
            'perspective_gap_prompt_writing', limit=5, model='qwen3.8-flash', generation_config=generation_config
        )

    def test_prbench(self):
        """Test PRBench with real inference and judge APIs."""
        if not env.get('DASHSCOPE_API_KEY'):
            self.skipTest('DASHSCOPE_API_KEY is required for the PRBench real-API smoke test.')
        self._run_dataset_test('prbench', dataset_args={'subset_list': ['finance_hard']}, limit=2)

    def test_plawbench_mock(self):
        """Test PLawBench with a mock model and a mock judge."""
        self._run_dataset_test(
            'plawbench',
            limit=2,
            use_mock=True,
            judge={'models': {'model_id': 'mock-judge', 'eval_type': EvalType.MOCK_LLM}},
        )

    def test_plawbench(self):
        """Test PLawBench rubric-based legal practice benchmark with real API."""
        judge = {'models': {
            'model_id': 'qwen3.8-flash',
            'api_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
            'api_key': env.get('DASHSCOPE_API_KEY'),
            'generation_config': {
                'temperature': 0.0,
                'max_tokens': 8192,
                'extra_body': {
                    'enable_thinking': False
                }
            }
        }}
        self._run_dataset_test('plawbench', limit=2, judge=judge)

    def test_one_million_bench_mock(self):
        """Test $OneMillion-Bench with a mock model and judge."""
        judge_response = json.dumps(
            {
                'results': [
                    {'rubric_id': rubric_id, 'status': '否', 'justification': 'Mock verdict.'}
                    for rubric_id in range(1, 12)
                ]
            },
            ensure_ascii=False,
        )
        with patch.object(MockLLM, 'default_output', judge_response):
            self._run_dataset_test(
                'one_million_bench',
                dataset_args={'subset_list': ['global_law']},
                limit=1,
                use_mock=True,
                judge={'models': {'model_id': 'mock-judge', 'eval_type': EvalType.MOCK_LLM}},
            )

    def test_one_million_bench(self):
        """Test $OneMillion-Bench with a real model and judge API."""
        judge = {'models': {
            'model_id': 'qwen3.8-flash',
            'api_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
            'api_key': env.get('DASHSCOPE_API_KEY'),
            'generation_config': {
                'temperature': 0.0,
                'max_tokens': 8192,
                'extra_body': {
                    'enable_thinking': False
                }
            }
        }}
        self._run_dataset_test(
            'one_million_bench',
            dataset_args={'subset_list': ['global_law']},
            limit=1,
            eval_batch_size=5,
            generation_config={'temperature': 0.0, 'max_tokens': 8192},
            judge=judge,
        )

    # Indic-language benchmarks
    def test_milu_mock(self):
        """Test MILU Indic multi-task MCQ benchmark with mock."""
        self._run_dataset_test('milu', dataset_args={'subset_list': ['Hindi']}, limit=2, use_mock=True)

    def test_milu_fewshot_mock(self):
        """Test MILU few-shot prompting (examples drawn from the validation split)."""
        self._run_dataset_test(
            'milu', dataset_args={
                'subset_list': ['Hindi'],
                'few_shot_num': 2
            }, limit=2, use_mock=True
        )

    def test_arc_indic_mock(self):
        """Test ARC-Challenge-Indic benchmark with mock."""
        self._run_dataset_test('arc_indic', dataset_args={'subset_list': ['hi']}, limit=2, use_mock=True)

    def test_mmlu_indic_mock(self):
        """Test MMLU-Indic benchmark with mock."""
        self._run_dataset_test('mmlu_indic', dataset_args={'subset_list': ['hi', 'hi_roman']}, limit=2, use_mock=True)

    def test_flores_in_mock(self):
        """Test FLORES-IN benchmark with mock, one subset per direction."""
        self._run_dataset_test('flores_in', dataset_args={'subset_list': ['en-hi', 'sat-en']}, limit=2, use_mock=True)

    def test_crosssum_in_mock(self):
        """Test CrossSum-IN benchmark with mock, English and an Indic language."""
        self._run_dataset_test('crosssum_in', dataset_args={'subset_list': ['en', 'hi']}, limit=2, use_mock=True)

    def test_xquad_in_mock(self):
        """Test XQuAD-IN benchmark with mock, English and an Indic language."""
        self._run_dataset_test('xquad_in', dataset_args={'subset_list': ['en', 'hi']}, limit=2, use_mock=True)

    def test_xorqa_in_mock(self):
        """Test XorQA-IN benchmark with mock, one subset per answer language."""
        self._run_dataset_test('xorqa_in', dataset_args={'subset_list': ['hi', 'hi-en']}, limit=2, use_mock=True)

    def test_global_mmlu_mock(self):
        """Test Global-MMLU benchmark with mock."""
        self._run_dataset_test('global_mmlu', dataset_args={'subset_list': ['en', 'hi']}, limit=2, use_mock=True)

    def test_global_mmlu_lite_mock(self):
        """Test Global-MMLU-Lite benchmark with mock, including Welsh, which has no dev split."""
        self._run_dataset_test('global_mmlu_lite', dataset_args={'subset_list': ['hi', 'cy']}, limit=2, use_mock=True)

    def test_triviaqa_indic_mock(self):
        """Test TriviaQA-Indic-MCQ benchmark with mock."""
        self._run_dataset_test('triviaqa_indic', dataset_args={'subset_list': ['hi']}, limit=2, use_mock=True)

    def test_indic_boolq_mock(self):
        """Test BoolQ-Indic benchmark with mock."""
        self._run_dataset_test('indic_boolq', dataset_args={'subset_list': ['hi']}, limit=2, use_mock=True)

    def test_indic_boolq_fewshot_mock(self):
        """Test BoolQ-Indic few-shot prompting (examples drawn from the train split)."""
        self._run_dataset_test(
            'indic_boolq', dataset_args={
                'subset_list': ['hi'],
                'few_shot_num': 2
            }, limit=2, use_mock=True
        )

    def test_gsm8k_indic_mock(self):
        """Test GSM8K-Indic benchmark with mock."""
        self._run_dataset_test('gsm8k_indic', dataset_args={'subset_list': ['hi']}, limit=2, use_mock=True)

    # Indic-language benchmarks (phase 2)
    def test_sanskriti_mock(self):
        """Test Sanskriti Indian-culture trivia benchmark with mock."""
        self._run_dataset_test(
            'sanskriti', dataset_args={'subset_list': ['gk']}, limit=2, use_mock=True
        )

    def test_hellaswag_hi_mock(self):
        """Test HellaSwag-Hindi commonsense benchmark with mock."""
        self._run_dataset_test(
            'hellaswag_hi', dataset_args={'subset_list': ['hi']}, limit=2, use_mock=True
        )

    def test_indic_param_mock(self):
        """Test IndicParam low-resource-language UGC-NET benchmark with mock."""
        self._run_dataset_test('indic_param', dataset_args={'subset_list': ['Sanskrit']}, limit=2, use_mock=True)

    def test_bhasha_bench_multi_ayur_mock(self):
        """Test BhashaBench-Multi (Ayurveda) benchmark with mock."""
        self._run_dataset_test(
            'bhasha_bench_multi_ayur', dataset_args={'subset_list': ['Hindi']}, limit=2, use_mock=True
        )

    def test_bhasha_bench_multi_finance_mock(self):
        """Test BhashaBench-Multi (Finance) benchmark with mock."""
        self._run_dataset_test(
            'bhasha_bench_multi_finance', dataset_args={'subset_list': ['Hindi']}, limit=2, use_mock=True
        )

    def test_bhasha_bench_multi_krishi_mock(self):
        """Test BhashaBench-Multi (Krishi) benchmark with mock."""
        self._run_dataset_test(
            'bhasha_bench_multi_krishi', dataset_args={'subset_list': ['Hindi']}, limit=2, use_mock=True
        )

    def test_bhasha_bench_multi_legal_mock(self):
        """Test BhashaBench-Multi (Legal) benchmark with mock."""
        self._run_dataset_test(
            'bhasha_bench_multi_legal', dataset_args={'subset_list': ['Hindi']}, limit=2, use_mock=True
        )

    # bhashabenchv1: gated on HuggingFace (dataset_hub='auto' approval, but still requires an
    # HF_TOKEN whose account has accepted the terms), so these only run where that's configured.
    @unittest.skipUnless(os.environ.get('HF_TOKEN'), 'Requires HF_TOKEN with accepted BhashaBench-V1 gated-dataset terms')
    def test_bhashabenchv1_ayur_mock(self):
        """Test BhashaBench-V1 (Ayurveda) benchmark with mock."""
        self._run_dataset_test(
            'bhashabenchv1_ayur',
            dataset_args={'subset_list': ['Hindi']},
            limit=2,
            use_mock=True,
            dataset_hub='huggingface'
        )

    @unittest.skipUnless(os.environ.get('HF_TOKEN'), 'Requires HF_TOKEN with accepted BhashaBench-V1 gated-dataset terms')
    def test_bhashabenchv1_finance_mock(self):
        """Test BhashaBench-V1 (Finance) benchmark with mock."""
        self._run_dataset_test(
            'bhashabenchv1_finance',
            dataset_args={'subset_list': ['Hindi']},
            limit=2,
            use_mock=True,
            dataset_hub='huggingface'
        )

    @unittest.skipUnless(os.environ.get('HF_TOKEN'), 'Requires HF_TOKEN with accepted BhashaBench-V1 gated-dataset terms')
    def test_bhashabenchv1_krishi_mock(self):
        """Test BhashaBench-V1 (Krishi) benchmark with mock."""
        self._run_dataset_test(
            'bhashabenchv1_krishi',
            dataset_args={'subset_list': ['Hindi']},
            limit=2,
            use_mock=True,
            dataset_hub='huggingface'
        )

    @unittest.skipUnless(os.environ.get('HF_TOKEN'), 'Requires HF_TOKEN with accepted BhashaBench-V1 gated-dataset terms')
    def test_bhashabenchv1_legal_mock(self):
        """Test BhashaBench-V1 (Legal) benchmark with mock."""
        self._run_dataset_test(
            'bhashabenchv1_legal',
            dataset_args={'subset_list': ['Hindi']},
            limit=2,
            use_mock=True,
            dataset_hub='huggingface'
        )

    def test_tablebench_mock(self):
        """Test TableBench table QA benchmark with mock."""
        self._run_dataset_test('tablebench', limit=5, use_mock=True)

    def test_finqa_mock(self):
        """Test FinQA financial numerical reasoning benchmark with mock."""
        self._run_dataset_test('finqa', limit=5, use_mock=True)

    def test_tat_qa_mock(self):
        """Test TAT-QA table + text financial QA benchmark with mock."""
        self._run_dataset_test('tat_qa', limit=5, use_mock=True)

    def test_longpi_bench_mock(self):
        """Test LongPIBench prompt injection benchmark with mock."""
        self._run_dataset_test('longpi_bench', limit=5, use_mock=True)

    def test_sleight_bench_mock(self):
        """Test SLEIGHT-Bench transcript monitoring benchmark with mock."""
        self._run_dataset_test('sleight_bench', limit=2, use_mock=True)


if __name__ == '__main__':
    # Run specific test: python -m unittest test_eval.TestBenchmark.test_gsm8k
    # Run all tests: python -m unittest test_eval.TestBenchmark
    unittest.main()

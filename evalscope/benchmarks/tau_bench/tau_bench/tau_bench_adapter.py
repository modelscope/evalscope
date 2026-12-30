from collections import defaultdict
from typing import Dict, List, Optional

from evalscope.api.benchmark import AgentAdapter, BenchmarkMeta
from evalscope.api.dataset import DatasetDict, Sample, build_dataset_from_records
from evalscope.api.evaluator import InferenceReturn
from evalscope.api.messages.chat_message import ChatMessageUser
from evalscope.api.metric import Score
from evalscope.api.metric.semantics import MetricSelector
from evalscope.api.model import GenerateConfig, Model, get_model
from evalscope.api.registry import register_benchmark
from evalscope.constants import EvalType, Tags
from evalscope.utils import get_logger
from evalscope.utils.import_utils import check_import

logger = get_logger()


@register_benchmark(
    BenchmarkMeta(
        name='tau_bench',
        pretty_name='τ-bench',
        tags=[Tags.FUNCTION_CALLING, Tags.REASONING, Tags.AGENT],
        description="""
## Overview

τ-bench (Tau Bench) is a benchmark for evaluating conversational AI agents that interact with users through domain-specific API tools and policy guidelines. It simulates dynamic, multi-turn conversations where a language model acts as both the user and the agent.

## Task Description

- **Task Type**: Conversational Agent Evaluation
- **Input**: User scenarios with specific goals and constraints
- **Output**: Agent actions via API tool calls to complete tasks
- **Domains**: Airline customer service, Retail customer service

## Key Features

- Dynamic conversation simulation with LLM-simulated users
- Domain-specific API tools and policy guidelines
- Realistic customer service scenarios
- Tests multi-turn dialogue capabilities
- Evaluates tool use and policy compliance

## Evaluation Notes

- **Installation Required**: `pip install git+https://github.com/sierra-research/tau-bench`
- **User Model Configuration**: Requires setting up a user simulation model
- Primary metric: **Accuracy** based on task completion reward
- Supports **airline** and **retail** domains
- Uses **pass^k** aggregation (`mean_and_pass_hat_k`) for robustness evaluation: the probability that *all* `k` attempts of a task succeed, as defined by the τ-bench paper. This is stricter than `pass@k`, which only requires at least one of `k` attempts to succeed. Set `repeats=k` to enable it.
- [Usage Example](https://evalscope.readthedocs.io/en/latest/third_party/tau_bench.html)
""",  # noqa: E501
        dataset_id='https://github.com/sierra-research/tau-bench',
        subset_list=['airline', 'retail'],
        metric_list=['acc'],
        aggregation='mean_and_pass_hat_k',
        primary_metric=MetricSelector(name='accuracy', aggregation='pass_hat_k', dimensions={'k': 1}),
        evaluation_version='v1.1',
        eval_split='test',
        extra_params={
            'user_model': {
                'type': 'str',
                'description': 'Model used to simulate the user in the environment.',
                'value': 'qwen-plus',
            },
            'api_key': {'type': 'str', 'description': 'API key for the user model backend.', 'value': 'EMPTY'},
            'api_base': {
                'type': 'str',
                'description': 'Base URL for the user model API requests.',
                'value': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
            },
            'generation_config': {
                'type': 'dict',
                'description': 'Default generation config for user model simulation.',
                'value': {
                    'temperature': 0.0,
                },
            },
        },
    )
)
class TauBenchAdapter(AgentAdapter):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        check_import(
            'tau_bench',
            package='git+https://github.com/sierra-research/tau-bench',
            raise_error=True,
            feature_name=self.pretty_name,
        )

        # setup user model args
        self.user_model = self.extra_params.get('user_model', 'qwen-plus')
        self.api_key = self.extra_params.get('api_key', 'EMPTY')
        self.api_base = self.extra_params.get('api_base', 'https://dashscope.aliyuncs.com/compatible-mode/v1')
        self.generation_config = self.extra_params.get('generation_config', {'temperature': 0.0, 'max_tokens': 4096})
        self._user_model: Optional[Model] = None

    def _get_user_model(self) -> Model:
        # Collection members run inference without calling their own load().
        if self._user_model is None:
            self._user_model = get_model(
                model=self.user_model,
                eval_type=EvalType.OPENAI_API,
                base_url=self.api_base,
                api_key=self.api_key,
                config=GenerateConfig(**self.generation_config),
            )
        return self._user_model

    def load(self) -> tuple[DatasetDict, None]:
        """Enumerate tasks without starting a user conversation."""
        from .generation import create_env

        # Surface setup errors before any episode can be scored.
        self._get_user_model()

        data_dict = defaultdict(dict)
        for env_name in self.subset_list:
            logger.info(f'Loading TauBench environment: {env_name}')
            env = create_env(env_name, self.eval_split)
            tasks = []
            for i in range(len(env.tasks)):
                tasks.append(
                    {
                        'task_index': i,
                        'env_name': env_name,
                    }
                )
            dataset = build_dataset_from_records(
                records=tasks,
                sample_fields=self.record_to_sample,
                name=env_name,
                location=self.dataset_id,
                limit=self.limit,
                repeats=self.repeats,
                shuffle=self.shuffle,
                seed=self.seed,
            )

            data_dict[env_name] = dataset

        test_dataset = DatasetDict(data_dict)

        return test_dataset, None

    def record_to_sample(self, record: Dict) -> Sample:
        """Convert a data record to a Sample object."""
        return Sample(
            input=[ChatMessageUser(content='')],
            target='',  # Will use the record for evaluation
            subset_key=record['env_name'],
            metadata=record,  # Store the full record for evaluation
        )

    def _on_inference(self, model: Model, sample: Sample) -> InferenceReturn:
        from .generation import predict

        return predict(model, sample, self._get_user_model())

    def match_score(self, original_prediction: str, filtered_prediction: str, reference: str, task_state) -> Score:

        score = Score(
            extracted_prediction=filtered_prediction,
            prediction=original_prediction,
        )

        try:
            # Parse the prediction to get the reward
            task_result = task_state.metadata['task_result']
            reward = task_result.get('reward', 0.0)

            score.value = {
                'acc': float(reward),
            }
            score.explanation = f'Task completed with reward: {reward}'
            score.metadata = {
                'task_result': task_result,
                'env_name': task_state.metadata.get('env_name', 'unknown'),
                'task_index': task_state.metadata.get('task_index', -1),
            }
            score.main_score_name = 'acc'

        except Exception as e:
            score.value = {'acc': 0.0}
            score.explanation = f'Evaluation failed: {str(e)}'
            score.metadata = {'error': str(e)}
            score.main_score_name = 'acc'

        return score

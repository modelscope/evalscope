# Copyright (c) Alibaba, Inc. and its affiliates.

import json
from typing import Any

from evalscope.api.benchmark import AgentAdapter, BenchmarkMeta
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import InferenceResult, TaskState
from evalscope.api.messages import ChatMessageUser
from evalscope.api.metric import MetricSelector, Score
from evalscope.api.model import Model
from evalscope.api.registry import register_benchmark
from evalscope.constants import EvalType, Tags

from .harness import LocaEvaluation, run_react

SUBSETS = [
    'CanvasArrangeExamS2LEnv',
    'CanvasListTestS2LEnv',
    'CourseAssistantS2LEnv',
    'ABTestingS2LEnv',
    'AcademicWarningS2LEnv',
    'ApplyPhDEmailS2LEnv',
    'MachineOperatingS2LEnv',
    'SetConfCrDdlS2LEnv',
    'ExcelMarketResearchS2LEnv',
    'FilterLowSellingProductsS2LEnv',
    'UpdateMaterialInventoryS2LEnv',
    'WoocommerceNewWelcomeS2LEnv',
    'WoocommerceStockAlertS2LEnv',
    'NhlB2bAnalysisS2LEnv',
    'PayableInvoiceCheckerS2LEnv',
]


@register_benchmark(
    BenchmarkMeta(
        name='loca_bench_256k',
        pretty_name='LOCA-Bench 256K',
        evaluation_version='v1.0',
        dataset_id='evalscope/LOCA-Bench-256K',
        dataset_revision='711879b7660fc1b008db992444de5c20f235b9af',
        paper_url='https://arxiv.org/abs/2602.07962',
        tags=[Tags.AGENT],
        subset_list=SUBSETS,
        eval_split='test',
        allowed_few_shot_nums=(0,),
        metric_list=['accuracy', 'steps'],
        primary_metric=MetricSelector(name='accuracy', aggregation='mean'),
        description="""
## Overview

LOCA-Bench evaluates agents working in simulated applications as tool results expand the conversation context.
This adapter runs the official ReAct harness against the 256K configurations.

## Task Description

- **Task Type**: Multi-step agent tasks in simulated workplaces
- **Input**: A seeded environment, its task instructions, and its mock MCP tools
- **Output**: Task completion and a trajectory of model and tool messages
- **Domain**: Simulated administration, data analysis, finance, and commerce workflows

## Key Features

- The ModelScope `test` split contains all 75 official 256K configurations across 15 task families.
- The [pinned official harness](https://github.com/hkust-nlp/LOCA-bench/tree/8b6fac49d9edd92922593e703b74ea255357c3ec)
  creates environments and evaluates their final state.

## Evaluation Notes

- Configure `extra_params.harness_launcher` with the argv of a trusted launcher for the pinned official CLI in an
  isolated runtime. The launcher receives the `loca run` arguments and needs access to the per-sample working
  directory and a scoped OpenAI-compatible model endpoint. Keep the harness and its Python and terminal tools
  isolated from host files, credentials, and network services. Use a task-scoped model credential.
  Preinstall the harness dependencies and any MCP server packages before disabling outbound network access.
- For a smoke run, replace the example's API URL and key with the scoped relay, set `--limit 1`, and add the
  options below. In Python, pass the same subset and launcher in `TaskConfig.dataset_args`.

```bash
--dataset-args '{"loca_bench_256k":{"subset_list":["CanvasListTestS2LEnv"],"extra_params":{"harness_launcher":["/path/to/isolated-loca"],"max_tool_uses":8}}}'
```
- `extra_params.max_context_size` defaults to 262,144 tokens. Adjust it to the model's context window and allow
  memory and time for long tool results. The adapter runs the official ReAct strategy.
- The report uses the official per-task accuracy and the mean number of agent steps. Runtime and grading errors
  surface as evaluation errors.
""",
        extra_params={
            'harness_launcher': {
                'type': 'list',
                'description': 'Argument vector of the trusted, isolated official LOCA CLI launcher.',
                'value': [],
            },
            'max_context_size': {
                'type': 'int',
                'description': 'Context window passed to the official ReAct runner.',
                'value': 262144,
            },
            'max_tool_uses': {
                'type': 'int',
                'description': 'Maximum number of tool uses per episode.',
                'value': 500,
            },
            'harness_timeout': {
                'type': 'int',
                'description': 'Overall timeout in seconds for the per-sample harness process.',
                'value': 3600,
            },
        },
    )
)
class LocaBench256KAdapter(AgentAdapter):
    """Run official LOCA 256K tasks through an explicitly configured isolated launcher."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.reformat_subset = True

    def record_to_sample(self, record: dict[str, Any]) -> Sample:
        configuration = json.loads(record['configuration_json'])
        name = record['name']
        if name not in SUBSETS or configuration['name'] != name or configuration['env_class'] != record['env_class']:
            raise ValueError(f'Invalid LOCA-Bench configuration for {name!r}.')
        seed = configuration['env_params']['seed']
        return Sample(
            input=[ChatMessageUser(content=f'{name} (seed {seed})')],
            subset_key=name,
            metadata={'configuration': configuration, 'seed': seed},
        )

    def _on_inference(self, model: Model, sample: Sample) -> InferenceResult:
        if self.eval_type != EvalType.OPENAI_API or not self._task_config.api_url:
            raise ValueError('LOCA-Bench requires an OpenAI-compatible chat endpoint.')
        if self._task_config.api_key is None or not self._task_config.api_key.get_secret_value():
            raise ValueError('LOCA-Bench requires a scoped API credential for the harness.')
        launcher = self.extra_params['harness_launcher']
        if (
            not isinstance(launcher, list)
            or not launcher
            or any(not isinstance(arg, str) or not arg for arg in launcher)
        ):
            raise ValueError('Set LOCA-Bench extra_params.harness_launcher to the trusted isolated launcher argv.')

        generation = self._task_config.generation_config
        result, evaluation = run_react(
            launcher=launcher,
            configuration=sample.metadata['configuration'],
            model_id=model.name,
            api_key=self._task_config.api_key.get_secret_value(),
            api_url=self._task_config.api_url,
            max_context_size=self.extra_params['max_context_size'],
            max_tool_uses=self.extra_params['max_tool_uses'],
            harness_timeout=self.extra_params['harness_timeout'],
            max_tokens=generation.max_tokens,
            request_timeout=generation.timeout,
            retries=generation.retries,
        )
        sample.metadata['evaluation'] = evaluation.model_dump()
        return result

    def match_score(
        self, original_prediction: str, filtered_prediction: str, reference: str, task_state: TaskState
    ) -> Score:
        evaluation = LocaEvaluation.model_validate(task_state.metadata['evaluation'])
        return Score(
            prediction=original_prediction,
            extracted_prediction=filtered_prediction,
            value={'accuracy': evaluation.accuracy, 'steps': float(evaluation.steps)},
            main_score_name='accuracy',
            explanation=evaluation.feedback,
        )

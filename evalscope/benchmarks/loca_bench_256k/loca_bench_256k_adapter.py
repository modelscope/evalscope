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
from evalscope.api.sandbox import resolve_sandbox_config, resolve_task_engine
from evalscope.constants import EvalType, Tags
from evalscope.utils.asyncio_runtime import AsyncioLoopRunner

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
        execution_environments=('docker', 'e2b'),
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
        sandbox_config={
            'image': 'evalscope-loca-bench:8b6fac4',
            'working_dir': '/workspace',
            'tools_config': ['shell_executor'],
        },
        description="""
## Overview

LOCA-Bench 256K tests whether agents can complete realistic multi-step tasks as tool outputs grow the conversation context.

## Task Description

- **Task Type**: Agent tasks in simulated applications
- **Input**: A task instruction and access to the application's tools
- **Output**: A completed task and its interaction history
- **Domain**: Education, administration, data analysis, finance, and commerce

## Key Features

- Uses the official 256K environment configurations and the ReAct strategy, which alternates model decisions and tool calls.
- The official runner creates each environment, provides its tools, and grades the final state.

## Evaluation Notes

- The report shows official task accuracy and average agent steps.
- Install `evalscope[sandbox]` and build the Docker image from EvalScope's repository root. The [official LOCA CLI](https://github.com/hkust-nlp/LOCA-bench/tree/8b6fac49d9edd92922593e703b74ea255357c3ec), Node.js, and MCP tools are installed in the image.
- Each task runs in its own ms-enclave sandbox. Use an OpenAI-compatible chat endpoint reachable from the sandbox with a task-scoped credential.

```bash
docker build -t evalscope-loca-bench:8b6fac4 evalscope/benchmarks/loca_bench_256k
```

For a smoke test, set `--limit 1` and add the option below. In Python, pass the same options in `TaskConfig.dataset_args`.

```bash
--dataset-args '{"loca_bench_256k":{"subset_list":["CanvasListTestS2LEnv"]}}'
```
""",
        extra_params={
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
    """Run official LOCA 256K tasks in per-sample sandboxes."""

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
        api_url = model.api.base_url
        if self.eval_type != EvalType.OPENAI_API or not api_url:
            raise ValueError('LOCA-Bench requires an OpenAI-compatible chat endpoint.')
        if self._task_config.api_key is None or not self._task_config.api_key.get_secret_value():
            raise ValueError('LOCA-Bench requires a scoped API credential for the harness.')
        from evalscope.agent.environments.enclave import EnclaveAgentEnvironment

        config = self._task_config
        sandbox = config.sandbox
        timeout = self.extra_params['harness_timeout']
        environment = EnclaveAgentEnvironment(
            engine=resolve_task_engine(config),
            sandbox_config=resolve_sandbox_config(self.sandbox_config, sandbox),
            manager_config=sandbox.manager_config if sandbox else None,
            expected_duration=timeout,
        )
        generation = config.generation_config
        result, evaluation = AsyncioLoopRunner.run(
            run_react(
                environment=environment,
                configuration=sample.metadata['configuration'],
                model_id=model.name,
                api_key=config.api_key.get_secret_value(),
                api_url=api_url,
                max_context_size=self.extra_params['max_context_size'],
                max_tool_uses=self.extra_params['max_tool_uses'],
                harness_timeout=timeout,
                max_tokens=generation.max_tokens,
                request_timeout=generation.timeout,
                retries=generation.retries,
            )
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

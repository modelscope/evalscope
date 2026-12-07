"""Run the NL2RepoBench Python repository generation benchmark."""

import re
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

from evalscope.agent.environments.enclave import EnclaveAgentEnvironment
from evalscope.agent.tools.bash import BASH_TOOL_INFO, run_bash
from evalscope.api.agent import NativeAgentConfig, run_agent_loop
from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.benchmark.adapters import AgentLoopAdapter
from evalscope.api.dataset import DataLoader, Dataset, DatasetDict, DatasetHub, Sample, build_dataset_from_records
from evalscope.api.evaluator import InferenceResult, TaskState
from evalscope.api.metric import MetricUnavailableError, Score
from evalscope.api.model import Model
from evalscope.api.registry import register_benchmark
from evalscope.api.sandbox import task_sandbox_env_kwargs
from evalscope.api.sandbox.e2b import require_e2b_engine
from evalscope.api.tool import ToolCall
from evalscope.constants import Tags
from evalscope.utils.asyncio_runtime import AsyncioLoopRunner
from evalscope.utils.import_utils import is_build_doc

from .utils import (
    DATASET,
    DATASET_REVISION,
    SUBMISSION_LIMIT,
    TASKS,
    UPSTREAM_REVISION,
    grade_submission,
    load_specification,
)

_WORKSPACE = '/tmp/evalscope-nl2repobench-workspace'
_SUBMISSION = '/tmp/evalscope-nl2repobench-submission.tar.gz'
_TASK_PROMPT = (
    'Implement the complete Python project described in start.md in the current working directory. '
    'Read start.md with Bash and follow the repository layout described there for {instance_id}. '
    'The coding sandbox is offline. End with a final response once your implementation is ready.'
)


async def _run_workspace_bash(call: ToolCall, env: EnclaveAgentEnvironment) -> str:
    arguments = {**call.function.arguments, 'command': f'cd {_WORKSPACE} && {call.function.arguments["command"]}'}
    return await run_bash(
        call.model_copy(update={'function': call.function.model_copy(update={'arguments': arguments})}), env
    )


@register_benchmark(
    BenchmarkMeta(
        name='nl2repobench',
        pretty_name='NL2RepoBench',
        dataset_id=DATASET,
        dataset_revision=DATASET_REVISION,
        paper_url='https://proceedings.mlr.press/v306/ding26j.html',
        tags=[Tags.AGENT, Tags.CODING],
        description=r"""
## Overview

[NL2RepoBench](https://github.com/multimodal-art-projection/NL2RepoBench) evaluates whether coding agents can
build a Python repository from a natural-language specification and an empty project directory.

## Task Description

- **Task Type**: Repository generation with a native Bash agent
- **Input**: An upstream project specification in `start.md`
- **Output**: The completed Python source tree
- **Domain**: Python libraries

## Key Features

- The ModelScope index contains all 104 upstream tasks. Each repository is a named subset with its own prediction
  cache and uses the same adapter with its pinned test configuration.
- The agent reads the specification from the pinned upstream Git revision. Hidden tests run in a separate sandbox.

## Evaluation Notes

- `test_pass_rate` divides the number of passed hidden tests by the expected test count for the repository.
  `resolved` requires all expected tests to pass. The grader stages the submitted workspace, preserves the
  image's packaging configuration and hidden tests, and runs the task's official setup and pytest commands.
  Model-generated test files and pytest configuration are excluded from grading.
- Collection errors are reported separately from individual test failures. Empty submissions and submissions
  that reach the pytest time limit score zero. Missing upstream test assets and failures to start the grader
  or retrieve its report leave the score unavailable.
- Grading containers run offline. The grader supplements selected pinned images with checksum-verified
  dependency wheels. The task's setup commands run before testing, and setup failures are reported
  separately from test outcomes.
- The grading image protects hidden test sources and leaves required test resources writable. The grader
  counts outcomes from the unprivileged pytest runner and checks them against its exit status. It requires
  the target project to be imported from the submitted workspace.
- Install `evalscope[sandbox]`, enable the E2B sandbox engine, and set `extra_params.grader_template` to a template
  with a running x86-64 Docker daemon. It can pull the pinned image from GHCR or use a preloaded copy with the same
  Docker image ID. A template built with 25,600 MiB of free disk was verified to pull and run the
  `pytorch-grad-cam` image. The inference environment uses the provider's `base` template by default and runs offline.
- The pinned `pytz` image is missing `test_zdump.py`, so the grader reports an unavailable score.
  The `pyautogui` keyboard tests require a focused terminal inside the display server. The grader reports an
  unavailable score when the test suite tries to read from a terminal that the sandbox runner cannot provide.
- Set shared `sandbox_timeout` and `env_vars` in `sandbox.default_config`. Set CPU, memory and disk when building
  the E2B templates. The coding environment accepts `interpreter` and `expected_duration` in
  `agent_config.environment_extra`; use `agent_config.command_timeout` for the Bash tool's default timeout.

## Usage

Set `E2B_API_KEY` and `DASHSCOPE_API_KEY` in the environment to run these examples on official E2B.
Use `dataset_args.nl2repobench.subset_list` to select repositories by name. The limit applies per subset.
Select a few subsets for a smoke test, or omit the selection to evaluate all 104 repositories.

### Using CLI

```bash
evalscope eval \
    --model qwen3.8-flash \
    --api-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
    --api-key "$DASHSCOPE_API_KEY" \
    --datasets nl2repobench \
    --sandbox '{"enabled":true,"engine":"e2b"}' \
    --dataset-args '{"nl2repobench":{"subset_list":["aiofiles"],"extra_params":{"grader_template":"e2b-with-docker"}}}' \
    --agent-config '{"mode":"native","max_steps":25}' \
    --generation-config '{"temperature":0.0,"max_tokens":6144,"extra_body":{"enable_thinking":false}}' \
    --limit 1
```

### Using Python

```python
import os

from evalscope import TaskConfig, run_task

run_task(TaskConfig(
    model='qwen3.8-flash',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    datasets=['nl2repobench'],
    sandbox={'enabled': True, 'engine': 'e2b'},
    dataset_args={'nl2repobench': {'subset_list': ['aiofiles'], 'extra_params': {'grader_template': 'e2b-with-docker'}}},
    agent_config={'mode': 'native', 'max_steps': 25},
    generation_config={'temperature': 0.0, 'max_tokens': 6144, 'extra_body': {'enable_thinking': False}},
    limit=1,
))
```
""",
        evaluation_version='v1.5',
        subset_list=list(TASKS),
        eval_split='test',
        prompt_template='{question}',
        few_shot_num=0,
        few_shot_mode='disabled',
        metric_list=['test_pass_rate', 'resolved'],
        primary_metric='test_pass_rate',
        aggregation='mean',
        extra_params={
            'instance_id': {'type': 'str', 'value': None, 'description': 'Legacy alias for selecting one subset.'},
            'agent_template': {'type': 'str', 'value': 'base', 'description': 'Clean E2B Python agent template.'},
            'grader_template': {
                'type': 'str',
                'value': None,
                'description': 'E2B template with a running Docker daemon.',
            },
            'grader_timeout': {
                'type': 'int',
                'value': 600,
                'description': 'Time limit in seconds for the hidden pytest run and for pulling the image.',
            },
        },
    )
)
class NL2RepoBenchAdapter(AgentLoopAdapter):
    """Evaluate a native agent's submitted Python workspace with hidden tests."""

    max_steps_default = 300

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.reformat_subset = True
        if self.subset_list == ['default']:
            self.subset_list = list(TASKS)
        selection = self.extra_params['instance_id']
        if selection is not None:
            if self.subset_list not in (list(TASKS), [selection]):
                raise ValueError('Select NL2RepoBench repositories through subset_list or the legacy instance_id.')
            self.subset_list = [selection]
        unsupported = set(self.subset_list) - TASKS.keys()
        if unsupported:
            raise ValueError(f'Unsupported NL2RepoBench subsets: {", ".join(sorted(unsupported))}.')

    def load_subsets(self, load_func: Callable[[str], Dataset], is_fewshot: bool = False) -> DatasetDict:
        """Reformat the index into repository subsets, including config-free metadata inspection."""
        if self._task_config is None:
            return DatasetDict.from_dataset(load_func(self.default_subset), subset_list=self.subset_list)
        return super().load_subsets(load_func, is_fewshot=is_fewshot)

    def load_subset(self, subset: str, data_loader: type[DataLoader]) -> Dataset:
        """Load the shared index before EvalScope applies per-repository limits and repeats."""
        requested = self.subset_list
        if self._task_config is not None and not is_build_doc():
            self._validate_runtime()
        hub = DatasetHub(
            self.dataset_id,
            self.dataset_hub,
            revision=self.dataset_revision,
            trust_remote=False,
            force_redownload=self.force_redownload,
            cache_dir=getattr(self._task_config, 'dataset_dir', None),
        )
        with hub.load(split=self.eval_split, subset=subset) as index:
            records = {}
            for record in index:
                instance_id = record['instance_id']
                if instance_id in requested:
                    if instance_id in records:
                        raise ValueError(f'Duplicate NL2RepoBench index row for {instance_id!r}.')
                    records[instance_id] = record
        if set(records) != set(requested):
            raise ValueError('The NL2RepoBench index is missing a supported repository.')
        return build_dataset_from_records(
            [records[instance_id] for instance_id in requested],
            self.record_to_sample,
            name=subset,
            location=self.dataset_id,
            limit=None,
            repeats=1,
            shuffle=self.shuffle,
            seed=getattr(self._task_config, 'seed', None),
            filter_func=self.sample_filter,
        )

    def _validate_runtime(self) -> None:
        require_e2b_engine(self._task_config)
        agent = self._task_config.agent_config
        if agent is not None and (
            not isinstance(agent, NativeAgentConfig)
            or agent.tools
            or agent.mcp_servers
            or agent.strategy != self.strategy_name
        ):
            raise ValueError('NL2RepoBench requires the native function-calling agent with only Bash.')
        unsupported = self._task_sandbox_config().keys() - {'sandbox_timeout', 'env_vars'}
        if unsupported:
            raise ValueError(
                f'NL2RepoBench does not support sandbox.default_config fields: {", ".join(sorted(unsupported))}. '
                'Set CPU, memory and disk when building the templates and select them with '
                'extra_params.agent_template and extra_params.grader_template.'
            )
        if agent is not None:
            unsupported = agent.environment_extra.keys() - {'interpreter', 'expected_duration'}
            if unsupported:
                raise ValueError(
                    f'NL2RepoBench does not support agent_config.environment_extra fields: '
                    f'{", ".join(sorted(unsupported))}. Use agent_config.command_timeout for the Bash timeout.'
                )
        if not self.extra_params['grader_template'] or self.extra_params['grader_timeout'] <= 0:
            raise ValueError('NL2RepoBench requires extra_params.grader_template and a positive grader_timeout.')
        if self.extra_params['agent_template'] == self.extra_params['grader_template']:
            raise ValueError('NL2RepoBench requires distinct coding and grading templates.')

    def record_to_sample(self, record: dict[str, Any]) -> Sample:
        """Validate the pinned index and expose the coding task to the native agent."""
        instance_id = record['instance_id']
        task = TASKS[instance_id]
        if (
            record['upstream_revision'] != UPSTREAM_REVISION
            or record['grading_image_digest'] != task.image_digest
            or record['expected_test_count'] != task.expected_tests
        ):
            raise ValueError('NL2RepoBench index row differs from the expected upstream metadata.')
        return Sample(
            input=_TASK_PROMPT.format(instance_id=instance_id),
            target='',
            subset_key=instance_id,
            tools=[BASH_TOOL_INFO],
            metadata={'instance_id': instance_id},
        )

    def build_tools(self, sample: Sample) -> dict[str, Any]:
        """Run Bash in the sample workspace."""
        return {'bash': _run_workspace_bash}

    def _artifact(self, identifier: str) -> Path:
        return Path(self.output_dir) / 'artifacts' / self.name / f'{identifier}.tar.gz'

    async def _prepare_workspace(self, env: EnclaveAgentEnvironment, spec: bytes) -> None:
        await env.prepare()
        with TemporaryDirectory(prefix='evalscope-nl2repobench-workspace-') as directory:
            root = Path(directory)
            (root / 'start.md').write_bytes(spec)
            await env.put_dir(root, _WORKSPACE)

    async def _collect_workspace(self, env: EnclaveAgentEnvironment) -> str:
        command = [
            'tar',
            '--exclude=./start.md',
            '--exclude=.git',
            '--exclude=.venv',
            '--exclude=__pycache__',
            '--exclude=.pytest_cache',
            '--exclude=*.pyc',
            '--exclude=*.pyo',
            '-czf',
            _SUBMISSION,
            '.',
        ]
        result = await env.exec(command, cwd=_WORKSPACE, timeout=120)
        if result.returncode:
            raise RuntimeError('NL2RepoBench could not archive the submitted workspace.')
        data = await env.read_file(_SUBMISSION, max_bytes=SUBMISSION_LIMIT)
        identifier = uuid4().hex
        artifact = self._artifact(identifier)
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(data)
        return identifier

    def _on_inference(self, model: Model, sample: Sample) -> InferenceResult:
        instance_id = sample.metadata['instance_id']
        spec = load_specification(instance_id)
        agent = self._task_config.agent_config
        env = EnclaveAgentEnvironment(
            **task_sandbox_env_kwargs(self._task_config),
            sandbox_config={
                'sandbox_timeout': 3600,
                **self._task_sandbox_config(),
                'template': self.extra_params['agent_template'],
                'working_dir': '/tmp',
                'user': 'user',
                'allow_internet_access': False,
            },
            **(agent.environment_extra if agent is not None else {}),
        )
        strategy = self._resolve_strategy(sample, agent)
        handlers, tools = self._resolve_tools(sample, agent)
        try:
            AsyncioLoopRunner.run(self._prepare_workspace(env, spec))
            result = run_agent_loop(
                model=model,
                strategy=strategy,
                handlers=handlers,
                environment=env,
                initial_messages=self.build_initial_messages(sample),
                all_tools=tools,
                max_steps=self._resolve_max_steps(agent),
                sample_id=sample.id,
                trace_strategy_name=strategy.name,
                trace_env_name=env.name,
                close_environment=False,
                validate_tool_arguments=self._resolve_validate_tool_arguments(agent),
            )
            result.final_output.completion = AsyncioLoopRunner.run(self._collect_workspace(env))
            return InferenceResult(output=result.final_output, messages=result.messages, trace=result.trace)
        finally:
            AsyncioLoopRunner.run(env.close())

    def match_score(
        self, original_prediction: str, filtered_prediction: str, reference: str, task_state: TaskState
    ) -> Score:
        """Evaluate the archived workspace and report its pass rate and completion."""
        if not re.fullmatch(r'[a-f0-9]{32}', filtered_prediction):
            raise MetricUnavailableError('NL2RepoBench submission artifact identifier is invalid.')
        artifact = self._artifact(filtered_prediction)
        if not artifact.is_file() or artifact.stat().st_size > SUBMISSION_LIMIT:
            raise MetricUnavailableError('NL2RepoBench submission artifact is missing or too large.')
        instance_id = task_state.metadata['instance_id']
        expected = TASKS[instance_id].expected_tests
        try:
            result = AsyncioLoopRunner.run(
                grade_submission(
                    self._task_config,
                    instance_id,
                    artifact,
                    self.extra_params['grader_template'],
                    self.extra_params['grader_timeout'],
                )
            )
        except Exception as exc:
            raise MetricUnavailableError(f'NL2RepoBench grading unavailable: {exc}') from exc
        return Score(
            prediction=original_prediction,
            extracted_prediction=filtered_prediction,
            value={
                'test_pass_rate': result.passed / expected,
                'resolved': float(result.passed == expected and not (result.failed or result.collection_errors)),
            },
            metadata={'instance_id': instance_id, 'expected_test_count': expected, **result.model_dump()},
            main_score_name='test_pass_rate',
        )

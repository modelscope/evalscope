"""Run the NL2RepoBench Python repository generation pilot."""

import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

from evalscope.agent.environments.enclave import EnclaveAgentEnvironment
from evalscope.agent.tools.bash import BASH_TOOL_INFO, run_bash
from evalscope.api.agent import NativeAgentConfig, run_agent_loop
from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.benchmark.adapters import AgentLoopAdapter
from evalscope.api.dataset import DataLoader, Dataset, DatasetHub, Sample, build_dataset_from_records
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

from .grader import PACKAGE_PATH
from .utils import (
    DATASET,
    DATASET_REVISION,
    EXPECTED_TESTS,
    IMAGE_DIGEST,
    INSTANCE,
    SUBMISSION_LIMIT,
    UPSTREAM_REVISION,
    grade_submission,
    load_specification,
)

_WORKSPACE = '/tmp/evalscope-nl2repobench-workspace'
_SUBMISSION = '/tmp/evalscope-nl2repobench-submission.tar.gz'
_TASK_PROMPT = (
    'Implement the complete Python project described in start.md in the current working directory. '
    'Read start.md with Bash and put the aiofiles implementation under src/aiofiles. '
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

- The EvalScope pilot runs the `aiofiles` task. The ModelScope index catalogs all 104 upstream tasks.
- The agent reads the specification from the pinned upstream Git revision. Hidden tests run in a separate sandbox.

## Evaluation Notes

- `test_pass_rate` divides the number of passed hidden tests by the expected test count. `resolved` requires all
  expected tests to pass. The pilot runs the image's hidden pytest suite against the submitted `src/aiofiles`
  directly, without the upstream editable install step, and scores the outer pytest run's structured results.
- Collection errors are reported separately from individual test failures. A submission that reaches the pytest
  time limit scores zero. Failures to start the grader or retrieve its report leave the score unavailable.
- The grading image protects the hidden test sources and leaves the official test resources writable. Pytest runs
  without elevated privileges. It imports the submission in the same Python process as the tests.
- Install `evalscope[sandbox]`, enable the E2B sandbox engine, and set `extra_params.grader_template` to a template
  with a running x86-64 Docker daemon. It can pull the pinned image from GHCR or use a preloaded copy with the same
  Docker image ID. The inference environment uses the provider's `base` template by default and runs offline.

## Usage

Set `E2B_API_KEY` and `DASHSCOPE_API_KEY` in the environment to run these examples on official E2B.

### Using CLI

```bash
evalscope eval \
    --model qwen3.8-flash \
    --api-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
    --api-key "$DASHSCOPE_API_KEY" \
    --datasets nl2repobench \
    --sandbox '{"enabled":true,"engine":"e2b"}' \
    --dataset-args '{"nl2repobench":{"extra_params":{"grader_template":"e2b-with-docker"}}}' \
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
    dataset_args={'nl2repobench': {'extra_params': {'grader_template': 'e2b-with-docker'}}},
    agent_config={'mode': 'native', 'max_steps': 25},
    generation_config={'temperature': 0.0, 'max_tokens': 6144, 'extra_body': {'enable_thinking': False}},
    limit=1,
))
```
""",
        evaluation_version='v1.1',
        subset_list=['default'],
        eval_split='test',
        prompt_template='{question}',
        few_shot_num=0,
        few_shot_mode='disabled',
        metric_list=['test_pass_rate', 'resolved'],
        primary_metric='test_pass_rate',
        aggregation='mean',
        extra_params={
            'instance_id': {'type': 'str', 'value': INSTANCE, 'description': 'Task supported by the EvalScope pilot.'},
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

    def load_subset(self, subset: str, data_loader: type[DataLoader]) -> Dataset:
        """Select the supported task before applying limit, repeats and sample conversion."""
        if self.extra_params['instance_id'] != INSTANCE:
            raise ValueError(f'NL2RepoBench currently supports only {INSTANCE!r}.')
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
            records = [record for record in index if record['instance_id'] == INSTANCE]
        if len(records) != 1:
            raise ValueError(f'NL2RepoBench needs exactly one {INSTANCE!r} index row.')
        return build_dataset_from_records(
            records,
            self.record_to_sample,
            name=subset,
            location=self.dataset_id,
            limit=getattr(self._task_config, 'limit', None),
            repeats=getattr(self._task_config, 'repeats', 1),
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
        if not self.extra_params['grader_template'] or self.extra_params['grader_timeout'] <= 0:
            raise ValueError('NL2RepoBench requires extra_params.grader_template and a positive grader_timeout.')
        if self.extra_params['agent_template'] == self.extra_params['grader_template']:
            raise ValueError('NL2RepoBench requires distinct coding and grading templates.')

    def record_to_sample(self, record: dict[str, Any]) -> Sample:
        """Validate the pinned index and expose the coding task to the native agent."""
        if (
            record['instance_id'] != INSTANCE
            or record['upstream_revision'] != UPSTREAM_REVISION
            or record['grading_image_digest'] != IMAGE_DIGEST
            or record['expected_test_count'] != EXPECTED_TESTS
        ):
            raise ValueError('NL2RepoBench index row differs from the expected upstream metadata.')
        return Sample(input=_TASK_PROMPT, target='', tools=[BASH_TOOL_INFO], metadata={'instance_id': INSTANCE})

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
        # Preserve an empty submission for scoring when the package is missing.
        pack = """
if [ -d "$2" ] && [ ! -L "$2" ] && [ ! -L "$(dirname "$2")" ]; then
    tar --exclude=__pycache__ --exclude='*.pyc' --exclude='*.pyo' -czf "$1" -- "$2"
else
    tar -czf "$1" --files-from /dev/null
fi
"""
        result = await env.exec(
            ['bash', '-c', pack, 'bash', _SUBMISSION, str(PACKAGE_PATH)], cwd=_WORKSPACE, timeout=120
        )
        if result.returncode:
            raise RuntimeError('NL2RepoBench could not archive the submitted package.')
        data = await env.read_file(_SUBMISSION, max_bytes=SUBMISSION_LIMIT)
        identifier = uuid4().hex
        artifact = self._artifact(identifier)
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(data)
        return identifier

    def _on_inference(self, model: Model, sample: Sample) -> InferenceResult:
        spec = load_specification()
        env = EnclaveAgentEnvironment(
            **task_sandbox_env_kwargs(self._task_config),
            sandbox_config={
                'template': self.extra_params['agent_template'],
                'working_dir': '/tmp',
                'user': 'user',
                'allow_internet_access': False,
                'sandbox_timeout': self._task_sandbox_config().get('sandbox_timeout', 3600),
            },
        )
        agent = self._task_config.agent_config
        strategy = self.build_strategy(sample)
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
        try:
            result = AsyncioLoopRunner.run(
                grade_submission(
                    self._task_config,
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
                'test_pass_rate': result.passed / EXPECTED_TESTS,
                'resolved': float(result.passed == EXPECTED_TESTS and not (result.failed or result.collection_errors)),
            },
            metadata={'instance_id': INSTANCE, 'expected_test_count': EXPECTED_TESTS, **result.model_dump()},
            main_score_name='test_pass_rate',
        )

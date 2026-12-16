"""Run ProgramBench inference and the official grader in separate remote sandboxes."""

import re
from pathlib import Path
from typing import Any
from uuid import uuid4

from evalscope.agent.environments.enclave import EnclaveAgentEnvironment
from evalscope.agent.tools.bash import BASH_TOOL_INFO, run_bash
from evalscope.api.agent import NativeAgentConfig, prepare_environment, run_agent_loop
from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.benchmark.adapters import AgentLoopAdapter
from evalscope.api.dataset import Dataset, DatasetDict, DatasetHub, Sample, build_dataset_from_records
from evalscope.api.evaluator import InferenceResult, TaskState
from evalscope.api.metric import MetricUnavailableError, Score
from evalscope.api.model import Model
from evalscope.api.registry import register_benchmark
from evalscope.api.sandbox import task_sandbox_env_kwargs
from evalscope.api.sandbox.e2b import require_e2b_engine
from evalscope.constants import Tags
from evalscope.utils.asyncio_runtime import AsyncioLoopRunner
from evalscope.utils.import_utils import check_import, is_build_doc

from .utils import (
    HF_TEST_DATASET_ID,
    HF_TEST_REVISION,
    MODELSCOPE_TEST_DATASET_ID,
    MODELSCOPE_TEST_REVISION,
    PROGRAMBENCH_VERSION,
    grade_submission,
    load_instances,
    task_image,
)

_PROMPT = """Reimplement the program independently using its observable behavior and bundled documentation.

The reference program is ./executable in /workspace. Use its normal interface and read the bundled documentation.
The sandbox is offline. Use only the provided reference and documentation. Do not obtain original source code,
wrap or delegate to any existing implementation, disassemble or decompile the reference, or trace its execution.

Write your source files in /workspace. Provide ./compile.sh in that directory. It must build a fresh ./executable
from your submission without internet access. When your implementation is ready, end with a final response.
"""

_DESCRIPTION = f"""
## Overview

[ProgramBench](https://github.com/facebookresearch/ProgramBench) evaluates whether an agent can rebuild a program
from its observable behavior and documentation.

## Task Description

- **Task Type**: Cleanroom program reconstruction
- **Input**: An execute-only reference program and its documentation
- **Output**: Source files and a `compile.sh` script that builds the replacement executable
- **Domain**: Command-line and terminal software

## Key Features

- 200 official tasks from ProgramBench {PROGRAMBENCH_VERSION}.
- The native Bash agent runs offline. The official evaluator compiles and tests its submission in a separate remote sandbox.

## Evaluation Notes

- `resolved` is the primary metric and measures the share of tasks that pass all scored tests.
  `test_pass_rate` averages the share of tests passed per task.
- Test archives load from ModelScope by default. Set `dataset_hub='huggingface'` to use the upstream repository.
- Install `evalscope[programbench]` and set `TaskConfig.sandbox.engine='e2b'` for official E2B or Aliyun Agent Sandbox.
  See the [sandbox guide](https://evalscope.readthedocs.io/en/latest/user_guides/sandbox.html#programbench-e2b)
  to configure the remote grading template.
"""

_SUBMISSION_PATH = '/tmp/evalscope-programbench-submission.tar.gz'
_ARTIFACT_LIMIT = 128 * 1024 * 1024


@register_benchmark(
    BenchmarkMeta(
        name='programbench',
        execution_environments=('e2b',),
        pretty_name='ProgramBench',
        dataset_id=MODELSCOPE_TEST_DATASET_ID,
        dataset_revision=MODELSCOPE_TEST_REVISION,
        hf_dataset_id=HF_TEST_DATASET_ID,
        hf_dataset_revision=HF_TEST_REVISION,
        paper_url='https://arxiv.org/abs/2605.03546',
        tags=[Tags.AGENT, Tags.CODING],
        description=_DESCRIPTION,
        evaluation_version='v1.0',
        subset_list=['default'],
        eval_split='test',
        prompt_template='{question}',
        few_shot_num=0,
        few_shot_mode='disabled',
        metric_list=['test_pass_rate', 'resolved'],
        primary_metric='resolved',
        aggregation='mean',
        extra_params={
            'instance_id': {'type': 'str', 'value': None, 'description': 'Optional exact official task identifier.'},
            'grader_template': {
                'type': 'str',
                'value': None,
                'description': 'Remote grading template with a running Docker daemon.',
            },
            'grader_python': {
                'type': 'str',
                'value': 'python3',
                'description': 'Python executable with the pinned ProgramBench package.',
            },
            'grader_timeout': {'type': 'int', 'value': 1800, 'description': 'Maximum seconds for the grading command.'},
        },
    )
)
class ProgramBenchAdapter(AgentLoopAdapter):
    """Run an offline native agent and score its workspace with the official evaluator."""

    max_steps_default = 200

    def _validate_runtime(self) -> None:
        require_e2b_engine(self._task_config)
        config = self._task_config.agent_config
        if config is not None and (
            not isinstance(config, NativeAgentConfig)
            or config.tools
            or config.mcp_servers
            or config.strategy != self.strategy_name
            or config.kwargs
        ):
            raise ValueError('ProgramBench requires the native function-calling agent with only the sandbox Bash tool.')
        if not self.extra_params['grader_template']:
            raise ValueError('ProgramBench requires extra_params.grader_template with the official grader and Docker.')
        if self.extra_params['grader_timeout'] <= 0:
            raise ValueError('ProgramBench grader_timeout must be positive.')

    def load(self) -> tuple[DatasetDict, None]:
        """Load official cleanroom task metadata from the versioned Python package."""
        if self._task_config is not None and not is_build_doc():
            self._validate_runtime()
        check_import('programbench', extra='programbench', raise_error=True, feature_name='ProgramBench')
        selected = self.extra_params['instance_id']
        instances = load_instances()
        if selected is not None and selected not in instances:
            raise ValueError(f'Unknown ProgramBench instance: {selected!r}')
        records = [instances[selected]] if selected is not None else instances.values()

        def load_subset(subset: str) -> Dataset:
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

        return self.load_subsets(load_subset), None

    def record_to_sample(self, record: dict[str, Any]) -> Sample:
        """Expose the reconstruction prompt and a Bash tool for the per-task image."""
        return Sample(input=_PROMPT, target='', tools=[BASH_TOOL_INFO], metadata={'instance_id': record['instance_id']})

    def build_tools(self, sample: Sample) -> dict[str, Any]:
        return {'bash': run_bash}

    def _artifact_path(self, artifact_id: str) -> Path:
        return Path(self.output_dir) / 'artifacts' / self.name / f'{artifact_id}.tar.gz'

    def _on_inference(self, model: Model, sample: Sample) -> InferenceResult:
        instance_id = sample.metadata['instance_id']
        image = task_image(load_instances()[instance_id])
        env = EnclaveAgentEnvironment(
            **task_sandbox_env_kwargs(self._task_config),
            sandbox_config={
                'image': image,
                'working_dir': '/workspace',
                'user': 'agent',
                'allow_internet_access': False,
                'env_vars': {'PAGER': 'cat', 'MANPAGER': 'cat'},
                'sandbox_timeout': self._task_sandbox_config().get('sandbox_timeout', 3600),
            },
        )
        ac = self._task_config.agent_config
        strategy = self.build_strategy(sample)
        handlers, tools = self._resolve_tools(sample, ac)
        prepare_environment(env, sample_id=sample.id)

        async def collect() -> str:
            packed = await env.exec(
                ['tar', '--exclude=./executable', '-czf', _SUBMISSION_PATH, '-C', '/workspace', '.'], timeout=120
            )
            if packed.returncode != 0:
                raise RuntimeError('ProgramBench could not archive the agent workspace.')
            archive = await env.read_file(_SUBMISSION_PATH, max_bytes=_ARTIFACT_LIMIT)
            artifact_id = uuid4().hex
            path = self._artifact_path(artifact_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive)
            return artifact_id

        try:
            permissions = AsyncioLoopRunner.run(
                env.exec(
                    ['bash', '-c', 'test "$(id -un)" = agent && test -x ./executable && test ! -r ./executable'],
                    timeout=20,
                )
            )
            if permissions.returncode:
                raise RuntimeError('ProgramBench requires an execute-only reference binary for the sandbox agent user.')
            result = run_agent_loop(
                model=model,
                strategy=strategy,
                handlers=handlers,
                environment=env,
                initial_messages=self.build_initial_messages(sample),
                all_tools=tools,
                max_steps=self._resolve_max_steps(ac),
                sample_id=sample.id,
                trace_strategy_name=strategy.name,
                trace_env_name=env.name,
                close_environment=False,
                validate_tool_arguments=self._resolve_validate_tool_arguments(ac),
            )
            result.final_output.completion = AsyncioLoopRunner.run(collect())
            return InferenceResult(output=result.final_output, messages=result.messages, trace=result.trace)
        finally:
            AsyncioLoopRunner.run(env.close())

    def match_score(
        self, original_prediction: str, filtered_prediction: str, reference: str, task_state: TaskState
    ) -> Score:
        """Return official test-level and task-level scores for an exported workspace."""
        if not re.fullmatch(r'[a-f0-9]{32}', filtered_prediction):
            raise MetricUnavailableError('ProgramBench submission artifact is missing or invalid.')
        artifact = self._artifact_path(filtered_prediction)
        if not artifact.is_file():
            raise MetricUnavailableError(f'ProgramBench cached submission artifact {filtered_prediction} is missing.')
        try:
            result = AsyncioLoopRunner.run(
                grade_submission(
                    task=self._task_config,
                    instance=load_instances()[task_state.metadata['instance_id']],
                    artifact=artifact,
                    test_hub=DatasetHub(
                        self.dataset_id,
                        data_source=self.dataset_hub,
                        revision=self.dataset_revision,
                        cache_dir=self.dataset_dir,
                    ),
                    grader_template=self.extra_params['grader_template'],
                    grader_python=self.extra_params['grader_python'],
                    timeout=self.extra_params['grader_timeout'],
                    sandbox_timeout=self._task_sandbox_config().get('sandbox_timeout'),
                )
            )
        except Exception as exc:
            raise MetricUnavailableError(f'ProgramBench grading unavailable: {exc}') from exc
        return Score(
            prediction=original_prediction,
            extracted_prediction=filtered_prediction,
            value={'test_pass_rate': result.score, 'resolved': float(result.score == 1.0)},
            metadata={
                'instance_id': task_state.metadata['instance_id'],
                'test_count': len(result),
                'passed': result.n_resolved,
                'error_code': result.error_code,
                'eval_report': f'artifacts/{self.name}/{filtered_prediction}.eval.json',
            },
            main_score_name='resolved',
        )

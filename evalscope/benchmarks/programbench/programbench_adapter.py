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
from evalscope.api.dataset import Dataset, DatasetDict, Sample, build_dataset_from_records
from evalscope.api.evaluator import InferenceResult, TaskState
from evalscope.api.metric import MetricUnavailableError, Score
from evalscope.api.model import Model
from evalscope.api.registry import register_benchmark
from evalscope.api.sandbox import task_sandbox_env_kwargs
from evalscope.api.sandbox.e2b import require_e2b_engine
from evalscope.constants import Tags
from evalscope.utils.asyncio_runtime import AsyncioLoopRunner
from evalscope.utils.import_utils import check_import, is_build_doc

from .utils import DATASET_REVISION, IMAGE_TAG, PROGRAMBENCH_VERSION, grade_submission, load_instances, task_image

_PROMPT = """Reimplement the program independently using its observable behavior and bundled documentation.

The reference program is ./executable in /workspace. Use its normal interface and read the bundled documentation.
The sandbox is offline. Use only the provided reference and documentation. Do not obtain original source code,
wrap or delegate to any existing implementation, disassemble or decompile the reference, or trace its execution.

Write your source files in /workspace. Provide ./compile.sh in that directory. It must build a fresh ./executable
from your submission without internet access. When your implementation is ready, end with a final response.
"""

_DESCRIPTION = f"""
## Overview

ProgramBench evaluates whether an agent can rebuild an existing program from its executable and documentation.
The official task catalog and grading tool are from [ProgramBench](https://github.com/facebookresearch/ProgramBench).

## Task Description

- **Task Type**: Cleanroom program reconstruction
- **Input**: A reference executable and bundled documentation in an offline sandbox
- **Output**: Source code and a compile script that produces the reconstructed executable
- **Domain**: Software engineering across command-line and terminal programs

## Key Features

- 200 official tasks loaded from ProgramBench {PROGRAMBENCH_VERSION}, with image tag `{IMAGE_TAG}`.
- EvalScope's native Bash agent runs as the task image's unprivileged `agent` user and can execute the reference
  without reading its binary. EvalScope exports the workspace to the official grader.
- A second remote sandbox runs the official compilation and test containers. The evaluation client can run on ARM.

## Evaluation Notes

- `resolved` is the primary metric. A task is resolved when all its active, non-ignored tests pass.
  `test_pass_rate` captures partial progress. Both metrics are averaged across evaluated tasks.
  Infrastructure failures are excluded.
- Install `evalscope[programbench]` and enable the E2B sandbox engine with either the official endpoint or Aliyun.
- Set `extra_params.grader_template` to a remote x86-64 sandbox template that can run Docker containers,
  with Docker running and a Python environment containing `programbench=={PROGRAMBENCH_VERSION}`.
  Set `extra_params.grader_python` to that environment's Python executable if it differs from `python3`.
  Aliyun Agent Sandbox requires the second-generation runtime for Docker inside the grader sandbox.
- The grader needs access to the task image registry and test dependencies. Aliyun uses the migrated ACR image.
  EvalScope downloads the pinned official test archives and uploads them only to the grading sandbox.
- Source archives and detailed evaluator reports are saved in the run's `artifacts/programbench` directory.

For example, with provider credentials configured as described in the
[sandbox guide](https://evalscope.readthedocs.io/en/latest/user_guides/sandbox.html#e2b):

```python
import os

from evalscope import TaskConfig, run_task

run_task(TaskConfig(
    model='qwen3.8-flash',
    eval_type='openai_api',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    datasets=['programbench'],
    sandbox={{'enabled': True, 'engine': 'e2b'}},
    dataset_args={{'programbench': {{'extra_params': {{
        'instance_id': 'ajeetdsouza__zoxide.67ca1bc',
        'grader_template': 'YOUR_GRADER_TEMPLATE',
    }}}}}},
))
```
"""

_SUBMISSION_PATH = '/tmp/evalscope-programbench-submission.tar.gz'
_ARTIFACT_LIMIT = 128 * 1024 * 1024


@register_benchmark(
    BenchmarkMeta(
        name='programbench',
        pretty_name='ProgramBench',
        dataset_id='programbench/ProgramBench-Tests',
        hf_dataset_id='programbench/ProgramBench-Tests',
        hf_dataset_revision=DATASET_REVISION,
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
                    dataset_id=self.dataset_id,
                    cache_dir=self.dataset_dir,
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

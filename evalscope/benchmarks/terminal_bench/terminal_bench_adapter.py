import json
import math
import os
import shutil
import uuid
from collections.abc import Mapping
from copy import deepcopy
from datetime import datetime
from importlib.metadata import version
from numbers import Real
from pathlib import Path
from typing import Any, List, Optional, Tuple

from packaging.version import Version

from evalscope.api.agent import AgentTrace, AgentTraceEvent, EventType
from evalscope.api.benchmark import AgentAdapter, BenchmarkMeta
from evalscope.api.dataset import DatasetDict, DatasetHub, Sample, build_dataset_from_records
from evalscope.api.evaluator import InferenceResult
from evalscope.api.messages import ChatMessage, ChatMessageAssistant, ChatMessageTool, ChatMessageUser
from evalscope.api.metric import Score
from evalscope.api.model import Model, ModelOutput
from evalscope.api.registry import register_benchmark
from evalscope.api.tool import ToolCall, ToolFunction
from evalscope.constants import DEFAULT_EVALSCOPE_CACHE_DIR, Tags
from evalscope.utils.asyncio_runtime import AsyncioLoopRunner
from evalscope.utils.import_utils import check_import
from evalscope.utils.logger import get_logger

logger = get_logger()

COMMON_EXTRA_PARAMS = {
    'environment_type': {
        'type': 'str',
        'description': 'Environment type for running the benchmark.',
        'value': 'docker',
        'choices': ['docker', 'daytona', 'e2b', 'modal'],
    },
    'agent_name': {
        'type': 'str',
        'description': 'Agent type to be used in Harbor. Only terminus-2 uses the evalscope model for inference; '
        'other agents (claude-code, codex, etc.) run as standalone CLI tools with their own API keys.',
        'value': 'terminus-2',
        'choices': [
            'oracle',
            'terminus-2',
            'claude-code',
            'codex',
            'qwen-coder',
            'openhands',
            'opencode',
            'mini-swe-agent',
        ],
    },
    'timeout_multiplier': {
        'type': 'float',
        'description': 'Timeout multiplier. If timeout errors occur, consider increasing this value.',
        'value': 1.0,
    },
    'agent_timeout_sec': {
        'type': 'float',
        'description': 'Final agent timeout in seconds. Cannot be combined with agent_timeout_multiplier.',
        'value': None,
    },
    'verifier_timeout_sec': {
        'type': 'float',
        'description': 'Final verifier timeout in seconds. Cannot be combined with verifier_timeout_multiplier.',
        'value': None,
    },
    'agent_timeout_multiplier': {
        'type': 'float',
        'description': 'Agent timeout multiplier. Overrides timeout_multiplier for the agent phase.',
        'value': None,
    },
    'verifier_timeout_multiplier': {
        'type': 'float',
        'description': 'Verifier timeout multiplier. Overrides timeout_multiplier for the verifier phase.',
        'value': None,
    },
    'max_turns': {
        'type': 'int',
        'description': 'Maximum number of turns for the agent to complete the task.',
        'value': 200,
    },
    'environment_kwargs': {
        'type': 'dict',
        'description': 'Extra kwargs passed to Harbor EnvironmentConfig. '
        'Supported keys: override_cpus, override_memory_mb, override_storage_mb, override_gpus, '
        'force_build, delete, env, etc.',
        'value': {},
    },
}

V4_EXTRA_PARAMS = deepcopy(COMMON_EXTRA_PARAMS)
V4_EXTRA_PARAMS['max_turns'].update(
    description='Maximum agent turns. None uses the Harbor agent default.',
    value=None,
)
V4_EXTRA_PARAMS['task_names'] = {
    'type': 'list',
    'description': 'Optional Harbor task names or glob patterns, e.g. terminal-bench/ctr-optimization.',
    'value': None,
}

V4_1_EXTRA_PARAMS = deepcopy(V4_EXTRA_PARAMS)
V4_1_EXTRA_PARAMS['environment_kwargs']['description'] += (
    ' E2B provider options such as docker_host go under `kwargs`. '
    'Leave prebuilt_template_id unset to preserve the official verifier image.'
)
V4_1_EXTRA_PARAMS['task_names'].update(
    description='Optional task directory names or glob patterns, e.g. bun-sourcemap-leak or ctr-*.',
)
V4_1_EXTRA_PARAMS['exclude_task_names'] = {
    'type': 'list',
    'description': 'Optional task directory names or glob patterns to exclude, e.g. the GPU tasks of the CPU-only subset.',
    'value': None,
}

SCIENCE_V0_1_EXTRA_PARAMS = deepcopy(V4_EXTRA_PARAMS)
SCIENCE_V0_1_EXTRA_PARAMS['environment_kwargs']['description'] += (
    ' E2B provider options such as docker_host go under `kwargs`. '
    'Leave prebuilt_template_id unset to preserve the official verifier image.'
)
SCIENCE_V0_1_EXTRA_PARAMS['task_names'].update(
    description=(
        'Optional Harbor task names or glob patterns, '
        'e.g. terminal-bench-science/symbolic-regression or terminal-bench-science/inverse-*.'
    ),
)
SCIENCE_V0_1_EXTRA_PARAMS['exclude_task_names'] = {
    'type': 'list',
    'description': (
        'Optional Harbor task names or glob patterns to exclude, '
        'e.g. terminal-bench-science/onsager-ising-lean for lower-storage environments.'
    ),
    'value': None,
}


def _validate_e2b_no_prebuilt_template(
    environment_type: str,
    environment_kwargs: Any,
    benchmark_label: str,
) -> None:
    """Keep the official verifier image when using E2B."""
    provider_kwargs = environment_kwargs.get('kwargs') if isinstance(environment_kwargs, Mapping) else None
    if (
        environment_type == 'e2b'
        and isinstance(provider_kwargs, Mapping)
        and provider_kwargs.get('prebuilt_template_id') is not None
    ):
        raise ValueError(
            f'{benchmark_label} on E2B does not support environment_kwargs.kwargs.prebuilt_template_id. '
            'Remove this option so Harbor uses the official verifier image.'
        )


def _validate_environment_requirements(environment_type: str):
    environment_type = (environment_type or '').strip().lower()
    if environment_type != 'docker':
        return

    if shutil.which('docker') is None:
        raise RuntimeError(
            "Terminal-Bench with environment_type='docker' requires the Docker CLI to be installed in the "
            'environment running EvalScope. Mounting /var/run/docker.sock only exposes the Docker daemon socket; '
            'it does not provide the docker command. Install the Docker CLI in the container or switch '
            "environment_type to 'daytona', 'e2b', or 'modal'."
        )


def _phase_timeout_options(
    timeout_sec: Optional[float], timeout_multiplier: Optional[float], phase: str
) -> Tuple[Optional[float], Optional[float]]:
    if timeout_sec is not None and timeout_multiplier is not None:
        raise ValueError(f'{phase}_timeout_sec cannot be combined with {phase}_timeout_multiplier.')
    if timeout_sec is not None:
        if timeout_sec <= 0:
            raise ValueError(f'{phase}_timeout_sec must be positive.')
        return float(timeout_sec), 1.0
    if timeout_multiplier is not None and timeout_multiplier <= 0:
        raise ValueError(f'{phase}_timeout_multiplier must be positive.')
    return None, timeout_multiplier


class _TerminalBenchBase(AgentAdapter):
    """Shared logic for Terminal-Bench adapters."""

    hub_dataset_name: str = ''
    min_harbor_version: Optional[str] = None
    max_harbor_version: Optional[str] = None
    _suppress_doc_sample_example = True
    _suppress_doc_prompt_statistics = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        check_import('harbor', extra='terminal_bench', raise_error=True, feature_name=self.pretty_name)
        self._check_harbor_version()
        self.environment_type = self.extra_params.get('environment_type', 'docker')
        self.agent_name = self.extra_params.get('agent_name', 'terminus-2')
        self.timeout_multiplier = self.extra_params.get('timeout_multiplier', 1.0)
        self.agent_timeout_sec, self.agent_timeout_multiplier = _phase_timeout_options(
            self.extra_params.get('agent_timeout_sec'), self.extra_params.get('agent_timeout_multiplier'), 'agent'
        )
        self.verifier_timeout_sec, self.verifier_timeout_multiplier = _phase_timeout_options(
            self.extra_params.get('verifier_timeout_sec'),
            self.extra_params.get('verifier_timeout_multiplier'),
            'verifier',
        )
        self.max_turns = self.extra_params.get('max_turns', 200)
        self.environment_kwargs = self.extra_params.get('environment_kwargs', {})

    def _check_harbor_version(self) -> None:
        """Reject unsupported Harbor versions before any dataset or environment I/O."""
        if self.min_harbor_version is None and self.max_harbor_version is None:
            return

        harbor_version = version('harbor')
        installed_version = Version(harbor_version)
        too_old = self.min_harbor_version is not None and installed_version < Version(self.min_harbor_version)
        too_new = self.max_harbor_version is not None and installed_version >= Version(self.max_harbor_version)
        if too_old or too_new:
            raise ImportError(
                f'{self.pretty_name} requires Harbor>={self.min_harbor_version},<{self.max_harbor_version}; '
                f'found {harbor_version}. '
                "Please run `pip install --upgrade 'evalscope[terminal_bench]'`."
            )

    def _build_dataset_config(self) -> Any:
        """Return the Harbor dataset config this benchmark loads its tasks from."""
        from harbor.models.job.config import DatasetConfig

        return DatasetConfig(
            name=self.hub_dataset_name,
            ref=self.benchmark_meta.dataset_revision,
            task_names=self.extra_params.get('task_names'),
            overwrite=self.force_redownload,
            download_dir=Path(os.path.join(DEFAULT_EVALSCOPE_CACHE_DIR, self.name)),
        )

    def _dataset_location(self) -> str:
        """Return the location recorded for loaded samples."""
        return self.hub_dataset_name

    def load(self):
        _validate_environment_requirements(self.environment_type)

        logger.info(f'Loading dataset for {self.pretty_name} from {self._dataset_location()}...')
        task_configs = AsyncioLoopRunner.run(self._build_dataset_config().get_task_configs())

        datasets = {}
        dataset = build_dataset_from_records(
            records=[tc.model_dump(mode='json') for tc in task_configs],
            sample_fields=self.record_to_sample,
            name=self.eval_split,
            location=self._dataset_location(),
            limit=self.limit,
            repeats=self.repeats,
            shuffle=self.shuffle,
            seed=None,
        )

        datasets[self.eval_split] = dataset

        test_dataset = DatasetDict(datasets)
        return test_dataset, None

    def record_to_sample(self, record) -> Sample:
        return Sample(input='', metadata=record)

    def _on_inference(self, model: Model, sample: Sample) -> InferenceResult:
        from harbor.models.trial.config import AgentConfig, EnvironmentConfig, TrialConfig, VerifierConfig
        from harbor.models.trial.config import TaskConfig as TrialTaskConfig
        from harbor.trial.trial import Trial

        from .utils import HarborLLM

        env_kwargs = {k: v for k, v in self.environment_kwargs.items() if k != 'type'}
        environment_config = EnvironmentConfig(type=self.environment_type, **env_kwargs)

        agent_kwargs = {} if self.agent_name == 'codex' else {'max_turns': self.max_turns}
        if self.agent_name == 'terminus-2':
            agent_kwargs.update(
                {
                    'parser_name': 'json',
                    'enable_summarize': True,
                    'proactive_summarization_threshold': 8000,
                    'collect_rollout_details': False,
                }
            )

        agent_config = AgentConfig(
            name=self.agent_name,
            model_name=model.name,
            override_timeout_sec=self.agent_timeout_sec,
            kwargs=agent_kwargs,
        )

        trial_task_config = TrialTaskConfig.model_validate(sample.metadata)
        trial_config = TrialConfig(
            task=trial_task_config,
            trials_dir=Path(self.output_dir) / 'trials',
            agent=agent_config,
            verifier=VerifierConfig(override_timeout_sec=self.verifier_timeout_sec),
            environment=environment_config,
            timeout_multiplier=self.timeout_multiplier,
            agent_timeout_multiplier=self.agent_timeout_multiplier,
            verifier_timeout_multiplier=self.verifier_timeout_multiplier,
        )

        try:
            harbor_llm = HarborLLM(model=model) if self.agent_name == 'terminus-2' else None

            async def _run_trial():
                trial = await Trial.create(trial_config)
                if harbor_llm is not None:
                    trial.agent._llm = harbor_llm
                return await trial.run()

            result = AsyncioLoopRunner.run(_run_trial())
        except Exception as e:
            if hasattr(e, 'exceptions'):
                for i, sub_exc in enumerate(e.exceptions):
                    logger.warning(f'--- Sub-exception {i + 1} ---')
                    logger.warning(sub_exc)
            else:
                logger.warning(e)
            raise e

        result_dict = result.model_dump(mode='json')
        sample.metadata['result'] = result_dict

        output = ModelOutput.from_content(
            model=model.name,
            content=result_dict.get('trial_uri', ''),
        )
        trace, messages = self._load_harbor_trace(result_dict, harbor_llm.perf_metrics if harbor_llm else None)
        return InferenceResult(output=output, trace=trace, messages=messages)

    def _load_harbor_trace(
        self,
        result_dict: dict,
        perf_metrics: Optional[List[Any]] = None,
    ) -> Tuple[Optional[AgentTrace], Optional[List[ChatMessage]]]:
        trial_uri = result_dict.get('trial_uri') or ''
        if trial_uri.startswith('file://'):
            trajectory_path = Path(trial_uri[7:]) / 'agent' / 'trajectory.json'
        else:
            return None, None
        if not trajectory_path.exists():
            return None, None
        try:
            raw = json.loads(trajectory_path.read_text())
        except Exception:
            return None, None

        agent_info = raw.get('agent', {})
        model_name = agent_info.get('model_name')
        trace = AgentTrace(
            framework=agent_info.get('name', 'harbor'),
            environment=self.environment_type,
        )
        messages: List[ChatMessage] = []
        perf_index = 0
        prev_ts: Optional[float] = None

        for step in raw.get('steps', []):
            msg_id = uuid.uuid4().hex[:8]
            source = step.get('source', '')
            content = step.get('message', '')
            step_id = step.get('step_id', 0)

            ts_epoch: Optional[float] = None
            ts_raw = step.get('timestamp')
            if ts_raw:
                try:
                    ts_epoch = datetime.fromisoformat(ts_raw).timestamp()
                except (ValueError, TypeError):
                    pass

            if source == 'agent':
                latency_ms = round((ts_epoch - prev_ts) * 1000) if ts_epoch and prev_ts else None

                tool_calls = []
                for tc in step.get('tool_calls', []):
                    tool_calls.append(
                        ToolCall(
                            id=tc.get('tool_call_id', uuid.uuid4().hex[:8]),
                            function=ToolFunction(
                                name=tc.get('function_name', 'bash_command'),
                                arguments=tc.get('arguments', {}),
                            ),
                        )
                    )
                messages.append(
                    ChatMessageAssistant(
                        id=msg_id,
                        content=content,
                        model=model_name,
                        tool_calls=tool_calls or None,
                        perf_metrics=(
                            perf_metrics[perf_index] if perf_metrics and perf_index < len(perf_metrics) else None
                        ),
                    )
                )
                perf_index += 1
                token_usage = None
                step_metrics = step.get('metrics')
                if step_metrics:
                    token_usage = {
                        'input': step_metrics.get('prompt_tokens', 0),
                        'output': step_metrics.get('completion_tokens', 0),
                    }
                trace.add(
                    AgentTraceEvent(
                        step=step_id,
                        type=EventType.MODEL_GENERATE,
                        message_id=msg_id,
                        timestamp=ts_epoch or 0,
                        latency_ms=latency_ms,
                        token_usage=token_usage,
                    )
                )

                for tc in tool_calls:
                    trace.add(
                        AgentTraceEvent(
                            step=step_id,
                            type=EventType.TOOL_CALL,
                            timestamp=ts_epoch or 0,
                            payload={'id': tc.id, 'name': tc.function.name, 'arguments': tc.function.arguments},
                        )
                    )

                obs = step.get('observation', {})
                results = obs.get('results', [])
                for i, result in enumerate(results):
                    tool_msg_id = uuid.uuid4().hex[:8]
                    # Harbor batches N keystrokes per step but returns one
                    # combined terminal observation.  Link the (single) result
                    # to the last tool_call so the UI shows it after all calls.
                    link_idx = len(tool_calls) - 1 if len(results) == 1 and tool_calls else i
                    call_id = tool_calls[link_idx].id if link_idx < len(tool_calls) else None
                    fn_name = tool_calls[link_idx].function.name if link_idx < len(tool_calls) else 'bash_command'
                    messages.append(
                        ChatMessageTool(
                            id=tool_msg_id,
                            content=result.get('content', ''),
                            tool_call_id=call_id,
                            function=fn_name,
                        )
                    )
                    trace.add(
                        AgentTraceEvent(
                            step=step_id,
                            type=EventType.TOOL_RESULT,
                            message_id=tool_msg_id,
                            timestamp=ts_epoch or 0,
                            payload={'id': call_id},
                        )
                    )
            else:
                messages.append(ChatMessageUser(id=msg_id, content=content))
                trace.add(
                    AgentTraceEvent(
                        step=step_id,
                        type=EventType.ENV_EXEC,
                        message_id=msg_id,
                        timestamp=ts_epoch or 0,
                        payload={'source': source},
                    )
                )

            if ts_epoch:
                prev_ts = ts_epoch

        metrics = raw.get('final_metrics', {})
        if metrics:
            trace.add(
                AgentTraceEvent(
                    step=len(raw.get('steps', [])),
                    type=EventType.SUBMIT,
                    token_usage={
                        'input': metrics.get('total_prompt_tokens', 0),
                        'output': metrics.get('total_completion_tokens', 0),
                        'cached': metrics.get('total_cached_tokens', 0),
                    },
                )
            )
        return trace, messages

    @staticmethod
    def _format_exception_error(trial_uri: str, exception_info: Any) -> str:
        if isinstance(exception_info, dict):
            exc_type = exception_info.get('exception_type') or exception_info.get('type') or 'UnknownHarborError'
            exc_msg = exception_info.get('message') or exception_info.get('exception_message')
            exc_msg = exc_msg or 'no message provided'
        else:
            exc_type = type(exception_info).__name__
            exc_msg = str(exception_info)
        return f'Terminal-Bench trial {trial_uri} failed with {exc_type}: {exc_msg}'

    @staticmethod
    def _extract_reward_value(result: dict[str, Any], trial_uri: str) -> float:
        verifier_result = result.get('verifier_result')
        if verifier_result is None:
            raise RuntimeError(
                f'Terminal-Bench trial {trial_uri} returned an invalid result: verifier_result is missing or null.'
            )
        if not isinstance(verifier_result, dict):
            raise RuntimeError(
                f'Terminal-Bench trial {trial_uri} returned an invalid result: verifier_result must be an object.'
            )

        rewards = verifier_result.get('rewards')
        if rewards is None:
            raise RuntimeError(
                f'Terminal-Bench trial {trial_uri} returned an invalid result: rewards is missing or null.'
            )
        if not isinstance(rewards, dict):
            raise RuntimeError(
                f'Terminal-Bench trial {trial_uri} returned an invalid result: rewards must be an object.'
            )
        if 'reward' not in rewards:
            raise RuntimeError(f'Terminal-Bench trial {trial_uri} returned an invalid result: reward is missing.')

        reward = rewards['reward']
        if isinstance(reward, bool) or not isinstance(reward, Real):
            raise RuntimeError(f'Terminal-Bench trial {trial_uri} returned an invalid reward: {reward!r}.')

        reward = float(reward)
        if not math.isfinite(reward) or not 0.0 <= reward <= 1.0:
            raise RuntimeError(f'Terminal-Bench trial {trial_uri} returned an invalid reward: {reward!r}.')
        return reward

    @classmethod
    def _extract_valid_reward(cls, result: Any) -> float:
        if not isinstance(result, dict):
            raise RuntimeError('Terminal-Bench trial <unknown> returned an invalid result: expected an object.')

        trial_uri = result.get('trial_uri') or '<unknown>'
        exception_info = result.get('exception_info')
        if exception_info:
            raise RuntimeError(cls._format_exception_error(trial_uri, exception_info))

        return cls._extract_reward_value(result, trial_uri)

    def match_score(
        self,
        original_prediction: str,
        filtered_prediction: str,
        reference: str,
        task_state: Any,
    ) -> Score:
        result = task_state.metadata.get('result', {})
        reward = self._extract_valid_reward(result)
        score = Score(
            extracted_prediction=filtered_prediction,
            prediction=original_prediction,
            value={'acc': reward},
            metadata=result,
        )
        return score


@register_benchmark(
    BenchmarkMeta(
        name='terminal_bench_v2',
        pretty_name='Terminal-Bench-2.0',
        tags=[Tags.CODING],
        description="""
## Overview

Terminal-Bench v2 is a command-line benchmark suite that evaluates AI agents on 89 real-world, multi-step terminal tasks. Tasks range from compiling and debugging to system administration, running within isolated containers with rigorous validation.

## Task Description

- **Task Type**: Command-Line Agent Evaluation
- **Input**: Terminal task specification
- **Output**: Task completion via agent actions
- **Domains**: System administration, compilation, debugging, file operations

## Key Features

- 89 real-world terminal tasks
- Multi-step task completion requirements
- Isolated container execution environment
- Binary scoring (0/1) with auto-validation
- Multiple agent types supported (terminus-2, claude-code, codex, etc.)

## Evaluation Notes

- Requires **Python>=3.12** and `pip install evalscope[terminal_bench]`
- Environment options: docker, daytona, e2b, modal
- Supports E2B through Harbor: install `harbor[e2b]` and set `extra_params.environment_type='e2b'` to run without local Docker or local task-image downloads. See the [sandbox guide](https://evalscope.readthedocs.io/en/latest/user_guides/sandbox.html#e2b).
- Configurable agent types and timeout settings
- Maximum turns configurable (default: 200)
- [Usage Example](https://evalscope.readthedocs.io/en/latest/third_party/terminal_bench.html)
""",
        dataset_id='https://hub.harborframework.com/datasets/terminal-bench/terminal-bench-2/latest',
        metric_list=['acc'],
        eval_split='test',
        prompt_template='{question}',
        extra_params=COMMON_EXTRA_PARAMS,
        evaluation_version='v1.1',
    )
)
class TerminalBenchV2Adapter(_TerminalBenchBase):
    hub_dataset_name = 'terminal-bench/terminal-bench-2'


@register_benchmark(
    BenchmarkMeta(
        name='terminal_bench_v2_1',
        pretty_name='Terminal-Bench-2.1',
        tags=[Tags.CODING],
        description="""
## Overview

Terminal-Bench v2.1 is an improved iteration of Terminal-Bench 2.0, with 26 task fixes addressing bugs, timeout adjustments, and reward hacking prevention. Recommended over v2.0 for new evaluations.

## Task Description

- **Task Type**: Command-Line Agent Evaluation
- **Input**: Terminal task specification
- **Output**: Task completion via agent actions
- **Domains**: System administration, compilation, debugging, file operations

## Key Features

- Verified iteration of Terminal-Bench 2.0 with 26 task fixes
- Improved robustness against reward hacking
- Isolated container execution environment
- Binary scoring (0/1) with auto-validation
- Multiple agent types supported (terminus-2, claude-code, codex, etc.)

## Evaluation Notes

- Requires **Python>=3.12** and `pip install evalscope[terminal_bench]`
- Environment options: docker, daytona, e2b, modal
- Supports E2B through Harbor: install `harbor[e2b]` and set `extra_params.environment_type='e2b'` to run without local Docker or local task-image downloads. See the [sandbox guide](https://evalscope.readthedocs.io/en/latest/user_guides/sandbox.html#e2b).
- Configurable agent types and timeout settings
- Maximum turns configurable (default: 200)
- [Usage Example](https://evalscope.readthedocs.io/en/latest/third_party/terminal_bench.html)
""",
        dataset_id='https://hub.harborframework.com/datasets/terminal-bench/terminal-bench-2-1/latest',
        metric_list=['acc'],
        eval_split='test',
        prompt_template='{question}',
        extra_params=COMMON_EXTRA_PARAMS,
        evaluation_version='v1.1',
    )
)
class TerminalBenchV2_1Adapter(_TerminalBenchBase):
    hub_dataset_name = 'terminal-bench/terminal-bench-2-1'


@register_benchmark(
    BenchmarkMeta(
        name='terminal_bench_v4',
        pretty_name='Terminal-Bench-4.0',
        tags=[Tags.CODING],
        description="""
## Overview

Terminal-Bench 4.0 evaluates agents on 66 challenging terminal tasks using the official Harbor harness. It calibrates task resources, fixes task instructions and verifiers, and removes tasks that no longer provide useful differentiation.

## Task Description

- **Task Type**: Command-Line Agent Evaluation
- **Input**: Task instructions and an isolated runtime environment
- **Output**: Agent-produced artifacts and task completion, checked by the official verifier
- **Domain**: Software engineering, machine learning, security, science, and operations

## Key Features

- Fixed upstream dataset revision **4.0.0**, with content-addressed task versions
- 66 tasks, including 11 multi-container tasks and 3 tasks requiring an H100 GPU
- Separate verifier environments for all tasks, including a task with a GPU verifier
- Official agent timeout of 8 hours per task; task-specific CPU, memory, and verifier budgets
- Configurable Harbor agents, explicit task-name filtering, and repeated evaluation

## Evaluation Notes

- Requires **Python>=3.12**, **Harbor>=0.14.0,<1.0.0**, and `pip install 'evalscope[terminal_bench]'`
- Scores are the mean of valid official verifier rewards (0/1); failed trials and invalid rewards are not valid scores
- Defaults to Docker and terminus-2; terminus-2 uses the configured EvalScope model, while external CLI agents use their own API credentials
- Full evaluation requires a Docker host with H100 GPU access and multi-container support; Modal is an alternative with `harbor[modal]` and account credentials
- Task resources and timeouts are inherited from upstream; max_turns defaults to None, using the Harbor agent default
- Use task_names for an explicit debugging subset and repeats for repeated trials; subset results and results from older benchmark versions are not directly comparable to a full 4.0 evaluation
- [Usage Example](https://evalscope.readthedocs.io/en/latest/third_party/terminal_bench.html)
""",
        dataset_id='https://hub.harborframework.com/datasets/terminal-bench/terminal-bench/4',
        dataset_revision='4.0.0',
        metric_list=['acc'],
        eval_split='test',
        prompt_template='{question}',
        extra_params=V4_EXTRA_PARAMS,
        evaluation_version='v1.0',
    )
)
class TerminalBenchV4Adapter(_TerminalBenchBase):
    """Run the fixed Terminal-Bench 4.0 dataset through Harbor."""

    hub_dataset_name = 'terminal-bench/terminal-bench'
    min_harbor_version = '0.14.0'
    max_harbor_version = '1.0.0'


@register_benchmark(
    BenchmarkMeta(
        name='terminal_bench_v4_1',
        pretty_name='Terminal-Bench-4.1',
        tags=[Tags.CODING],
        description="""
## Overview

Terminal-Bench 4.1 evaluates agents on 66 terminal tasks using the official Harbor harness.

## Task Description

- **Task Type**: Command-line agent evaluation
- **Input**: Task instructions and an isolated terminal environment
- **Output**: Task completion and artifacts checked by the official verifier
- **Domain**: Software engineering, machine learning, security, science, and operations

## Key Features

- Keeps the 4.0 task set and strengthens its verifiers.
- The official prebuilt task bundle is mirrored on ModelScope.

## Evaluation Notes

- Accuracy is the mean of valid official verifier rewards (0 or 1).
- Requires Python 3.12+, Harbor 0.28.0 to below 1.0.0, and `pip install 'evalscope[terminal_bench]'`.
  The default setup uses Docker and terminus-2.
- A full run includes multi-container tasks and three tasks requiring an H100 GPU. On E2B, select the CPU tasks.
- [Setup and usage](https://evalscope.readthedocs.io/en/latest/third_party/terminal_bench.html)
""",
        dataset_id='evalscope/terminal-bench',
        dataset_revision='v4.1.0',
        metric_list=['acc'],
        eval_split='test',
        prompt_template='{question}',
        extra_params=V4_1_EXTRA_PARAMS,
        evaluation_version='v1.0',
    )
)
class TerminalBenchV4_1Adapter(_TerminalBenchBase):
    """Run Terminal-Bench 4.1 from the ModelScope mirror through Harbor."""

    min_harbor_version = '0.28.0'
    max_harbor_version = '1.0.0'
    _tasks_dir: Optional[Path] = None

    def __init__(self, **kwargs: Any) -> None:
        """Keep the official verifier image when using E2B."""
        super().__init__(**kwargs)
        _validate_e2b_no_prebuilt_template(self.environment_type, self.environment_kwargs, 'Terminal-Bench 4.1')

    def _snapshot_tasks_dir(self) -> Path:
        """Download the ModelScope snapshot once and return its tasks directory."""
        if self._tasks_dir is None:
            snapshot_root = Path(
                DatasetHub(
                    data_id_or_path=self.dataset_id,
                    data_source=self.dataset_hub,
                    revision=self.dataset_revision,
                    force_redownload=self.force_redownload,
                    cache_dir=str(Path(DEFAULT_EVALSCOPE_CACHE_DIR) / self.name / 'snapshots'),
                ).download_snapshot()
            )
            tasks_dir = snapshot_root / 'tasks'
            if not tasks_dir.is_dir():
                raise FileNotFoundError(f'Terminal-Bench snapshot must contain a tasks directory: {tasks_dir}')
            self._tasks_dir = tasks_dir
        return self._tasks_dir

    def _build_dataset_config(self) -> Any:
        from harbor.models.job.config import DatasetConfig

        return DatasetConfig(
            path=self._snapshot_tasks_dir(),
            task_names=self.extra_params.get('task_names'),
            exclude_task_names=self.extra_params.get('exclude_task_names'),
        )

    def _dataset_location(self) -> str:
        return str(self._snapshot_tasks_dir())


@register_benchmark(
    BenchmarkMeta(
        name='terminal_bench_science_v0_1',
        pretty_name='Terminal-Bench-Science-0.1',
        tags=[Tags.CODING],
        description="""
## Overview

Terminal-Bench-Science 0.1 evaluates agents on 70 scientific research workflow tasks across five domains using the official Harbor harness.

## Task Description

- **Task Type**: Command-line agent evaluation
- **Input**: Scientific task instructions, datasets, and an isolated container environment
- **Output**: Research artifacts and task completion checked by the official separate verifier
- **Domain**: Life sciences, physical sciences, mathematical sciences, engineering sciences, and earth sciences

## Key Features

- Pinned to Harbor Hub release **0.1.0** with content-addressed task versions.
- 70 CPU-only tasks (0 GPU tasks), all using separate verifier environments, including 5 Docker Compose multi-container tasks.
- Task budgets inherit upstream settings (8-hour agent timeout, 1–4 CPUs, 2–16 GB RAM, 2–50 GB storage with a 10 GB median and 50 GB maximum on `terminal-bench-science/onsager-ising-lean`).

## Evaluation Notes

- Accuracy is the mean of valid official verifier rewards (0 or 1); failed trials and invalid rewards are excluded as errors.
- Requires Python 3.12+, Harbor 0.28.0 to below 1.0.0, and `pip install 'evalscope[terminal_bench]'`.
  The default setup uses Docker and terminus-2.
- Tasks build from Dockerfiles/Compose definitions rather than prebuilt images; on E2B, leave `environment_kwargs.kwargs.prebuilt_template_id` unset so Harbor preserves the separate verifier environment.
- Use `task_names` or `exclude_task_names` with Harbor Hub task names (for example `terminal-bench-science/symbolic-regression` or `terminal-bench-science/onsager-ising-lean`) for subset runs or lower-storage hosts.
- [Setup and usage](https://evalscope.readthedocs.io/en/latest/third_party/terminal_bench.html)
""",
        dataset_id='https://hub.harborframework.com/datasets/terminal-bench-science/terminal-bench-science/0.1.0',
        dataset_revision='0.1.0',
        metric_list=['acc'],
        eval_split='test',
        prompt_template='{question}',
        extra_params=SCIENCE_V0_1_EXTRA_PARAMS,
        evaluation_version='v1.0',
    )
)
class TerminalBenchScienceV0_1Adapter(_TerminalBenchBase):
    """Run the pinned Terminal-Bench-Science 0.1 dataset through Harbor."""

    hub_dataset_name = 'terminal-bench-science/terminal-bench-science'
    min_harbor_version = '0.28.0'
    max_harbor_version = '1.0.0'

    def __init__(self, **kwargs: Any) -> None:
        """Keep the official verifier image when using E2B."""
        super().__init__(**kwargs)
        _validate_e2b_no_prebuilt_template(self.environment_type, self.environment_kwargs, 'Terminal-Bench-Science 0.1')

    def _build_dataset_config(self) -> Any:
        from harbor.models.job.config import DatasetConfig

        return DatasetConfig(
            name=self.hub_dataset_name,
            ref=self.benchmark_meta.dataset_revision,
            task_names=self.extra_params.get('task_names'),
            exclude_task_names=self.extra_params.get('exclude_task_names'),
            overwrite=self.force_redownload,
            download_dir=Path(os.path.join(DEFAULT_EVALSCOPE_CACHE_DIR, self.name)),
        )

    @classmethod
    def _extract_valid_reward(cls, result: Any) -> float:
        if not isinstance(result, dict):
            raise RuntimeError('Terminal-Bench trial <unknown> returned an invalid result: expected an object.')

        reward_valid = result.get('reward_valid')
        if reward_valid is None:
            return super()._extract_valid_reward(result)

        trial_uri = result.get('trial_uri') or '<unknown>'
        if not isinstance(reward_valid, bool):
            raise RuntimeError(
                f'Terminal-Bench trial {trial_uri} returned an invalid result: reward_valid must be a boolean.'
            )
        if not reward_valid:
            exception_info = result.get('exception_info')
            if exception_info:
                raise RuntimeError(cls._format_exception_error(trial_uri, exception_info))
            raise RuntimeError(f'Terminal-Bench trial {trial_uri} returned an invalid result: reward_valid is false.')

        return cls._extract_reward_value(result, trial_uri)

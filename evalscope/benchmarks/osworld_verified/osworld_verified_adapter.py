"""OSWorld-Verified with native function calls and the upstream E2B desktop."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

from evalscope.agent.strategies.function_calling import FunctionCallingStrategy
from evalscope.api.agent import AgentContext, NativeAgentConfig, ParsedAction, ToolExecutionOutput, run_agent_loop
from evalscope.api.benchmark import AgentLoopAdapter, BenchmarkMeta
from evalscope.api.dataset import Sample, build_dataset_from_records
from evalscope.api.dataset.dataset import Dataset
from evalscope.api.dataset.loader import DataLoader
from evalscope.api.evaluator import InferenceResult, TaskState
from evalscope.api.messages import ChatMessage, ChatMessageUser, ContentImage, ContentText
from evalscope.api.metric import Score
from evalscope.api.model import Model, ModelOutput
from evalscope.api.registry import register_benchmark
from evalscope.api.tool import ToolCall
from evalscope.constants import ScoreStatus, Tags
from evalscope.report import Report
from evalscope.utils.argument_utils import get_secret_value

from .actions import DESKTOP_TOOL, DesktopAction
from .runtime import (
    DEFAULT_TEMPLATE,
    OSWORLD_COMMIT,
    TASKS_HASH,
    TEMPLATE_VERSIONS,
    checkout,
    desktop_session,
    load_inventory,
    proxy_config,
    read_task,
)

_DESCRIPTION = """
## Overview

OSWorld-Verified evaluates how well a visual agent completes tasks on a real Ubuntu desktop.
Each episode uses a fresh E2B sandbox and the upstream OSWorld evaluator.

## Task Description

- **Task Type**: Interactive desktop control
- **Input**: A task instruction and a 1920 × 1080 screenshot after each action
- **Output**: One structured desktop tool call per turn, ending with DONE or FAIL
- **Domain**: Web browsing, office documents, development tools, media and operating system tasks

## Key Features

- The default split contains 312 tasks without a declared proxy or Google Drive requirement.
  It still needs network access for task assets and some websites.
- Select the `nogdrive` subset to include another 49 proxy-dependent tasks (361 total).
  Both subsets exclude the eight Google Drive tasks.
- The task definitions are pinned to [OSWorld](https://github.com/xlang-ai/OSWorld) commit `fc31a904`.
  These are v1 subsets and cannot be compared directly with full-suite or OSWorld 2.1 scores.

## Evaluation Notes

- The score is the mean official reward, including fractional credit. Invalid sessions are excluded.
  FAIL can earn credit on infeasible tasks. Setup or transport errors never generate FAIL.
- Use a vision model with native function calling. The default budget is 50 turns.
- Prepare the [E2B runner](https://github.com/e2b-dev/osworld-e2b) and set `OSWORLD_ROOT` and `E2B_API_KEY`.
  The `nogdrive` subset also requires `PROXY_CONFIG_FILE`.
- See the [setup and validation guide](https://github.com/modelscope/evalscope/blob/main/docs/en/third_party/osworld_verified.md).
"""

_PROMPT = (
    'Complete the user task in the Ubuntu desktop. Call desktop exactly once per turn. '
    'Use absolute pixels on the 1920x1080 screenshot, not normalized coordinates. '
    'Inspect the result of each action. Save any requested changes. Call DONE when finished '
    'or FAIL only when the task is infeasible. Do not return code or text actions.'
)


class _DesktopStrategy(FunctionCallingStrategy):
    def parse_output(self, output: ModelOutput, ctx: AgentContext) -> ParsedAction:
        if output.error:
            return ParsedAction(final_answer='')
        return super().parse_output(output, ctx)

    def prepare_messages(self, ctx: AgentContext) -> list[ChatMessage]:
        # Keep the complete trajectory on disk, but send at most three recent screenshots.
        messages = list(ctx.messages)
        seen = 0
        for index in reversed(range(len(messages))):
            message = messages[index]
            if not isinstance(message, ChatMessageUser) or isinstance(message.content, str):
                continue
            seen += 1
            if seen > 3:
                text = [part for part in message.content if isinstance(part, ContentText)]
                if text:
                    messages[index] = message.model_copy(update={'content': text})
                else:
                    del messages[index]
        return messages


@register_benchmark(
    BenchmarkMeta(
        name='osworld_verified',
        pretty_name='OSWorld-Verified',
        evaluation_version='v1.0',
        tags=[Tags.AGENT, Tags.FUNCTION_CALLING, Tags.MULTI_MODAL, Tags.MULTI_TURN],
        description=_DESCRIPTION,
        dataset_id='https://github.com/xlang-ai/OSWorld',
        dataset_revision=OSWORLD_COMMIT,
        subset_list=['default'],
        eval_split='test',
        prompt_template='{question}',
        metric_list=['reward'],
        primary_metric='reward',
        extra_params={
            'task_ids': {
                'type': 'list',
                'value': None,
                'description': 'Optional task UUIDs within the selected subset.',
            }
        },
    )
)
class OSWorldVerifiedAdapter(AgentLoopAdapter):
    """Evaluate a native desktop agent without exposing the evaluator to the model."""

    max_steps_default = 50

    def load_subset(self, subset: str, data_loader: type[DataLoader]) -> Dataset:
        """Load a pinned task manifest using the standard in-memory sampling pipeline."""
        if self.subset_list not in (['default'], ['nogdrive']):
            raise ValueError('Choose exactly one OSWorld subset: default or nogdrive.')
        if subset == 'nogdrive':
            proxy_config()
        root = checkout()
        records = [r for r in load_inventory(root) if subset == 'nogdrive' or not r['proxy']]
        ids = self.extra_params.get('task_ids')
        if ids is not None:
            available = {r['id'] for r in records}
            if not isinstance(ids, list) or not ids or not all(isinstance(i, str) and i in available for i in ids):
                raise ValueError(f'task_ids must be a non-empty list of task IDs in {subset}.')
            records = [r for r in records if r['id'] in ids]
        return build_dataset_from_records(
            records=records,
            sample_fields=self.record_to_sample,
            name=self.eval_split,
            location=str(root / 'evaluation_examples'),
            limit=self.limit,
            repeats=self.repeats,
            shuffle=self.shuffle,
            seed=self.seed,
            filter_func=self.sample_filter,
        )

    def record_to_sample(self, record: dict[str, Any]) -> Sample:
        """Expose the task goal but keep the setup and reward checks out of the prompt."""
        task = read_task(checkout(), record)
        return Sample(
            input=task['instruction'],
            target='1',
            tools=[DESKTOP_TOOL],
            metadata=dict(record, subset=self.current_subset_name),
        )

    def run_inference(self, model: Model, sample: Sample, output_dir: str, **kwargs: Any) -> TaskState:
        """Allocate a distinct artifact directory for every episode, including repeats."""
        path = Path(output_dir).resolve()
        base = next((p.parent for p in (path, *path.parents) if p.name == 'predictions'), path)
        directory = base / 'artifacts' / self.name / sample.metadata['subset'] / f'{sample.id}-{sample.metadata["id"]}'
        sample.metadata['artifact_dir'] = str(directory)
        return super().run_inference(model, sample, output_dir, **kwargs)

    def _on_inference(self, model: Model, sample: Sample) -> InferenceResult:
        agent = self._task_config.agent_config if self._task_config else None
        if agent and (
            not isinstance(agent, NativeAgentConfig)
            or agent.strategy != 'function_calling'
            or agent.tools
            or agent.mcp_servers
            or agent.environment
            or agent.environment_extra
            or agent.kwargs
        ):
            raise ValueError('OSWorld supports only native function calling with the built-in desktop tool.')
        sandbox = self._task_config.sandbox if self._task_config else None
        if sandbox and sandbox.enabled and sandbox.engine != 'e2b':
            raise ValueError('OSWorld-Verified requires E2B.')
        config = self._task_sandbox_config()
        manager = sandbox.manager_config if sandbox else {}
        key = get_secret_value((manager or {}).get('api_key')) or os.getenv('E2B_API_KEY')
        template = config.get('template') or DEFAULT_TEMPLATE
        metadata = sample.metadata
        metadata.update(template=template, osworld_commit=OSWORLD_COMMIT, manifest_sha256=TASKS_HASH)
        directory = Path(metadata['artifact_dir'])
        root = checkout()
        task = read_task(root, metadata)
        result = None
        try:
            with desktop_session(
                root, directory, template, key, metadata['proxy'], config.get('sandbox_timeout', 3600)
            ) as session:
                initial = session.request(task)
                message = ChatMessageUser(
                    content=[
                        ContentText(text=task['instruction']),
                        ContentImage(image=str(directory / initial['screenshot'])),
                    ]
                )

                async def handle_desktop(call: ToolCall, _: Any) -> ToolExecutionOutput:
                    action = DesktopAction.model_validate(call.function.arguments)
                    try:
                        observation = await asyncio.to_thread(
                            session.request, {'action_type': action.action, 'parameters': action.parameters()}
                        )
                    except (OSError, RuntimeError, ValueError) as exc:
                        metadata['runtime_error'] = str(exc)
                        return ToolExecutionOutput(text='Desktop unavailable', terminate=True)
                    if 'invalid_action' in observation:
                        return ToolExecutionOutput(text=observation['invalid_action'])
                    done = action.action in ('DONE', 'FAIL')
                    metadata['last_action'] = action.action
                    return ToolExecutionOutput(
                        text=action.action,
                        terminate=done,
                        final_answer=action.action if done else None,
                        attachments=[ContentImage(image=str(directory / observation['screenshot']))],
                    )

                result = run_agent_loop(
                    model=model,
                    strategy=_DesktopStrategy(
                        system_prompt=_PROMPT, include_submit_tool=False, max_tool_calls_per_turn=1
                    ),
                    handlers={'desktop': handle_desktop},
                    environment=None,
                    initial_messages=[message],
                    all_tools=[DESKTOP_TOOL],
                    max_steps=self._resolve_max_steps(agent),
                    sample_id=sample.id,
                    trace_strategy_name='function_calling',
                    trace_env_name='osworld_e2b',
                    validate_tool_arguments=True,
                )
                if result.final_output.error or result.final_output.stop_reason == 'model_length':
                    metadata['runtime_error'] = 'Model request failed'
                if not metadata.get('runtime_error'):
                    metadata['reward'] = session.request(None)['reward']
        except (OSError, RuntimeError, ValueError) as exc:
            metadata['runtime_error'] = str(exc)
        output = result.final_output if result else ModelOutput.from_content(model=model.name, content='')
        if metadata.get('runtime_error'):
            output.error = metadata['runtime_error']
        return InferenceResult(
            output=output, messages=result.messages if result else [], trace=result.trace if result else None
        )

    def _on_generate_report_end(self, report: Report, output_dir: str, **kwargs: Any) -> None:
        template = self._task_sandbox_config().get('template') or DEFAULT_TEMPLATE
        versions = TEMPLATE_VERSIONS if template == DEFAULT_TEMPLATE else 'Custom build, versions unverified'
        report.dataset_description += (
            f'\nRun subset `{self.subset_list[0]}`, OSWorld `{OSWORLD_COMMIT}`, manifest SHA-256 `{TASKS_HASH}`.\n'
            f'E2B template and build `{template}`. {versions}.\n'
        )

    def match_score(
        self, original_prediction: str, filtered_prediction: str, reference: str, task_state: TaskState
    ) -> Score:
        """Read the upstream result captured before closing the desktop, also on re-review."""
        metadata = task_state.metadata
        if metadata.get('runtime_error') or 'reward' not in metadata:
            return Score(
                status=ScoreStatus.INVALID_SESSION, explanation=metadata.get('runtime_error') or 'Missing reward'
            )
        return Score(value={'reward': metadata['reward']}, main_score_name='reward', prediction=original_prediction)

"""OSWorld-Verified with native function calls and the upstream E2B desktop."""

from __future__ import annotations

import asyncio
import os
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

from evalscope.agent.strategies.function_calling import FunctionCallingStrategy
from evalscope.api.agent import AgentContext, AgentLoopResult, ParsedAction, ToolExecutionOutput, run_agent_loop
from evalscope.api.benchmark import AgentLoopAdapter, BenchmarkMeta
from evalscope.api.dataset import Sample, build_dataset_from_records
from evalscope.api.dataset.dataset import Dataset
from evalscope.api.dataset.loader import DataLoader
from evalscope.api.evaluator import InferenceResult, TaskState
from evalscope.api.messages import ChatMessage, ChatMessageUser, ContentImage, ContentText
from evalscope.api.metric import Score
from evalscope.api.model import Model, ModelOutput
from evalscope.api.registry import register_benchmark
from evalscope.api.sandbox.engine import uses_e2b
from evalscope.api.tool import ToolCall
from evalscope.constants import ScoreStatus, Tags
from evalscope.report import Report
from evalscope.utils.argument_utils import get_secret_value

from .actions import ASK_USER_TOOL, DESKTOP_TOOL, DesktopAction
from .cloud import Desktop, Evaluator, desktop_session
from .runtime import (
    ASSET_REPO,
    ASSET_REVISION,
    DEFAULT_TEMPLATE,
    OSWORLD_COMMIT,
    TASKS_HASH,
    TEMPLATE_PATTERN,
    TEMPLATE_VERSIONS,
    checkout,
    history_files,
    load_inventory,
    proxy_config,
    read_task,
)

_DESCRIPTION = """
## Overview

OSWorld-Verified tests whether a model can use Ubuntu to edit documents, change settings and complete other everyday tasks.

## Task Description

- **Task Type**: Desktop control
- **Input**: A task instruction and desktop screenshots
- **Output**: One tool call per turn to click, type, use a shortcut or finish
- **Domain**: Browsers, office apps, coding, media and system settings

## Key Features

- Run 312 tasks by default, or 361 with a proxy and the `nogdrive` subset. Both sets exclude Google Drive.
- Task files and reference outputs come from ModelScope. Each task starts on a fresh E2B desktop. The default limit is 50 turns per task.

## Evaluation Notes

- The official evaluator checks the final desktop state. Scores average valid task rewards (0–1), including partial credit.
- If a task is impossible, only the `FAIL` action earns credit.
- Install `e2b>=2.63.0` and use a vision model with function calling. An E2B key with at least two sandbox slots is required.
- EvalScope prepares the official evaluator in a separate E2B sandbox and reuses it for the run. No local OSWorld or Docker is needed.
  [Try one task](../third_party/osworld_verified.md).
"""

_PROMPT = (
    'Complete the user task in the Ubuntu desktop. Call {tool} exactly once per turn. '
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
        execution_environments=('e2b',),
        pretty_name='OSWorld-Verified',
        evaluation_version='v1.1',
        tags=[Tags.AGENT, Tags.FUNCTION_CALLING, Tags.MULTI_MODAL, Tags.MULTI_TURN],
        description=_DESCRIPTION,
        dataset_id=ASSET_REPO,
        dataset_revision=ASSET_REVISION,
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

    fixed_agent_fields = AgentLoopAdapter.FIXED_TOOLS + ('environment', 'environment_extra')
    e2b_official_only = True
    sandbox_template_pattern = TEMPLATE_PATTERN
    sandbox_default_fields = ('template', 'sandbox_timeout')
    max_steps_default = 50
    desktop_prompt = _PROMPT

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._evaluator = Evaluator()

    def finalize(self, *args: Any, **kwargs: Any) -> None:
        """Release the shared evaluator even when inference failed."""
        try:
            self._evaluator.close()
        finally:
            super().finalize(*args, **kwargs)

    def validate_judge_strategy(self) -> None:
        """Reject forced rescoring before EvalScope updates the cached run configuration."""
        super().validate_judge_strategy()
        if self._task_config is not None and self._task_config.rerun_review:
            raise ValueError(
                f'{self.pretty_name} does not support rerun_review=True because scoring requires the live desktop. '
                'Resume with use_cache alone or start a new run to evaluate again.'
            )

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
        return self._build_dataset(records, root / 'evaluation_examples')

    def _build_dataset(self, records: list[dict[str, Any]], location: Path) -> Dataset:
        return build_dataset_from_records(
            records=records,
            sample_fields=self.record_to_sample,
            name=self.eval_split,
            location=str(location),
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

    def _episode(
        self, metadata: dict[str, Any], directory: Path, template: str, key: str, timeout: int
    ) -> tuple[AbstractContextManager[Desktop], dict[str, Any]]:
        metadata.update(template=template, osworld_commit=OSWORLD_COMMIT, manifest_sha256=TASKS_HASH)
        task = read_task(checkout(), metadata)
        metadata.update(asset_repo=ASSET_REPO, asset_revision=ASSET_REVISION)
        return desktop_session(
            self._evaluator,
            directory,
            template,
            key,
            metadata['proxy'],
            timeout,
            repo='xlang-ai/OSWorld',
            commit=OSWORLD_COMMIT,
            task_id=metadata['id'],
            files=history_files(task, self.dataset_dir),
        ), task

    def _on_inference(self, model: Model, sample: Sample) -> InferenceResult:
        agent = self._task_config.agent_config if self._task_config else None
        if not self.accepts_agent_config(agent):
            raise ValueError('OSWorld supports only native function calling with the built-in desktop tool.')
        sandbox = self._task_config.sandbox if self._task_config else None
        if sandbox and sandbox.enabled and not uses_e2b(sandbox):
            raise ValueError('OSWorld requires E2B.')
        config = self._task_sandbox_config()
        manager = sandbox.manager_config if sandbox else {}
        key = get_secret_value((manager or {}).get('api_key')) or os.getenv('E2B_API_KEY')
        template = config.get('template') or DEFAULT_TEMPLATE
        metadata = sample.metadata
        directory = Path(metadata['artifact_dir'])
        result = None
        try:
            episode, task = self._episode(metadata, directory, template, key, config.get('sandbox_timeout', 3600))
            with episode as session:
                initial = session.request(task)
                while True:
                    phase = self._run_phase(
                        model,
                        sample,
                        session,
                        initial,
                        initial.get('instruction') or task.get('instruction'),
                        self._resolve_max_steps(agent),
                    )
                    if result is None:
                        result = phase
                    else:
                        offset = result.trace.max_steps
                        result.messages.extend(phase.messages)
                        result.trace.events.extend(
                            event.model_copy(update={'step': offset + event.step}) for event in phase.trace.events
                        )
                        result.trace.max_steps += phase.trace.max_steps
                        if result.trace.total_usage and phase.trace.total_usage:
                            result.trace.total_usage += phase.trace.total_usage
                        result.final_output = phase.final_output
                    if phase.final_output.error or phase.final_output.stop_reason == 'model_length':
                        metadata['runtime_error'] = 'Model request failed'
                    if metadata.get('runtime_error'):
                        break
                    evaluation = session.request(None)
                    if 'reward' in evaluation:
                        metadata['reward'] = evaluation['reward']
                        if 'partial_scores' in evaluation:
                            metadata['partial_scores'] = evaluation['partial_scores']
                        break
                    if not evaluation.get('instruction') or not evaluation.get('screenshot'):
                        raise RuntimeError('Missing OSWorld reward or next phase')
                    initial = evaluation
        except (OSError, RuntimeError, ValueError) as exc:
            metadata['runtime_error'] = str(exc)
        output = result.final_output if result else ModelOutput.from_content(model=model.name, content='')
        if metadata.get('runtime_error'):
            output.error = metadata['runtime_error']
        return InferenceResult(
            output=output, messages=result.messages if result else [], trace=result.trace if result else None
        )

    def _run_phase(
        self, model: Model, sample: Sample, session: Desktop, initial: dict[str, Any], instruction: str, max_steps: int
    ) -> AgentLoopResult:
        metadata = sample.metadata
        directory = Path(metadata['artifact_dir'])
        message = ChatMessageUser(
            content=[
                ContentText(text=instruction),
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

        tools = [DESKTOP_TOOL]
        handlers = {'desktop': handle_desktop}
        tool = 'desktop'
        if initial.get('ask_user'):

            async def ask_user(call: ToolCall, _: Any) -> ToolExecutionOutput:
                try:
                    response = await asyncio.to_thread(
                        session.request, {'question': call.function.arguments['question']}
                    )
                    return ToolExecutionOutput(text=response['answer'])
                except (OSError, RuntimeError, ValueError) as exc:
                    metadata['runtime_error'] = str(exc)
                    return ToolExecutionOutput(text='User simulator unavailable', terminate=True)

            tools.append(ASK_USER_TOOL)
            handlers['ask_user'] = ask_user
            tool = 'either desktop or ask_user'

        return run_agent_loop(
            model=model,
            strategy=_DesktopStrategy(
                system_prompt=self.desktop_prompt.format(tool=tool),
                include_submit_tool=False,
                max_tool_calls_per_turn=1,
            ),
            handlers=handlers,
            environment=None,
            initial_messages=[message],
            all_tools=tools,
            max_steps=max_steps,
            sample_id=sample.id,
            trace_strategy_name='function_calling',
            trace_env_name='osworld_e2b',
            validate_tool_arguments=True,
        )

    def _on_generate_report_end(self, report: Report, output_dir: str, **kwargs: Any) -> None:
        template = self._task_sandbox_config().get('template') or DEFAULT_TEMPLATE
        versions = TEMPLATE_VERSIONS if template == DEFAULT_TEMPLATE else 'Custom build, versions unverified'
        report.dataset_description += (
            f'\nRun subset `{self.subset_list[0]}`, OSWorld `{OSWORLD_COMMIT}`, manifest SHA-256 `{TASKS_HASH}`.\n'
            f'ModelScope assets `{ASSET_REPO}@{ASSET_REVISION}`.\n'
            f'E2B template and build `{template}`. {versions}.\n'
        )

    def match_score(
        self, original_prediction: str, filtered_prediction: str, reference: str, task_state: TaskState
    ) -> Score:
        """Read the official reward captured before the desktop was released."""
        metadata = task_state.metadata
        if metadata.get('runtime_error') or 'reward' not in metadata:
            return Score(
                status=ScoreStatus.INVALID_SESSION, explanation=metadata.get('runtime_error') or 'Missing reward'
            )
        return Score(value={'reward': metadata['reward']}, main_score_name='reward', prediction=original_prediction)

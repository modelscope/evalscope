"""Adapter that evaluates an externally generated business-agent eval set."""

from __future__ import annotations

import os
import uuid
from typing import TYPE_CHECKING, Any, Callable

import requests

from evalscope.api.benchmark import AgentAdapter, BenchmarkMeta
from evalscope.api.dataset import DatasetDict, Sample
from evalscope.api.evaluator import InferenceResult, TaskState
from evalscope.api.judge import JudgeContext, JudgeDefinition
from evalscope.api.messages import ChatMessageAssistant, ChatMessageSystem, ChatMessageUser, dict_to_chat_message
from evalscope.api.metric import SampleScore, Score
from evalscope.api.metric.semantics import MetricSelector
from evalscope.api.model import ModelOutput
from evalscope.api.registry import register_benchmark
from evalscope.benchmarks.project_eval.schema import (
    RUN_ID_KEY,
    RUNTIME_CHECKS_KEY,
    SNAPSHOT_FINGERPRINT_KEY,
    CheckResult,
    EvalTask,
    saved_checks,
    snapshot_fingerprint,
)
from evalscope.constants import ScoreStatus, ScoringPolicy, Tags

if TYPE_CHECKING:
    from evalscope.config import TaskConfig

Transport = Callable[..., Any]


class AgentProtocolError(RuntimeError):
    """The business agent replied with a payload the contract cannot interpret."""


def _post_json(url: str, payload: dict[str, Any], timeout: float) -> Any:
    response = requests.post(url, json=payload, timeout=timeout)
    response.raise_for_status()
    return response.json()


def chat_agent(
    base_url: str,
    task: EvalTask,
    session_id: str,
    run_id: str,
    transport: Transport | None = None,
    timeout: float = 60.0,
) -> tuple[list[ChatMessageAssistant], list[CheckResult] | None]:
    """Send one JSON envelope per user message; only the last turn's checks are the end state."""
    url = f'{base_url.rstrip("/")}/v1/eval/chat'
    replies: list[ChatMessageAssistant] = []
    check_results = None
    for message in [item.content for item in task.messages] or [task.question]:
        payload: dict[str, Any] = {'session_id': session_id, 'message': message, 'run_id': run_id}
        if task.system:
            payload['system'] = task.system
        if task.checks:
            payload['checks'] = [check.model_dump() for check in task.checks]
        data = (transport or _post_json)(url, payload, timeout)
        if not isinstance(data, dict) or not isinstance(data.get('reply'), str):
            raise AgentProtocolError('missing reply: expected a string')
        replies.append(ChatMessageAssistant(content=data['reply']))
        check_results = None
        if 'checks' in data:
            if str(data.get('run_id')) != run_id:
                raise AgentProtocolError('check results must echo the request run_id')
            try:
                check_results = [CheckResult.model_validate(item) for item in data['checks']]
            except (TypeError, ValueError) as exc:
                raise AgentProtocolError(f'invalid check result: {exc}') from exc
    return replies, check_results


@register_benchmark(
    BenchmarkMeta(
        name='project_eval',
        pretty_name='Project Eval',
        description=(
            '## Overview\n'
            'Evaluate externally generated business-agent eval sets against the end-state checks '
            'their harness reports.\n\n'
            '## Task Description\n'
            '- **Task Type**: Business-agent conversation with optional multi-turn user scripts.\n'
            '- **Input**: A JSONL task with a required question, optional user messages and checks.\n'
            '- **Output**: Agent reply and end-state check evidence.\n'
            '- **Domain**: Enterprise business agents with local or remote business state.\n\n'
            '## Key Features\n'
            '- Consumes externally authored eval sets; EvalScope does not read project source.\n'
            '- The harness executes the declared checks and reports structured results.\n\n'
            '## Evaluation Notes\n'
            '- Metric: task_pass.\n'
            '- A failed check scores 0; missing evidence leaves the sample out of the pass rate.\n'
        ),
        dataset_id='project_eval',
        subset_list=['default'],
        tags=[Tags.AGENT],
        metric_list=['task_pass'],
        primary_metric=MetricSelector(name='task_pass', aggregation='mean'),
        evaluation_version='v1.1',
    )
)
class ProjectEvalAdapter(AgentAdapter):
    """Consume eval_set.v1.jsonl and call the business agent through HTTP."""

    scoring_policy = ScoringPolicy.JUDGE_ONLY
    transport: Transport | None = None  # Overridable seam, so tests need no HTTP server.

    def __init__(self, benchmark_meta: BenchmarkMeta, task_config: 'TaskConfig | None' = None) -> None:
        super().__init__(benchmark_meta=benchmark_meta, task_config=task_config)
        self._tasks_by_id: dict[str, EvalTask] = {}

    def load_from_disk(self, use_local_loader: bool = False) -> tuple[DatasetDict, DatasetDict | None]:
        """The eval set is always a local JSONL file, so the local loader is always the right one."""
        return super().load_from_disk(use_local_loader=True)

    def load_dataset(self) -> DatasetDict:
        """Reject ids that would share one stateful session, whichever loader produced them."""
        self._tasks_by_id.clear()
        if self.repeats > 1:
            raise ValueError(
                f'project_eval does not support repeats > 1 (got {self.repeats}): each task drives one '
                'stateful business session keyed by its id, so repeated attempts would share state.'
            )
        dataset_dict = super().load_dataset()
        ids = [str(sample.metadata.get('id') or '') for dataset in dataset_dict.values() for sample in dataset]
        if len(ids) != len(set(ids)):
            raise ValueError('duplicate task id: each task drives one stateful business session keyed by its id')
        return dataset_dict

    def record_to_sample(self, record: dict[str, Any]) -> Sample:
        task = EvalTask.model_validate(record)
        self._tasks_by_id[task.id] = task
        messages = [ChatMessageSystem(content=task.system)] if task.system else []
        messages.extend(
            [dict_to_chat_message(message.model_dump()) for message in task.messages]
            or [ChatMessageUser(content=task.question)]
        )
        return Sample(id=0, input=messages, target=task.reference_answer, metadata=record)

    def _task_for(self, metadata: dict[str, Any]) -> EvalTask:
        """The task as the current eval set declares it, not as a cached row recorded it."""
        task = self._tasks_by_id.get(str(metadata.get('id') or ''))
        if task is None:
            raise AgentProtocolError(f'task {metadata.get("id")!r} is not part of the current eval set')
        return task

    # -- run-level evidence binding -----------------------------------------

    def _agent_url(self, task: EvalTask) -> str:
        configured = (self._task_config.dataset_args.get('project_eval') or {}) if self._task_config else {}
        base_url = (configured.get('agent_url') or os.environ.get(task.agent_url_env, '')).strip()
        if not base_url:
            raise AgentProtocolError(f'missing agent URL: set {task.agent_url_env} or dataset_args.agent_url')
        return base_url

    def _on_inference(self, model: Any, sample: Sample) -> InferenceResult:
        task = self._task_for(sample.metadata)
        base_url = self._agent_url(task)
        run_id = uuid.uuid4().hex
        replies, reported = chat_agent(base_url, task, task.id, run_id, self.transport)
        results = self._match_checks(task, reported)
        sample.metadata.update(
            {
                RUN_ID_KEY: run_id,
                SNAPSHOT_FINGERPRINT_KEY: snapshot_fingerprint(task, base_url),
                RUNTIME_CHECKS_KEY: [result.model_dump() for result in results],
            }
        )
        output = ModelOutput.from_content(
            model=getattr(model, 'name', None) or 'project-eval', content=replies[-1].content
        )
        base = sample.input if isinstance(sample.input, list) else [ChatMessageUser(content=sample.input)]
        transcript: list[Any] = []
        replies_iter = iter(replies)
        for message in base:
            transcript.append(message)
            if isinstance(message, ChatMessageUser):
                transcript.append(next(replies_iter))
        return InferenceResult(output=output, messages=transcript)

    @staticmethod
    def _match_checks(task: EvalTask, reported: list[CheckResult] | None) -> list[CheckResult]:
        """Order the harness results to match the task; a silent harness leaves them unresolved."""
        if not reported:
            return [
                CheckResult(check_id=check.id, status='unavailable', error='harness returned no results')
                for check in task.checks
            ]
        by_id = {result.check_id: result for result in reported}
        if len(by_id) != len(reported) or set(by_id) != {check.id for check in task.checks}:
            raise AgentProtocolError(
                f'harness check results do not match the task: expected {[c.id for c in task.checks]}, '
                f'got {list(by_id)}'
            )
        return [by_id[check.id] for check in task.checks]

    # -- cache hooks --------------------------------------------------------

    def is_prediction_cache_valid(self, task_state: TaskState, current_sample: Sample) -> bool:
        """Rows are keyed by index, so the row must belong to the task now sitting there."""
        return self._same_snapshot(current_sample.metadata, task_state.metadata)

    def is_review_cache_valid(self, task_state: TaskState, sample_score: SampleScore) -> bool:
        """Reusable only for the run that produced it: the snapshot cannot tell two runs apart."""
        saved = sample_score.sample_metadata if isinstance(sample_score.sample_metadata, dict) else {}
        run_id = task_state.metadata.get(RUN_ID_KEY)
        # A row without a run id predates run binding, so it cannot be attributed to this run.
        return bool(run_id) and run_id == saved.get(RUN_ID_KEY) and self._same_snapshot(task_state.metadata, saved)

    def _same_snapshot(self, current: dict[str, Any], saved: dict[str, Any] | None) -> bool:
        fingerprint = saved.get(SNAPSHOT_FINGERPRINT_KEY) if isinstance(saved, dict) else None
        try:
            task = self._task_for(current)
            return fingerprint is not None and fingerprint == snapshot_fingerprint(task, self._agent_url(task))
        except AgentProtocolError:
            return False

    # -- report wiring ------------------------------------------------------

    def judge_definition(self, context: JudgeContext) -> JudgeDefinition:
        """All checks passed scores 1; a confirmed failure scores 0; missing evidence is excluded."""
        metadata = context.task_state.metadata
        task = self._task_for(metadata)
        if metadata.get(SNAPSHOT_FINGERPRINT_KEY) != snapshot_fingerprint(task, self._agent_url(task)):
            raise AgentProtocolError('check definitions changed; rerun without cache for fresh evidence')
        saved = saved_checks(metadata)
        if task.checks and (saved is None or [r.check_id for r in saved] != [c.id for c in task.checks]):
            raise AgentProtocolError('missing saved end-state checks for the declared task checks')
        saved = saved or []

        # A task that declares no checks has nothing to fail, so it is excluded before any
        # saved evidence is read. Otherwise a confirmed failure outranks a sibling check that
        # could not be read: a failure is conclusive, an unread check is not.
        failed = next((r for r in saved if r.status == 'failed'), None)
        missing = next((r for r in saved if r.status == 'unavailable'), None)
        if not task.checks:
            value, status, reason = {}, ScoreStatus.EXCLUDED, 'task declares no checks; nothing to verify'
        elif failed is not None:
            value, status, reason = {'task_pass': 0.0}, ScoreStatus.SUCCESS, f'check failed: {failed.check_id}'
        elif missing is not None:
            value, status, reason = {}, ScoreStatus.EXCLUDED, f'evidence unavailable: {missing.check_id}'
        else:
            value, status, reason = {'task_pass': 1.0}, ScoreStatus.SUCCESS, 'all checks passed'

        score = Score(
            value=value,
            status=status,
            explanation=reason,
            prediction=context.original_prediction,
            extracted_prediction=context.filtered_prediction,
            metadata={
                'run_id': metadata.get(RUN_ID_KEY),
                'checks': [result.model_dump() for result in saved],
                'needs_review': status is ScoreStatus.EXCLUDED,
            },
        )
        return JudgeDefinition.skip(score, reason=reason)

"""CLI execution without the model proxy. The caller owns the workspace."""

import time
from typing import TYPE_CHECKING

from evalscope.api.agent import AgentEnvironment, AgentTrace
from evalscope.api.agent.trace import EventType
from evalscope.api.evaluator import InferenceResult
from evalscope.api.messages import ChatMessageAssistant, ChatMessageUser
from evalscope.api.model import ModelOutput
from evalscope.trace.convert import link_messages
from evalscope.trace.store import redact

from .routing import direct_endpoint
from .runners import AgentRunner, AgentRunResult, ExternalAgentTask

if TYPE_CHECKING:
    from evalscope.config import TaskConfig


async def run_direct(
    task: 'TaskConfig', request: ExternalAgentTask, env: AgentEnvironment, runner: AgentRunner
) -> tuple[AgentRunResult, InferenceResult]:
    """Collect CLI results before releasing the workspace, without fabricating model calls."""
    agent = task.agent_config
    endpoint = direct_endpoint(task)
    engine = getattr(env, 'engine', None) or getattr(env, 'name', None)
    if engine == 'enclave' and task.sandbox and task.sandbox.enabled:
        engine = task.sandbox.engine
    trace = AgentTrace(framework=agent.framework, environment=engine, strategy='direct')
    trace.add_event(step=0, type=EventType.RUN_START, payload={'framework': agent.framework, 'route': 'direct'})
    start = time.monotonic()
    try:
        result = await runner.run(task=request, env=env, bridge=endpoint)
    except Exception as exc:
        if getattr(exc, 'trace_events', None):
            exc.trace_events = tuple(
                event.model_copy(update={'payload': redact(event.payload, secret=endpoint.trial_token)})
                for event in exc.trace_events
            )
        if endpoint.trial_token in str(exc):
            raise RuntimeError(str(exc).replace(endpoint.trial_token, '[REDACTED]')) from None
        raise
    if result.metrics.get('returncode', 0) != 0:
        raise RuntimeError(f'{agent.framework} failed with exit code {result.metrics["returncode"]}.')
    result.output = result.output.replace(endpoint.trial_token, '[REDACTED]')
    result.final_answer = (result.final_answer or result.output).replace(endpoint.trial_token, '[REDACTED]')
    output = ModelOutput.from_content(model=task.model, content=result.final_answer)
    for event in result.events:
        # CLI events can include commands even when the session files are not exported.
        trace.add(event.model_copy(update={'payload': redact(event.payload, secret=endpoint.trial_token)}))
    messages = [ChatMessageUser(content=request.instruction), *link_messages(trace, output.model)]
    last = messages[-1]
    if (
        isinstance(last, ChatMessageAssistant)
        and not last.tool_calls
        and last.text.strip() == output.message.text.strip()
    ):
        output.message.id = last.id
    else:
        messages.append(output.message)
    if result.final_answer:
        final_step = next(
            (e.step for e in reversed(trace.events) if e.message_id == output.message.id), len(result.events) + 1
        )
        trace.add_event(
            step=final_step,
            type=EventType.SUBMIT,
            message_id=output.message.id,
            payload={'source': 'cli', 'final_answer': result.final_answer},
        )
    trace.add_event(
        step=len(result.events) + 1,
        type=EventType.RUN_END,
        payload={'returncode': result.metrics.get('returncode', 0), 'wall_time': time.monotonic() - start},
    )
    return result, InferenceResult(output=output, messages=messages, trace=trace)

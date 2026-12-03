"""Invoke the official LOCA ReAct CLI and read its result files."""

import json
from typing import Any, Literal

from pydantic import BaseModel, Field

from evalscope.api.agent import AgentEnvironment, AgentTrace, EventType
from evalscope.api.agent.types import ExecResult
from evalscope.api.evaluator import InferenceResult
from evalscope.api.messages import ChatMessageAssistant, ChatMessageTool
from evalscope.api.model import ModelOutput
from evalscope.models.utils.openai import chat_messages_from_openai


class LocaEvaluation(BaseModel):
    """Fields emitted by the official evaluator when it finishes scoring."""

    status: Literal['success']
    accuracy: float = Field(ge=0, le=1)
    steps: int = Field(ge=0)
    feedback: str


def _checked_output(result: ExecResult, action: str, api_key: str) -> str:
    if result.returncode != 0:
        failure = 'timed out' if result.timed_out else f'exited with status {result.returncode}'
        details = result.stderr.replace(api_key, '[redacted]').strip()[-4096:]
        message = f'LOCA-Bench {action} {failure}.'
        raise RuntimeError(f'{message} {details}' if details else message)
    return result.stdout


async def run_react(
    *,
    environment: AgentEnvironment,
    configuration: dict[str, Any],
    model_id: str,
    api_key: str,
    api_url: str,
    max_context_size: int,
    max_tool_uses: int,
    harness_timeout: int,
    max_tokens: int | None,
    request_timeout: float | None,
    retries: int | None,
) -> tuple[InferenceResult, LocaEvaluation]:
    """Run one official episode and read its verdict and conversation from the sandbox."""
    command = [
        'loca',
        'run',
        '--strategy',
        'react',
        '--config-file',
        'config.json',
        '--output-dir',
        'output',
        '--model',
        model_id,
        '--max-workers',
        '1',
        '--max-context-size',
        str(max_context_size),
        '--max-tool-uses',
        str(max_tool_uses),
    ]
    if max_tokens is not None:
        command.extend(['--max-tokens', str(max_tokens)])
    if request_timeout is not None:
        command.extend(['--timeout', str(max(1, int(request_timeout)))])
    if retries is not None:
        command.extend(['--max-retries', str(max(1, retries))])

    try:
        setup = await environment.exec(
            ['bash', '-c', 'cat > config.json'], input=json.dumps({'configurations': [configuration]})
        )
        _checked_output(setup, 'configuration write', api_key)
        run = await environment.exec(
            command,
            timeout=harness_timeout,
            env={'LOCA_OPENAI_API_KEY': api_key, 'LOCA_OPENAI_BASE_URL': api_url},
        )
        _checked_output(run, 'runner', api_key)
        task_dir = f'output/tasks/{configuration["name"]}/state0'
        verdict_file = await environment.exec(['cat', f'{task_dir}/eval.json'])
        evaluation = LocaEvaluation.model_validate_json(_checked_output(verdict_file, 'verdict read', api_key))
        trajectory_file = await environment.exec(['cat', f'{task_dir}/trajectory.json'])
        trajectory = json.loads(_checked_output(trajectory_file, 'trajectory read', api_key))
    finally:
        await environment.close()

    history = trajectory['conversation']['full_messages_history']
    for message in history:
        if message.get('tool_calls') is None:
            message.pop('tool_calls', None)
    messages = chat_messages_from_openai(model_id, history)
    final = next((message.text for message in reversed(messages) if isinstance(message, ChatMessageAssistant)), '')
    trace = AgentTrace(framework='loca-bench', strategy='react', environment=configuration['name'])
    step = -1
    for message in messages:
        if isinstance(message, ChatMessageAssistant):
            step += 1
            trace.add_event(step=step, type=EventType.MODEL_GENERATE, message_id=message.id)
        elif isinstance(message, ChatMessageTool):
            trace.add_event(step=max(0, step), type=EventType.TOOL_RESULT, message_id=message.id)
    trace.add_event(step=max(0, step), type=EventType.RUN_END, payload=evaluation.model_dump())
    return InferenceResult(output=ModelOutput.from_content(model_id, final), messages=messages, trace=trace), evaluation

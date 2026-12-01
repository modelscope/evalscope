"""Invoke the official LOCA ReAct CLI and read its result files."""

import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import Any, Literal

from pydantic import BaseModel, Field

from evalscope.api.agent import AgentTrace, EventType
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


def _read_harness_json(path: Path, root: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError('The LOCA-Bench harness output must be a regular file in the sample workspace.')
    return json.loads(resolved.read_text(encoding='utf-8'))


def run_react(
    *,
    launcher: list[str],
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
    """Run one configuration in its own workspace and return the upstream verdict and conversation."""
    with TemporaryDirectory(prefix='evalscope-loca-') as workspace:
        root = Path(workspace).resolve()
        config_file = root / 'config.json'
        config_file.write_text(json.dumps({'configurations': [configuration]}), encoding='utf-8')
        output_dir = root / 'output'
        command = [
            *launcher,
            'run',
            '--strategy',
            'react',
            '--config-file',
            str(config_file),
            '--output-dir',
            str(output_dir),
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
        env = {
            'PATH': os.environ.get('PATH', os.defpath),
            'LOCA_OPENAI_API_KEY': api_key,
            'LOCA_OPENAI_BASE_URL': api_url,
        }
        # The launcher owns the isolated process lifecycle, including any MCP descendants.
        with TemporaryFile() as stderr:
            try:
                subprocess.run(
                    command,
                    cwd=root,
                    env=env,
                    check=True,
                    timeout=harness_timeout,
                    stdout=subprocess.DEVNULL,
                    stderr=stderr,
                )
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                stderr.seek(max(0, stderr.tell() - 4096))
                details = stderr.read().decode(errors='replace').replace(api_key, '[redacted]').strip()
                failure = (
                    f'timed out after {harness_timeout}s'
                    if isinstance(exc, subprocess.TimeoutExpired)
                    else f'exited with status {exc.returncode}'
                )
                message = f'LOCA-Bench launcher {failure}.'
                raise RuntimeError(f'{message} {details}' if details else message) from None
        task_dir = output_dir / 'tasks' / configuration['name'] / 'state0'
        evaluation = LocaEvaluation.model_validate(_read_harness_json(task_dir / 'eval.json', root))
        trajectory = _read_harness_json(task_dir / 'trajectory.json', root)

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

"""Standalone OSWorld process. Run with the pinned upstream interpreter, outside EvalScope."""

from __future__ import annotations

import json
import os
import sys
from contextlib import closing, redirect_stdout
from pathlib import Path
from typing import Any, Callable, TextIO


def _check_controller_response(call: Callable[..., Any]) -> Callable[..., Any]:
    # OSWorld ignores these return values inside execute_action() and evaluate().
    def checked(*args: Any, **kwargs: Any) -> Any:
        result = call(*args, **kwargs)
        if result is None or result is False:
            raise RuntimeError(f'OSWorld controller failed during {call.__name__}')
        return result

    return checked


def serve(out: TextIO) -> None:
    """Exchange one request and one response per turn, keeping screenshots on disk."""
    from desktop_env.desktop_env import DesktopEnv

    task = json.loads(input())
    artifacts = Path(os.environ['E2B_ATTEMPT_DIR'])
    with closing(
        DesktopEnv(
            provider_name='e2b',
            path_to_vm=os.environ['GUEST_TEMPLATE'],
            action_space='computer_13',
            headless=True,
            require_a11y_tree=False,
            enable_proxy=bool(task.get('proxy')),
            cache_dir=str(artifacts / 'cache'),
        )
    ) as env:
        observation = env.reset(task_config=task)
        if task.get('config') and not env.is_environment_used:
            raise RuntimeError('OSWorld setup retries exhausted')
        interact(env, observation, out, artifacts, {}, lambda: {'reward': float(env.evaluate())})


def interact(
    env: Any,
    observation: dict[str, Any],
    out: TextIO,
    artifacts: Path,
    initial: dict[str, Any],
    evaluate: Callable[[], dict[str, Any]],
) -> None:
    """Serve validated desktop actions until the client requests the live reward."""
    from desktop_env.actions import KEYBOARD_KEYS

    # reset() replaces both controllers. Keep the guards local to this episode.
    env.controller.execute_python_command = _check_controller_response(env.controller.execute_python_command)
    env.setup_controller.setup = _check_controller_response(env.setup_controller.setup)
    step = 0
    response = initial
    while True:
        image = observation.get('screenshot')
        if not image or not image.startswith(b'\x89PNG'):
            raise RuntimeError('Missing OSWorld screenshot')
        filename = f'{step:04d}.png'
        (artifacts / filename).write_bytes(image)
        print(json.dumps({'screenshot': filename, **response}), file=out, flush=True)
        request = sys.stdin.readline()
        if not request:
            return
        action = json.loads(request)
        if action is None:
            response = evaluate()
            if 'reward' in response:
                print(json.dumps(response, allow_nan=False), file=out, flush=True)
                return
            observation = {'screenshot': env.controller.get_screenshot()}
            step += 1
            continue
        if 'question' in action:
            response = {'answer': env.user_simulator.respond(action['question'])}
            continue
        params = action['parameters']
        keys = params.get('keys', [params['key']] if 'key' in params else [])
        if any(key.lower() not in KEYBOARD_KEYS for key in keys):
            response = {'invalid_action': 'Unknown keyboard key. Use PyAutoGUI key names.'}
            continue
        response = {}
        observation, _, _, _ = env.step(action)
        step += 1


if __name__ == '__main__':
    # Upstream libraries print to stdout, including during import.
    with redirect_stdout(sys.stderr):
        serve(sys.__stdout__)

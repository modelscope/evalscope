"""One official OSWorld process per task in the E2B evaluator sandbox."""

from __future__ import annotations

import json
import math
import os
import sys
from contextlib import closing, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, TextIO


def _check_controller_response(call: Callable[..., Any]) -> Callable[..., Any]:
    # OSWorld ignores these return values inside execute_action() and evaluate().
    def checked(*args: Any, **kwargs: Any) -> Any:
        result = call(*args, **kwargs)
        if result is None or result is False:
            raise RuntimeError(f'OSWorld controller failed during {call.__name__}')
        return result

    return checked


def _attach(config: dict[str, Any]) -> None:
    import bridge
    import desktop_env.desktop_env as desktop

    # The host owns both lifetimes. Never let a reset reuse a dirty guest.
    async def attach(manager: Any, generation: int, source: str | None, abandoned: Any) -> Any:
        if generation != 1 or source:
            raise RuntimeError('OSWorld setup requires a fresh desktop')
        guest = bridge.Guest(
            sandbox=SimpleNamespace(kill=lambda: None, set_timeout=lambda seconds: None),
            sandbox_id=config['id'],
            traffic_token=config['token'],
            hosts={int(p): host for p, host in config['hosts'].items()},
            generation=generation,
        )
        await manager._wait_ready(guest)
        return guest

    bridge.GuestManager._create = attach
    relay = bridge.Bridge(bridge.BridgeConfig.from_env())

    def revert(*args: Any) -> None:
        raise RuntimeError('OSWorld setup requires a fresh desktop')

    provider = SimpleNamespace(
        start_emulator=lambda *args: relay.start(),
        get_ip_address=lambda *args: f'127.0.0.1:{relay.server_port}:{relay.cdp_port}:0:{relay.vlc_port}',
        stop_emulator=lambda *args: relay.stop(),
        revert_to_snapshot=revert,
    )
    desktop.create_vm_manager_and_provider = lambda *args, **kwargs: (None, provider)


def save_result(result: Any, directory: Path) -> dict[str, Any]:
    """Persist the official result and return only the fields used by EvalScope."""
    score = float(result['score'] if isinstance(result, dict) else result)
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError('Invalid OSWorld score')
    (directory / 'result.json').write_text(json.dumps(result, allow_nan=False, default=str))
    response = {'reward': score}
    if isinstance(result, dict) and 'partial_scores' in result:
        response['partial_scores'] = result['partial_scores']
    return response


def desktop_env(artifacts: Path, proxy: bool) -> Any:
    """Attach the fresh desktop owned by the host for either OSWorld release."""
    from desktop_env.desktop_env import DesktopEnv

    env = DesktopEnv(
        provider_name='e2b',
        path_to_vm=os.environ['GUEST_TEMPLATE'],
        action_space='computer_13',
        headless=True,
        require_a11y_tree=False,
        enable_proxy=proxy,
        cache_dir=str(artifacts / 'cache'),
    )
    return closing(env)


def serve(out: TextIO) -> None:
    """Exchange one request and one response per turn, keeping screenshots on disk."""
    task = json.loads(input())
    artifacts = Path(os.environ['E2B_ATTEMPT_DIR'])
    with desktop_env(artifacts, bool(task.get('proxy'))) as env:
        observation = env.reset(task_config=task)
        if task.get('config') and not env.is_environment_used:
            raise RuntimeError('OSWorld setup retries exhausted')
        interact(env, observation, out, artifacts, {}, lambda: save_result(env.evaluate(), artifacts))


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
    # Keep upstream output and exceptions (potentially containing secrets) off the protocol stream.
    with redirect_stdout(sys.stderr):
        try:
            _attach(json.loads(input()))
            if Path(__file__).with_name('runner.py').exists():
                from runner import serve
            serve(sys.__stdout__)
        except Exception as exc:
            print(
                json.dumps({'error': f'OSWorld worker failed: {type(exc).__name__}'}), file=sys.__stdout__, flush=True
            )
            raise

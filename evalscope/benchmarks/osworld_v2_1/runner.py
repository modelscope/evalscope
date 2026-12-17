"""One official OSWorld 2.1 task per isolated Python process."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
from contextlib import closing
from pathlib import Path
from typing import Any, TextIO

if __package__:
    from evalscope.benchmarks.osworld_verified.worker import save_result
else:
    from worker import save_result


def evaluate(env: Any, directory: Path) -> dict[str, Any]:
    """Persist the official evaluator response before releasing the guest."""
    # A missing output can be a legitimate zero. A failed transfer of an existing file cannot.
    get_file = env.controller.get_file
    missing = set()

    def read_file(file_path: str) -> bytes | None:
        data = get_file(file_path)
        if data is None:
            missing.add(file_path)
        else:
            missing.discard(file_path)
        return data

    env.controller.get_file = read_file
    try:
        result = env.evaluate()
    finally:
        env.controller.get_file = get_file
    for path in missing:
        env.setup_controller.execute(['test', '!', '-e', path], check=True)
    return save_result(result, directory)


def finish_phase(env: Any, phases: list[dict[str, Any]], scores: list[float], directory: Path) -> dict[str, Any]:
    """Follow lib_run_single phase gates. Phase evaluators already apply their weights."""
    phase = phases[len(scores)]
    value = float(phase['evaluate'](env))
    if not math.isfinite(value):
        raise ValueError('Invalid phase score')
    scores.append(value)
    minimum = phase.get('gate_min_score')
    stop = (minimum is not None and value < minimum) or (phase.get('gate') and value <= 0.0)
    if stop or len(scores) == len(phases):
        return save_result({'score': round(max(0.0, min(1.0, sum(scores))), 4), 'phase_scores': scores}, directory)
    phase = phases[len(scores)]
    env._step_no = 0
    env.action_history.clear()
    env._traj_no += 1
    phase['setup'](env.setup_controller, use_proxy=env.current_use_proxy)
    time.sleep(phase.get('pause_after_setup_seconds', 5))
    env.instruction = phase['instruction']
    return {'instruction': env.instruction, 'ask_user': env.user_simulator is not None}


def reset(env: Any, task: Any) -> dict[str, Any]:
    """Restore the standard home folders and verify setup before the first model request."""
    env.setup_controller.execute(
        ['mkdir', '-p', '/home/user/Desktop', '/home/user/Downloads', '/home/user/Documents'], check=True
    )
    apps = {'wps', 'shotcut', 'freecad', 'reaper', 'musescore'}
    for app in task.related_apps:
        if app.lower() in apps:
            env.setup_controller.execute(['which', app.lower()], check=True)
    obs = env.reset(task_config=task)
    inputs = {
        '012': ['Desktop/STAT2602/my_mistakes.docx', 'Desktop/final_review/Q1_25May.pdf'],
        '040': [
            'Desktop/Valuation_Reporting_2024/2024_Q3/BEL_Cal_vFinal.xlsx',
            'Desktop/Valuation_Reporting_2024/2024_Q4/Raw_Inforce.csv',
        ],
        '051': [
            'Desktop/background.xcf',
            'Desktop/character1.png',
            'Desktop/character2.jpeg',
            'Desktop/character3.jpg',
            'Desktop/reference.png',
        ],
        '054': ['Pictures/group_photo_2022.jpeg', 'Pictures/brian.jpeg', 'Pictures/fred.jpg'],
        '099': ['Desktop/my_image.png'],
    }
    files = ['/home/user/' + p for p in inputs.get(task.id, [])]
    if files:
        env.setup_controller.execute(
            ['bash', '-c', 'for path in "$@"; do test -s "$path" || exit 1; done', 'check', *files], check=True
        )
    if task.id in ('051', '054'):
        env.setup_controller.execute(
            ['bash', '-c', "timeout 60 bash -c 'until wmctrl -lx | grep -qi gimp; do sleep 1; done'"], check=True
        )
        # The splash window precedes the image import dialogs.
        time.sleep(5)
    obs['screenshot'] = env.controller.get_screenshot()
    return obs


def serve(out: TextIO) -> None:
    """Load task code only after checking its release hash and outside the model process."""
    from desktop_env.desktop_env import DesktopEnv
    from task_loader import load_task_from_file
    from worker import interact

    record = json.loads(input())
    path = Path(record['task_path'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != record['task_sha256']:
        raise ValueError('OSWorld task file changed after loading')
    assets = Path(os.environ['OSWORLD_FILE_BASE_URL'])
    for name, expected in record['assets'].items():
        with (assets / name).open('rb') as asset:
            if hashlib.file_digest(asset, 'sha256').hexdigest() != expected:
                raise ValueError('OSWorld asset changed during upload')
    task = load_task_from_file(str(path))
    if task.id != record['id']:
        raise ValueError('Unexpected OSWorld task ID')
    if task.proxy and not os.environ.get('PROXY_CONFIG_FILE'):
        raise ValueError('This task requires an OSWorld proxy')
    if task.id == '054':
        # The upstream helper stages reference photos through the model-controlled guest.
        task._download_helper_zip = lambda env: str(assets / 'task_054/evaluation_photos.zip')
    if task.id == '051':
        # The upstream fallback attempts to install packages on the host.
        for name in ('identify', 'convert'):
            subprocess.run([name, '-version'], check=True, capture_output=True, timeout=10)
    artifacts = Path(os.environ['E2B_ATTEMPT_DIR'])
    with closing(
        DesktopEnv(
            provider_name='e2b',
            path_to_vm=os.environ['GUEST_TEMPLATE'],
            action_space='computer_13',
            headless=True,
            require_a11y_tree=False,
            enable_proxy=bool(task.proxy),
            cache_dir=str(artifacts / 'cache'),
        )
    ) as env:
        if task.volume_size:
            from desktop_env.providers.volume import verify_linux_guest_volume

            verify_linux_guest_volume(env.setup_controller, task.volume_size)
        obs = reset(env, task)
        phases = task.get_phases() if hasattr(task, 'get_phases') else []
        scores: list[float] = []
        if phases:
            env.instruction = phases[0]['instruction']
        if not env.instruction:
            raise ValueError('Missing OSWorld task instruction')

        def finish() -> dict[str, Any]:
            if phases:
                return finish_phase(env, phases, scores, artifacts)
            return evaluate(env, artifacts)

        interact(
            env,
            obs,
            out,
            artifacts,
            {'instruction': env.instruction, 'ask_user': env.user_simulator is not None},
            finish,
        )

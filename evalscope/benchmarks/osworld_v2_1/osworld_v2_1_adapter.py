"""OSWorld 2.1 desktop tasks on the shared E2B build."""

from __future__ import annotations

import ast
import json
import os
import uuid
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.dataset import Sample, build_dataset_from_records
from evalscope.api.dataset.dataset import Dataset
from evalscope.api.dataset.hub import download_dataset_snapshot
from evalscope.api.dataset.loader import DataLoader
from evalscope.api.registry import register_benchmark
from evalscope.benchmarks.osworld_verified.actions import DESKTOP_TOOL
from evalscope.benchmarks.osworld_verified.osworld_verified_adapter import OSWorldVerifiedAdapter
from evalscope.benchmarks.osworld_verified.runtime import DEFAULT_TEMPLATE, Desktop, desktop_session
from evalscope.constants import Tags
from evalscope.report import Report
from evalscope.utils.download_utils import file_sha256

from .prepare import ASSET_DIGEST, ASSET_REPO, ASSET_REVISION, OSWORLD_COMMIT, PROVIDER_COMMIT, TASK_REPO, TASK_REVISION

_MANIFEST = 'c54d428329be5ca72742a6becd49ee83cf739df5dea429bba182e1f3f21badfb'
_DESKTOP = ('012', '040', '051', '054', '099')
_DESCRIPTION = """
## Overview

OSWorld 2.1 tests whether a vision model can complete multi-step tasks on an Ubuntu desktop.

## Task Description

- **Task Type**: Desktop control
- **Input**: A task description and screenshots
- **Output**: One tool call per turn to control the desktop or ask the simulated user
- **Domain**: File management, spreadsheets, image editing and web research

## Key Features

- Start with five desktop tasks on the shared OSWorld-Verified E2B template. No local Docker or image build is needed.
- The official 82-task `offline` and 108-task `all` lists are available for separately provisioned environments.
- Each attempt starts on a fresh desktop. Set `task_ids` to select tasks and `agent_config.max_steps` to change the 50-turn limit per phase.

## Evaluation Notes

- Official task evaluators check the final desktop state and award 0–1 points. The report averages valid rewards.
- Report the subset, step budget and number of valid tasks. The shared template alone cannot run all 108 tasks.
- Some tasks require additional apps, disk space, a simulator, judges or self-hosted websites, even in the offline list.
- Request access to both ModelScope datasets and sign in. Use an E2B key and a vision model with function calling. [Setup guide](../third_party/osworld_v2_1.md).
"""


def checkout() -> Path:
    """Find the independently prepared V2 runner."""
    root = Path(os.getenv('OSWORLD_V2_ROOT', '~/.cache/osworld-v2-1')).expanduser().resolve()
    version = root / '.evalscope/version'
    if not version.is_file() or version.read_text() != f'{OSWORLD_COMMIT} {PROVIDER_COMMIT}':
        raise ValueError('Prepare OSWorld 2.1 and set OSWORLD_V2_ROOT. See docs/en/third_party/osworld_v2_1.md.')
    return root


def task_record(tasks: Path, task_id: str, digest: str) -> dict[str, str]:
    """Verify the gated file before reading its instruction without importing task code."""
    path = tasks / f'task_{task_id}.py'
    if not path.is_file() or file_sha256(path) != digest:
        raise ValueError(f'Missing or modified task {task_id}. Download the osworld-v2.1 task release.')
    # Dynamic instructions are resolved by the official task in the isolated worker.
    record = dict(id=task_id, task_path=str(path), task_sha256=digest, instruction=f'OSWorld 2.1 task {task_id}')
    for node in ast.parse(path.read_bytes()).body:
        if not isinstance(node, ast.ClassDef):
            continue
        for field in node.body:
            if isinstance(field, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == 'instruction' for t in field.targets
            ):
                if isinstance(field.value, ast.Constant) and isinstance(field.value.value, str):
                    record['instruction'] = field.value.value
    return record


def verify_assets(root: Path, assets: Path, task_id: str) -> None:
    """Verify task assets against the pinned ModelScope index before opening a sandbox."""
    index = root / '.evalscope/assets.json'
    if file_sha256(index) != ASSET_DIGEST:
        raise ValueError('Unexpected OSWorld asset index. Run prepare again.')
    for name, expected in json.loads(index.read_bytes()).items():
        if not name.startswith((f'task_{task_id}/', f'task_{task_id}_')):
            continue
        path = assets / name
        if not path.is_file():
            raise FileNotFoundError(f'Missing OSWorld asset {name}. Check OSWORLD_FILE_BASE_URL.')
        if file_sha256(path) != expected:
            raise ValueError(f'Wrong OSWorld 2.1 asset revision: {name}')


def task_ids(root: Path, subset: str) -> list[str]:
    """Read the released split order. The desktop selection is EvalScope-specific."""
    if subset == 'desktop':
        return list(_DESKTOP)
    splits = {
        'all': ('test_v2.json', '7f2c0f531d035dd6f5886c492b96739534385f8e5369e4c764295ad52bf6e7f4'),
        'offline': (
            'test_v2_offline_no_internet.json',
            'a14975fe0972530993d634d380ba574ecbd19b730d14716a392efe02faa62257',
        ),
    }
    if subset not in splits:
        raise ValueError('Choose one OSWorld 2.1 subset: desktop, offline or all.')
    name, digest = splits[subset]
    index = root / 'evaluation_examples' / name
    if file_sha256(index) != digest:
        raise ValueError(f'Unexpected OSWorld 2.1 split: {name}')
    return json.loads(index.read_bytes())['tasks']


@register_benchmark(
    BenchmarkMeta(
        name='osworld_v2_1',
        pretty_name='OSWorld 2.1',
        evaluation_version='v1.0',
        dataset_id=TASK_REPO,
        dataset_revision=TASK_REVISION,
        description=_DESCRIPTION,
        tags=[Tags.AGENT, Tags.FUNCTION_CALLING, Tags.MULTI_MODAL, Tags.MULTI_TURN],
        subset_list=['desktop'],
        eval_split='test',
        prompt_template='{question}',
        metric_list=['reward'],
        primary_metric='reward',
        extra_params={
            'task_ids': {'type': 'list', 'value': None, 'description': 'Three-digit task IDs in the selected subset.'}
        },
    )
)
class OSWorldV21Adapter(OSWorldVerifiedAdapter):
    """Use the Verified desktop interaction loop with V2 Python tasks and live scoring."""

    _suppress_doc_sample_example = True  # Task instructions are gated.
    desktop_prompt = OSWorldVerifiedAdapter.desktop_prompt + (
        ' GNOME may hide desktop icons. Use Ctrl+Alt+T to open a terminal or use the Files app to browse ~/Desktop. '
        'Use Linux shortcuts and handle any application dialogs before continuing.'
    )

    def load_subset(self, subset: str, data_loader: type[DataLoader]) -> Dataset:
        """Use only the GitHub release hashes, not the stale task repository manifest."""
        root = checkout()
        path = root / 'benchmark_releases/osworld-v2.1.task_hashes.json'
        if file_sha256(path) != _MANIFEST:
            raise ValueError('Unexpected OSWorld 2.1 task hash manifest')
        hashes = json.loads(path.read_bytes())['files']
        if self.subset_list != [subset]:
            raise ValueError('OSWorld 2.1 subsets overlap. Choose only one.')
        selected = task_ids(root, subset)
        ids = self.extra_params.get('task_ids')
        if ids is not None:
            if not isinstance(ids, list) or not ids or any(i not in selected for i in ids):
                raise ValueError(f'Expected a nonempty list of three-digit task_ids from {subset}.')
            selected = [i for i in selected if i in ids]
        tasks = os.getenv('OSWORLD_V2_TASKS') or download_dataset_snapshot(
            TASK_REPO,
            revision=TASK_REVISION,
            cache_dir=self.dataset_dir,
            allow_file_pattern=[f'task_{i}.py' for i in selected],
        )
        task_dir = Path(tasks).expanduser().resolve()
        records = [task_record(task_dir, i, hashes[f'task_{i}.py']['sha256']) for i in selected]
        return build_dataset_from_records(
            records=records,
            sample_fields=self.record_to_sample,
            name=self.eval_split,
            location=str(path),
            limit=self.limit,
            repeats=self.repeats,
            shuffle=self.shuffle,
            seed=self.seed,
            filter_func=self.sample_filter,
        )

    def record_to_sample(self, record: dict[str, Any]) -> Sample:
        """Expose only the user instruction and the standard desktop tool."""
        return Sample(
            input=record['instruction'],
            target='1',
            tools=[DESKTOP_TOOL],
            metadata=dict(
                id=record['id'],
                task_path=record['task_path'],
                task_sha256=record['task_sha256'],
                subset=self.current_subset_name,
            ),
        )

    def _episode(
        self, metadata: dict[str, Any], directory: Path, template: str, key: str, timeout: int
    ) -> tuple[AbstractContextManager[Desktop], dict[str, Any]]:
        root = checkout()
        task_id = metadata['id']
        record = task_record(Path(metadata['task_path']).parent, task_id, metadata['task_sha256'])
        source = os.getenv('OSWORLD_FILE_BASE_URL') or download_dataset_snapshot(
            ASSET_REPO,
            revision=ASSET_REVISION,
            cache_dir=self.dataset_dir,
            allow_file_pattern=[f'task_{task_id}/*', f'task_{task_id}_*/*'],
        )
        assets = Path(source).expanduser().resolve()
        verify_assets(root, assets, record['id'])
        metadata.update(
            template=template,
            osworld_commit=OSWORLD_COMMIT,
            manifest_sha256=_MANIFEST,
            task_revision=TASK_REVISION,
            asset_repo=ASSET_REPO,
            asset_revision=ASSET_REVISION,
        )
        worker = Path(__file__).with_name('runner.py').resolve()
        env = {
            'PYTHONPATH': os.pathsep.join(
                map(str, [root / '.evalscope', root, worker.parent.parent / 'osworld_verified'])
            ),
            'OSWORLD_CAMPAIGN_ID': f'evalscope-{uuid.uuid4().hex}',
            'OSWORLD_FILE_BASE_URL': str(assets),
            'TMPDIR': str(directory),
            'OSWORLD_STRICT_SETUP_TRANSPORT': '1',
        }
        for name in (
            'WEBSITE_HOST_SUFFIX',
            'GITLAB_URL',
            'OSWORLD_WEBSITE_TLS_VERIFY',
            'OSWORLD_USER_SIM_PROVIDER',
            'OSWORLD_USER_SIM_MODEL',
            'OSWORLD_USER_SIM_API_KEY',
            'OSWORLD_USER_SIM_BASE_URL',
        ):
            if os.getenv(name):
                env[name] = os.environ[name]
        return desktop_session(
            root,
            directory,
            template,
            key,
            bool(os.getenv('PROXY_CONFIG_FILE')),
            timeout,
            worker=worker,
            python=os.getenv('OSWORLD_V2_PYTHON') or str(root / '.venv/bin/python'),
            extra_env=env,
        ), record

    def _on_generate_report_end(self, report: Report, output_dir: str, **kwargs: Any) -> None:
        template = self._task_sandbox_config().get('template') or DEFAULT_TEMPLATE
        report.dataset_description += (
            f'\nOSWorld 2.1 {self.subset_list[0]} subset, release `{OSWORLD_COMMIT}`, E2B `{template}`.\n'
            f'ModelScope tasks `{TASK_REPO}@{TASK_REVISION}`, assets `{ASSET_REPO}@{ASSET_REVISION}`.\n'
        )

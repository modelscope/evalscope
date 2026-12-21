"""OSWorld-Verified task inventory and isolated desktop sessions."""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from functools import cache
from pathlib import Path
from typing import Any

from evalscope.api.dataset.hub import download_dataset_file
from evalscope.utils.download_utils import download_url

ASSET_REPO = 'xlangai/ubuntu_osworld_file_cache'
ASSET_REVISION = '6838bba23f03e9d6a7f707abe1c37c8ac6f54459'
_ORIGINAL = f'https://huggingface.co/datasets/{ASSET_REPO}/resolve/main/'
_MIRROR = f'https://www.modelscope.cn/datasets/{ASSET_REPO}/resolve/{ASSET_REVISION}/'
_HISTORY = 'chrome/44ee5668-ecd5-4366-a6ce-c1c9b8d4e938/history_empty.sqlite'

TEMPLATE_PATTERN = r'[a-z0-9][a-z0-9_-]*:[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}'
DEFAULT_TEMPLATE = 'z5mh0bepqq5fzpby2kmo:aea78b1d-7c00-45f8-b9fd-e3e700e88a42'
OSWORLD_COMMIT = 'fc31a9049664292fcb35d6e501ee1dc839f2cf6d'
_INDEX_HASH = 'fcb9497e93a8986407345d3012c872c9c2fed253420730fbea64ccfcace67dbb'
# validation/inventories/current-v1-nogdrive.json in e2b-dev/osworld-e2b.
TASKS_HASH = '8ca5f28b315537fb8a77c6504dc7711a91eb5a2a0bed8b4804249827d421f236'
TEMPLATE_VERSIONS = 'GNOME 42.9, Chrome 159.0.8154.107, VS Code 1.91.1, LibreOffice 7.3.7, VLC 3.0.16, GIMP 2.10.30'


@cache
def checkout() -> Path | zipfile.Path:
    """Read task JSON directly from the pinned release without installing an OSWorld checkout."""
    if os.getenv('OSWORLD_ROOT'):
        return Path(os.environ['OSWORLD_ROOT']).expanduser().resolve()
    archive = Path.home() / '.cache/evalscope/osworld' / f'{OSWORLD_COMMIT}.zip'
    download_url(
        f'https://codeload.github.com/xlang-ai/OSWorld/zip/{OSWORLD_COMMIT}',
        str(archive),
        sha256='c4e80d28255f0dd5d0f5fa5bfd84b21c3d69be227d88399c1fae2f4452003b7b',
        timeout=120,
    )
    return zipfile.Path(archive) / f'OSWorld-{OSWORLD_COMMIT}'


def load_inventory(root: Path | zipfile.Path) -> list[dict[str, Any]]:
    """Verify the official split and all task definitions before using any setup instructions."""
    examples = root / 'evaluation_examples'
    index = examples / 'test_nogdrive.json'
    if hashlib.sha256(index.read_bytes()).hexdigest() != _INDEX_HASH:
        raise ValueError(f'Unexpected OSWorld split. Expected {OSWORLD_COMMIT}.')
    records = []
    for domain, ids in json.loads(index.read_bytes()).items():
        for task_id in ids:
            raw = (examples / 'examples' / domain / f'{task_id}.json').read_bytes()
            task = json.loads(raw)
            records.append(
                {
                    'domain': domain,
                    'id': task_id,
                    'proxy': task.get('proxy', False),
                    'task_sha256': hashlib.sha256(raw).hexdigest(),
                }
            )
    # The evaluator is fetched separately in E2B from this same commit.
    inventory = {
        'schema_version': 1,
        'profile': 'current-v1',
        'repository': 'https://github.com/xlang-ai/OSWorld.git',
        'commit': OSWORLD_COMMIT,
        'suite': 'nogdrive',
        'task_count': len(records),
        'evaluator_tree_sha256': '5de1b59c6ce7fab8fc78dde223a4574ac2ce084bc6599459a024ce6d1bad7465',
        'tasks': records,
    }
    digest = hashlib.sha256(json.dumps(inventory, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if digest != TASKS_HASH:
        raise ValueError(f'OSWorld task files differ from {OSWORLD_COMMIT}.')
    return records


def read_task(root: Path | zipfile.Path, record: dict[str, Any]) -> dict[str, Any]:
    """Load only verified task configurations from the checkout."""
    path = root / 'evaluation_examples/examples' / record['domain'] / f'{record["id"]}.json'
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != record['task_sha256']:
        raise ValueError('OSWorld task changed after loading')
    # The official controller and getters consume URLs, including in nested postconditions.
    return json.loads(raw.replace(_ORIGINAL.encode(), _MIRROR.encode()))


def history_files(task: dict[str, Any], cache_dir: str) -> dict[str, Path]:
    """Upload a private copy of the Chrome history seed for the upstream controller to edit."""
    if not any(step['type'] == 'update_browse_history' for step in task.get('config', [])):
        return {}
    db = download_dataset_file(ASSET_REPO, _HISTORY, revision=ASSET_REVISION, cache_dir=cache_dir)
    return {f'cache/{task["id"]}/history_new.sqlite': Path(db)}


def proxy_config() -> str:
    """Require an upstream proxy pool before creating a proxy-dependent desktop."""
    path = Path(os.environ.get('PROXY_CONFIG_FILE', '')).expanduser()
    if path.is_file():
        entries = json.loads(path.read_bytes())
        if (
            isinstance(entries, list)
            and entries
            and all(
                isinstance(item, dict)
                and item.get('protocol', 'http') == 'http'
                and all(isinstance(item.get(k), str) and item[k] for k in ('host', 'username', 'password'))
                and type(item.get('port')) is int
                and 0 < item['port'] < 65536
                for item in entries
            )
        ):
            return str(path.resolve())
    raise ValueError('This OSWorld task requires PROXY_CONFIG_FILE pointing to a valid proxy pool JSON file.')

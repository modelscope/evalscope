"""Pinned OSWorld 2.1 release metadata. No task code is executed on the host."""

import hashlib
import json
from functools import cache
from pathlib import Path

from evalscope.utils.download_utils import download_url

OSWORLD_COMMIT = '3d778a3c9a34a079316f70df023b166700445792'
TASK_REPO = 'evalscope/osworld_v2_tasks'
TASK_REVISION = 'c43883783df3b32fd5784bbce1827a6f39b62476'
ASSET_REPO = 'evalscope/osworld_v2_assets_gated'
ASSET_REVISION = '60e434b106b72501de86a790022bd86a275ee654'
ASSET_DIGEST = '1502f8e934cbafdc562ea3c09ad2ba06bc45a1aad8baafd3f06f7401ee69dd74'


@cache
def asset_index() -> dict[str, str]:
    """Verify the pinned ModelScope index before selecting files."""
    from modelscope.hub.api import HubApi

    api = HubApi()
    files = {}
    # Only hash the benchmark files. The mirror has its own root README and Git attributes.
    page = 1
    while True:
        items = api.get_dataset_files(ASSET_REPO, revision=ASSET_REVISION, page_number=page, page_size=1000)
        files.update({f['Path']: f['Sha256'] for f in items if f['Type'] == 'blob' and '/' in f['Path']})
        if len(items) < 1000:
            break
        page += 1
    manifest = json.dumps(files, sort_keys=True)
    if hashlib.sha256(manifest.encode()).hexdigest() != ASSET_DIGEST:
        raise ValueError('Unexpected OSWorld asset metadata. Check MODELSCOPE_API_TOKEN and dataset access.')
    return files


def release_file(name: str, digest: str) -> Path:
    """Fetch only the signed-off hash manifest or split list on the host."""
    path = Path.home() / '.cache/evalscope/osworld' / OSWORLD_COMMIT / name
    download_url(
        f'https://raw.githubusercontent.com/xlang-ai/OSWorld-V2/{OSWORLD_COMMIT}/{name}', str(path), sha256=digest
    )
    return path

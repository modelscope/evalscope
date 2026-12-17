"""Install the E2B provider into an isolated copy of the pinned OSWorld 2.1 runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

OSWORLD_COMMIT = '3d778a3c9a34a079316f70df023b166700445792'
PROVIDER_COMMIT = 'd86f8fee669efab362554e6e1bd0e1262e76baaf'
TASK_REPO = 'evalscope/osworld_v2_tasks'
TASK_REVISION = 'c43883783df3b32fd5784bbce1827a6f39b62476'
ASSET_REPO = 'evalscope/osworld_v2_assets_gated'
ASSET_REVISION = '60e434b106b72501de86a790022bd86a275ee654'
ASSET_DIGEST = '1502f8e934cbafdc562ea3c09ad2ba06bc45a1aad8baafd3f06f7401ee69dd74'


def _asset_index() -> str:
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
        raise ValueError('Unexpected OSWorld asset metadata. Check ModelScope login and dataset access.')
    return manifest


def prepare(root: Path, provider: Path) -> None:
    """Register E2B without modifying the upstream checkout or applying the V2.0 runner patches."""
    for repo, commit in ((root, OSWORLD_COMMIT), (provider, PROVIDER_COMMIT)):
        if subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip() != commit:
            raise ValueError(f'Expected {repo} at {commit}')
        subprocess.run(['git', 'diff', '--exit-code', '--quiet', 'HEAD'], cwd=repo, check=True)

    target = root / '.evalscope'
    env = target / 'desktop_env'
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc')
    shutil.copytree(root / 'desktop_env', env, ignore=ignore, dirs_exist_ok=True)
    shutil.copytree(provider / 'provider', env / 'providers/e2b', ignore=ignore, dirs_exist_ok=True)
    shutil.copyfile(provider / 'e2b_policy.py', target / 'e2b_policy.py')
    factory = env / 'providers/__init__.py'
    factory.write_text(
        factory.read_text().replace(
            '    if provider_name == "vmware":',
            """    if provider_name == "e2b":
        from desktop_env.providers.e2b.manager import E2BVMManager
        from desktop_env.providers.e2b.provider import E2BProvider
        return E2BVMManager(), E2BProvider(region)
    if provider_name == "vmware":""",
            1,
        )
    )
    desktop = env / 'desktop_env.py'
    desktop.write_text(desktop.read_text().replace('"aliyun", "volcengine"}:', '"aliyun", "volcengine", "e2b"}:', 1))
    index = target / 'assets.json'
    if not index.is_file() or hashlib.sha256(index.read_bytes()).hexdigest() != ASSET_DIGEST:
        index.write_text(_asset_index())
    (target / 'version').write_text(f'{OSWORLD_COMMIT} {PROVIDER_COMMIT}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('provider', type=Path)
    args = parser.parse_args()
    prepare(args.root, args.provider)

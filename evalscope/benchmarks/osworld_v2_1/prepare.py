"""Install the E2B provider into an isolated copy of the pinned OSWorld 2.1 runtime."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock

from evalscope.utils.download_utils import file_sha256
from evalscope.utils.logger import get_logger

logger = get_logger()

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
        raise ValueError('Unexpected OSWorld asset metadata. Check MODELSCOPE_API_TOKEN and dataset access.')
    return manifest


def _checkout(repo: str, commit: str, path: Path, *folders: str) -> None:
    # Publish only complete checkouts. Never reset or clean a user's working tree.
    if not path.exists() or (path.is_dir() and not any(path.iterdir())):
        with TemporaryDirectory(dir=path.parent) as tmp:
            subprocess.run(['git', 'init', '-q', tmp], check=True)
            subprocess.run(['git', 'remote', 'add', 'origin', f'https://github.com/{repo}.git'], cwd=tmp, check=True)
            subprocess.run(['git', 'sparse-checkout', 'set', '--no-cone', *folders], cwd=tmp, check=True)
            subprocess.run(
                ['git', 'fetch', '-q', '--depth=1', '--filter=blob:none', 'origin', commit], cwd=tmp, check=True
            )
            subprocess.run(['git', 'checkout', '-q', '--detach', commit], cwd=tmp, check=True)
            Path(tmp).rename(path)
    if (
        not (path / '.git').exists()
        or subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=path, text=True).strip() != commit
    ):
        raise ValueError(f'Expected {path} at {commit}. Use an empty OSWORLD_V2_ROOT for a fresh install.')
    subprocess.run(['git', 'diff', '--exit-code', '--quiet', 'HEAD'], cwd=path, check=True)


def _patch(path: Path, original: str, replacement: str) -> None:
    source = path.read_text()
    if source.count(original) != 1:
        raise ValueError(f'Unexpected OSWorld provider layout in {path}')
    path.write_text(source.replace(original, replacement))


def _uv(root: Path) -> str | Path:
    target = root / '.evalscope'
    uv = shutil.which('uv') or target / 'tools/bin/uv'
    if not Path(uv).is_file():
        subprocess.run(
            [sys.executable, '-m', 'pip', 'install', '--no-deps', '--target', target / 'tools', 'uv==0.13.16'],
            check=True,
        )
    return uv


def _install_dependencies(root: Path, provider: Path) -> None:
    uv = _uv(root)
    python = sys.executable if sys.version_info[:2] == (3, 12) else '3.12'
    worker = root / '.venv/bin/python'
    settings = dict(os.environ, UV_PROJECT_ENVIRONMENT=str(root / '.venv'))
    settings.setdefault('UV_HTTP_TIMEOUT', '180')
    settings.setdefault('UV_LOCK_TIMEOUT', '3600')
    # The local FFmpeg package downloads platform binaries at build time, even for tasks without media.
    skip = ['--no-install-package', 'osworld-ffmpeg', '--no-install-package', 'imageio-ffmpeg']
    subprocess.run(
        [uv, 'sync', '--python', python, '--frozen', '--no-install-project', *skip], cwd=root, env=settings, check=True
    )
    subprocess.run(
        [uv, 'pip', 'install', '--python', worker, '-r', provider / 'runner/requirements-e2b.txt'],
        cwd=root,
        env=settings,
        check=True,
    )


def _install(root: Path) -> None:
    logger.info(f'Preparing OSWorld 2.1 in {root}. The first download can take several minutes.')
    manifest = _asset_index()
    _checkout(
        'xlang-ai/OSWorld-V2',
        OSWORLD_COMMIT,
        root,
        '/desktop_env/',
        '/benchmark_releases/',
        '/evaluation_examples/*.json',
        '/packages/',
        '/task_loader.py',
        '/pyproject.toml',
        '/uv.lock',
        '/README.md',
        '/LICENSE',
    )
    target = root / '.evalscope'
    target.mkdir(exist_ok=True)
    (target / 'version').unlink(missing_ok=True)
    provider = target / 'provider'
    _checkout(
        'mattteufel-e2b/osworld-v2-e2b',
        PROVIDER_COMMIT,
        provider,
        '/provider/',
        '/runner/requirements-e2b.txt',
        '/e2b_policy.py',
    )
    env = target / 'desktop_env'
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc')
    shutil.copytree(root / 'desktop_env', env, ignore=ignore, dirs_exist_ok=True)
    shutil.copytree(provider / 'provider', env / 'providers/e2b', ignore=ignore, dirs_exist_ok=True)
    shutil.copyfile(provider / 'e2b_policy.py', target / 'e2b_policy.py')
    _patch(
        env / 'providers/__init__.py',
        '    if provider_name == "vmware":',
        """    if provider_name == "e2b":
        from desktop_env.providers.e2b.manager import E2BVMManager
        from desktop_env.providers.e2b.provider import E2BProvider
        return E2BVMManager(), E2BProvider(region)
    if provider_name == "vmware":""",
    )
    _patch(env / 'desktop_env.py', '"aliyun", "volcengine"}:', '"aliyun", "volcengine", "e2b"}:')
    if not os.getenv('OSWORLD_V2_PYTHON'):
        _install_dependencies(root, provider)
    (target / 'assets.json').write_text(manifest)
    (target / 'version').write_text(f'{OSWORLD_COMMIT} {PROVIDER_COMMIT}')


def checkout() -> Path:
    """Install the pinned runner once, including when several processes start concurrently."""
    root = Path(os.getenv('OSWORLD_V2_ROOT', '~/.cache/osworld-v2-1')).expanduser().resolve()
    version = root / '.evalscope/version'
    index = root / '.evalscope/assets.json'
    python = Path(os.getenv('OSWORLD_V2_PYTHON') or root / '.venv/bin/python')
    if os.getenv('OSWORLD_V2_PYTHON') and not python.is_file():
        raise FileNotFoundError(f'OSWORLD_V2_PYTHON points to a missing interpreter: {python}')

    def ready() -> bool:
        return (
            version.is_file()
            and version.read_text() == f'{OSWORLD_COMMIT} {PROVIDER_COMMIT}'
            and python.is_file()
            and (root / '.evalscope/desktop_env/providers/e2b/provider.py').is_file()
            and index.is_file()
            and file_sha256(index) == ASSET_DIGEST
        )

    root.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(f'{root}.lock'):
        if not ready():
            _install(root)
            if not ready():
                raise RuntimeError(f'Incomplete OSWorld 2.1 runtime. Check {python}.')
    return root


def worker_path(root: Path, task_id: str) -> str:
    """Only install additional host tools for the release tasks that use them."""
    worker = Path(os.getenv('OSWORLD_V2_PYTHON') or root / '.venv/bin/python')
    path = os.pathsep.join([str(worker.parent), os.environ.get('PATH', '')])
    if task_id in {'055', '056', '085', '091', '092'} and not os.getenv('OSWORLD_V2_PYTHON'):
        with FileLock(str(root / '.evalscope/ffmpeg.lock')):
            if not (worker.parent / 'ffprobe').is_file():
                packages = [root / 'packages/osworld-ffmpeg', 'imageio-ffmpeg==0.6.0']
                _install_tool([_uv(root), 'pip', 'install', '--python', worker, *packages], root, 'FFmpeg')
    if task_id != '051':
        return path

    # Prevent the upstream evaluator from trying to install ImageMagick with sudo.
    prefix = root / 'imagemagick'
    path = os.pathsep.join([str(prefix / 'bin'), path])
    with FileLock(str(root / '.evalscope/imagemagick.lock')):
        if not all(shutil.which(command, path=path) for command in ('identify', 'convert')):
            if prefix.exists() or not shutil.which('conda'):
                raise RuntimeError(
                    'Task 051 requires ImageMagick. Install identify and convert or make conda available.'
                )
            _install_tool(
                ['conda', 'create', '-y', '-p', prefix, '--override-channels', '-c', 'conda-forge', 'imagemagick=7.1'],
                root,
                'ImageMagick',
            )
    return path


def _install_tool(command: list[str | Path], root: Path, name: str) -> None:
    logger.info(f'Installing {name} in the OSWorld runtime cache.')
    try:
        subprocess.run(command, cwd=root, check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f'OSWorld could not install {name}. Check the installer output.') from exc

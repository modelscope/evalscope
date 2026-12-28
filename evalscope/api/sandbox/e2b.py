"""Bundled image mapping and local validation for the optional E2B engine."""

from __future__ import annotations

import functools
import gzip
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict
from urllib.parse import urlsplit

from pydantic import ValidationError

from evalscope.utils.argument_utils import get_secret_value

from .compat import validate_e2b_fields
from .engine import SandboxConfigError, SandboxEngine, get_enclave_types, resolve_task_engine

if TYPE_CHECKING:
    from evalscope.config import SandboxTaskConfig, TaskConfig

E2B_IMAGE_MAPPING_FILE = Path(__file__).with_name('e2b_image_mapping.json.gz')


@functools.lru_cache(maxsize=1)
def load_e2b_image_mapping() -> Dict[str, str]:
    """Load the packaged source-to-ACR image mapping once per process."""
    with gzip.open(E2B_IMAGE_MAPPING_FILE, 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def with_e2b_image_mapping(manager_config: Dict[str, Any]) -> Dict[str, Any]:
    """Copy manager settings and inject the mapping without changing cache keys."""
    if 'image_mapping' in manager_config:
        return dict(manager_config)
    return {**manager_config, 'image_mapping': load_e2b_image_mapping()}


def validate_grader_settings(grader_template: str, grader_timeout: int, agent_template: str | None = None) -> None:
    """Validate the separate E2B grader before launching a coding task."""
    if not isinstance(grader_template, str) or not grader_template.strip():
        raise ValueError('Provide extra_params.grader_template with a running Docker daemon.')
    if not isinstance(grader_timeout, int) or grader_timeout <= 0:
        raise ValueError('extra_params.grader_timeout must be a positive integer.')
    if agent_template == grader_template.strip():
        raise ValueError('Use distinct coding and grading templates.')


def require_e2b_engine(task_config: 'TaskConfig | None') -> None:
    """Require a remote image sandbox for pipeline stages that depend on E2B."""
    if resolve_task_engine(task_config) is not SandboxEngine.E2B:
        raise SandboxConfigError("This benchmark requires sandbox.enabled=True and sandbox.engine='e2b'.")


def resolve_e2b_docker_image(image: str, manager_config: Dict[str, Any]) -> str:
    """Resolve the same registry image used by the remote sandbox template builder."""
    from ms_enclave.sandbox.boxes.e2b_connection import E2BConnection
    from ms_enclave.sandbox.boxes.e2b_template import E2BTemplateResolver
    from ms_enclave.sandbox.model import E2BSandboxManagerConfig

    config = E2BSandboxManagerConfig.model_validate(with_e2b_image_mapping(manager_config))
    resolver = E2BTemplateResolver(
        E2BConnection.from_config(config), config.image_mapping, config.max_concurrent_builds
    )
    return resolver.final_image(image)


def _e2b_api_address(url: str) -> tuple[str, str | None, int, str]:
    parsed = urlsplit(url)
    default_port = 443 if parsed.scheme == 'https' else 80
    return (
        parsed.scheme,
        parsed.hostname,
        parsed.port if parsed.port is not None else default_port,
        parsed.path.rstrip('/'),
    )


def matches_service_connection(domain: str | None, api_url: str | None) -> bool:
    """Compare effective SDK targets before reusing an ambient service credential."""
    if not domain and not api_url:
        return True
    from e2b import ConnectionConfig

    default = ConnectionConfig()
    requested = ConnectionConfig(domain=domain, api_url=api_url)
    return requested.domain.lower() == default.domain.lower() and _e2b_api_address(
        requested.api_url
    ) == _e2b_api_address(default.api_url)


def create_private_sandbox(template: str, key: str, timeout: int, network: dict) -> Any:
    """Create an SDK desktop that requires a private traffic token for its control channel."""
    try:
        from e2b import Sandbox
    except ImportError as exc:
        raise RuntimeError('Install e2b>=2.63.0 to use private desktop sandboxes.') from exc
    sandbox = Sandbox.create(template=template, api_key=key, secure=True, network=network, timeout=timeout)
    if not sandbox.traffic_access_token:
        sandbox.kill()
        raise RuntimeError('E2B did not return a private traffic token.')
    return sandbox


def check_e2b_task_config(sandbox: 'SandboxTaskConfig') -> None:
    """Validate E2B settings locally without changing the user's configuration."""
    if str(sandbox.engine).strip().lower() != SandboxEngine.E2B.value:
        return
    if not sandbox.enabled:
        raise SandboxConfigError("sandbox.engine='e2b' requires sandbox.enabled=True.")
    _, _, _, manager_config_cls = get_enclave_types(SandboxEngine.E2B)
    from ms_enclave.sandbox.boxes.e2b_connection import require_e2b

    require_e2b()
    try:
        manager_config_cls.model_validate(sandbox.manager_config or {})
    except ValidationError as exc:
        raise SandboxConfigError(f'Invalid e2b sandbox.manager_config: {exc}') from exc
    validate_e2b_fields(get_secret_value(sandbox.default_config or {}))

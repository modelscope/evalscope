"""Translate EvalScope execution choices into Harbor configuration."""

from collections.abc import Mapping
from typing import Any

from evalscope.agent.external.config import ExternalAgentConfig


def configure_trial(adapter: Any) -> None:
    """Resolve explicit legacy fields before applying shared sandbox defaults."""
    adapter.runner_config = None
    task = adapter._task_config
    if task is None:
        return
    agent = task.agent_config
    extra = (task.dataset_args or {}).get(adapter.name, {}).get('extra_params', {})
    sandbox = task.sandbox
    if sandbox and sandbox.enabled:
        if 'environment_type' in extra and extra['environment_type'] != sandbox.engine:
            raise ValueError('environment_type conflicts with sandbox.engine')
        adapter.environment_type = sandbox.engine
    if agent is None:
        return
    if not isinstance(agent, ExternalAgentConfig):
        raise ValueError('Harbor requires a registered CLI or a harbor: agent.')
    route = task.execution_route(adapter.name)
    adapter.environment_type = route.engine
    name = route.framework.removeprefix('harbor:')
    adapter.agent_name = name
    if route.route != 'harbor':
        adapter.runner_config = agent


def validate_e2b_no_prebuilt_template(
    environment_type: str,
    environment_kwargs: Any,
    benchmark_label: str,
) -> None:
    """Keep the official verifier image when using E2B."""
    provider_kwargs = environment_kwargs.get('kwargs') if isinstance(environment_kwargs, Mapping) else None
    if (
        environment_type == 'e2b'
        and isinstance(provider_kwargs, Mapping)
        and provider_kwargs.get('prebuilt_template_id') is not None
    ):
        raise ValueError(
            f'{benchmark_label} on E2B does not support environment_kwargs.kwargs.prebuilt_template_id. '
            'Remove this option so Harbor uses the official verifier image.'
        )


def worker_environment(task: Any) -> dict[str, str]:
    """Resolve credentials for the child process only. Never mutate the caller's environment."""
    from evalscope.agent.external.routing import direct_endpoint
    from evalscope.api.registry import BENCHMARK_REGISTRY
    from evalscope.api.sandbox.engine import uses_e2b
    from evalscope.utils.argument_utils import get_secret_value

    agent = task.agent_config
    sandbox = task.sandbox
    native = isinstance(agent, ExternalAgentConfig) and agent.framework in ('harbor:codex', 'harbor:claude-code')
    custom = uses_e2b(sandbox) and sandbox.manager_config
    if not (native or custom):
        return {}
    managed = next(
        (
            name
            for name in task.datasets or []
            if BENCHMARK_REGISTRY.is_registered(name)
            and getattr(BENCHMARK_REGISTRY[name].data_adapter, 'manages_trial', False)
        ),
        None,
    )
    if not managed:
        return {}
    env = {}
    if custom:
        manager = get_secret_value(sandbox.manager_config)
        if manager.keys() - {'api_key', 'domain', 'api_url'}:
            raise ValueError('Harbor supports only E2B api_key, domain and api_url in manager_config.')
        from evalscope.api.sandbox.e2b import matches_service_connection

        if not manager.get('api_key') and not matches_service_connection(manager.get('domain'), manager.get('api_url')):
            raise ValueError('Provide a dedicated key when specifying an E2B target.')
        env.update({f'E2B_{k.upper()}': v for k, v in manager.items() if v})
        if manager.get('api_key'):
            domain = manager.get('domain') or 'e2b.app'
            env.update(E2B_DOMAIN=domain, E2B_API_URL=manager.get('api_url') or f'https://api.{domain}')
    if native:
        task.execution_route(managed)
        endpoint = direct_endpoint(task)
        prefix = 'OPENAI' if agent.framework == 'harbor:codex' else 'ANTHROPIC'
        env.update({f'{prefix}_API_KEY': endpoint.trial_token, f'{prefix}_BASE_URL': endpoint.base_url})
    return env

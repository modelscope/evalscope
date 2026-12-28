"""Resolve a CLI's model access without constructing a client or starting a sandbox."""

import os
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict
from pydantic_core import PydanticCustomError

from evalscope.api.registry import get_runner
from evalscope.constants import EvalType

from .config import ExternalAgentConfig
from .runners.base import BridgeEndpoint

if TYPE_CHECKING:
    from evalscope.config import TaskConfig


class ExecutionRoute(BaseModel):
    """Resolved access for a single benchmark. Secret fields never enter the report."""

    model_config = ConfigDict(frozen=True)
    route: Literal['direct', 'bridge', 'harbor']
    framework: str
    engine: str | None = None
    protocol: str | None = None
    public_bridge: str | None = None
    port: int | None = None

    @property
    def cli_controls_generation(self) -> bool:
        """Whether generation happens outside the EvalScope model client."""
        return self.route == 'direct' or self.framework in ('harbor:codex', 'harbor:claude-code', 'harbor:oracle')


def resolve_route(task: 'TaskConfig', *, engine: str | None = None, harbor: bool = False) -> ExecutionRoute:
    """Choose one route before setup. Never retry using another credential or model."""
    agent = task.agent_config
    if not isinstance(agent, ExternalAgentConfig):
        raise ValueError('An external agent configuration is required.')
    sandbox = task.sandbox
    selected = sandbox.engine if sandbox and sandbox.enabled else None
    if agent.route == 'bridge' and agent.environment == 'local' and selected == 'docker' and not harbor:
        # Existing evaluators can use a local agent and a separate grading sandbox.
        selected = None
    if engine and selected and engine != selected:
        raise ValueError('Benchmark environment conflicts with sandbox.engine.')
    engine = engine or selected or agent.environment_extra.get('engine') or agent.environment
    if engine == 'enclave':
        engine = 'docker'
    if agent.environment and agent.environment not in ('enclave', engine):
        raise ValueError('agent_config.environment conflicts with the execution environment.')
    if selected and agent.environment_extra.get('manager_config') and sandbox.manager_config:
        legacy = agent.environment_extra['manager_config']
        if legacy != sandbox.manager_config:
            raise ValueError('Conflicting manager_config values. Use sandbox.manager_config.')
    if agent.environment_extra.get('engine') and agent.environment_extra['engine'] != engine:
        raise ValueError('environment_extra.engine conflicts with the selected engine.')
    if engine == 'e2b' and sandbox:
        manager = sandbox.manager_config
        from evalscope.api.sandbox.e2b import matches_service_connection

        if not manager.get('api_key') and not matches_service_connection(manager.get('domain'), manager.get('api_url')):
            raise ValueError('A custom E2B target requires its own key.')
    native = agent.framework.startswith('harbor:')
    if native:
        if not harbor:
            raise ValueError('A harbor: agent requires a Harbor benchmark.')
        if agent.route == 'bridge' and 'route' in agent.model_fields_set:
            raise ValueError('The native Harbor path does not support explicit Bridge routing.')
        if agent.framework in ('harbor:oracle', 'harbor:terminus-2'):
            return ExecutionRoute(route='harbor', framework=agent.framework, engine=engine)
    runner = get_runner(agent.framework.removeprefix('harbor:'))
    protocol = getattr(runner, 'direct_protocol', None)
    explicit_key = task.api_key and task.api_key.get_secret_value() not in ('', 'EMPTY', '**********')
    compatible = bool(
        protocol and task.eval_type == protocol and isinstance(task.model, str) and task.api_url and explicit_key
    )
    public = os.getenv('EVALSCOPE_BRIDGE_PUBLIC_URL', '').rstrip('/') if engine == 'e2b' else ''
    needs_direct = native or agent.route == 'direct' or (engine == 'e2b' and agent.route == 'auto' and not public)
    if needs_direct and protocol:
        if task.eval_type != protocol:
            raise PydanticCustomError(
                'agent_protocol',
                '{agent}: direct access requires {protocol}. Select the matching API type or use automatic selection.{hint}',
                {
                    'agent': agent.framework,
                    'protocol': protocol,
                    'hint': ' An alternative is a reachable Bridge.' if agent.route == 'auto' and not native else '',
                },
            )
        if task.api_url and not explicit_key:
            raise PydanticCustomError('agent_api_key', 'Enter a model API key for direct access.')
    if (agent.route == 'direct' or native) and not compatible:
        raise ValueError(
            f'{agent.framework}: direct access requires {protocol or "a direct-capable runner"}, '
            'api_url and a task API key.'
        )
    direct = (native or agent.route != 'bridge') and compatible
    if direct:
        if agent.kwargs.get('model_name', task.model) != task.model:
            raise ValueError('Direct execution requires kwargs.model_name to match model.')
        url = urlsplit(task.api_url)
        if (
            url.scheme not in ('https', 'http')
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
            or any(c.isspace() for c in task.api_url)
        ):
            raise ValueError('Direct api_url must be an HTTP(S) endpoint without credentials, query or fragment.')
        if engine == 'e2b' and url.hostname in ('localhost', '127.0.0.1', '::1'):
            raise ValueError('An E2B sandbox cannot reach a host loopback API URL.')
    elif engine == 'e2b':
        if public:
            if task.eval_batch_size != 1:
                raise PydanticCustomError(
                    'e2b_bridge_batch_size',
                    'E2B Bridge needs eval_batch_size=1 because each worker binds the forwarded port.',
                )
            url = urlsplit(public)
            port = int(os.getenv('EVALSCOPE_BRIDGE_PORT', '0'))
            if (
                url.scheme != 'https'
                or not url.hostname
                or url.username is not None
                or url.query
                or url.fragment
                or not 1 <= port <= 65535
                or any(c.isspace() for c in public)
            ):
                raise ValueError('Configure an HTTPS Bridge URL and a fixed port for this worker.')
            return ExecutionRoute(
                route='bridge',
                framework=agent.framework,
                engine=engine,
                protocol=protocol,
                public_bridge=public,
                port=port,
            )
        raise ValueError(
            f'ExternalAgentConfig: {agent.framework} needs a reachable Bridge or a direct '
            f'{protocol or "supported"} endpoint with a task-scoped key for E2B.'
        )
    return ExecutionRoute(
        route='harbor' if native else ('direct' if direct else 'bridge'),
        framework=agent.framework,
        engine=engine,
        protocol=protocol,
    )


def model_api_url(task: 'TaskConfig') -> str | None:
    """Use the same provider root for the CLI and its default judge."""
    if not task.api_url:
        return None
    url = task.api_url.rstrip('/')
    parsed = urlsplit(url)
    # DashScope serves two protocol roots on the same host. Never infer a different authority.
    if parsed.hostname in ('dashscope.aliyuncs.com', 'dashscope-intl.aliyuncs.com') and parsed.path in (
        '',
        '/compatible-mode/v1',
        '/compatible-mode/v1/responses',
        '/compatible-mode/v1/chat/completions',
        '/apps/anthropic',
        '/apps/anthropic/v1',
        '/apps/anthropic/v1/messages',
    ):
        path = '/apps/anthropic' if task.eval_type == EvalType.ANTHROPIC_API else '/compatible-mode/v1'
        url = parsed._replace(path=path).geturl()
    return url


def direct_endpoint(task: 'TaskConfig') -> BridgeEndpoint:
    """Materialize the selected connection for the CLI, never for serialization."""
    url = model_api_url(task)
    if not url:
        raise ValueError('Direct execution requires api_url.')
    suffix = {
        EvalType.OPENAI_RESPONSES_API: '/responses',
        EvalType.OPENAI_API: '/chat/completions',
        EvalType.ANTHROPIC_API: '/v1/messages',
    }[task.eval_type]
    url = url.removesuffix(suffix)
    if task.eval_type == EvalType.ANTHROPIC_API:
        url = url.removesuffix('/v1')
    return BridgeEndpoint(base_url=url, trial_token=task.api_key.get_secret_value(), direct=True)

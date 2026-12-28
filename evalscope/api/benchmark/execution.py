"""Single source of truth for external harness eligibility and environment ownership."""

from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from evalscope.agent.external.config import ExternalAgentConfig
from evalscope.agent.external.routing import ExecutionRoute, resolve_route
from evalscope.api.registry import list_environments
from evalscope.constants import Tags

from .adapters import (
    AgentLoopAdapter,
    AudioLanguageAdapter,
    DefaultDataAdapter,
    FunctionCallAdapter,
    VisionLanguageAdapter,
)

if TYPE_CHECKING:
    from evalscope.config import TaskConfig

    from .meta import BenchmarkMeta


class HarnessSupport(BaseModel):
    """Capabilities of the complete inference path, including custom wrappers."""

    model_config = ConfigDict(frozen=True)
    standard: bool
    external: bool
    owns_environment: bool
    harbor: bool
    engines: tuple[str, ...]

    @classmethod
    def for_benchmark(cls, meta: 'BenchmarkMeta') -> 'HarnessSupport':
        """Only opt in custom entry points which explicitly delegate to a runner."""
        adapter = meta.data_adapter
        harbor = getattr(adapter, 'manages_trial', False)
        loop = issubclass(adapter, AgentLoopAdapter)
        standard = getattr(adapter, '_on_inference', None) in (
            DefaultDataAdapter._on_inference,
            AgentLoopAdapter._on_inference,
        )
        default_path = standard and getattr(adapter, 'run_inference', None) is DefaultDataAdapter.run_inference
        text_input = not issubclass(adapter, (VisionLanguageAdapter, AudioLanguageAdapter, FunctionCallAdapter))
        text_input = text_input and not set(meta.tags or ()).intersection(
            {Tags.MULTI_MODAL, Tags.AUDIO, Tags.VIDEO, Tags.FUNCTION_CALLING}
        )
        return cls(
            standard=standard,
            external=harbor
            or (
                not (loop and adapter.fixed_agent_fields)
                and getattr(adapter, 'supports_external_agent', default_path and text_input)
            ),
            owns_environment=harbor
            or (loop and adapter.provides_agent_environment)
            or getattr(adapter, 'owns_agent_environment', False),
            harbor=harbor,
            engines=tuple(meta.execution_environments or ()),
        )

    def validate(self, name: str, task: 'TaskConfig') -> ExecutionRoute:
        """Fail before data loading if a harness or its requested workspace cannot be provided."""
        agent = task.agent_config
        if not isinstance(agent, ExternalAgentConfig) or not self.external:
            raise ValueError(f'{name} does not support external harness execution.')
        extra = task.dataset_args.get(name, {}).get('extra_params', {})
        engine = extra.get('environment_type') if self.harbor else None
        if self.harbor and 'agent_name' in extra and agent.framework != f'harbor:{extra["agent_name"]}':
            raise ValueError('Use either agent_config or legacy extra_params.agent_name.')
        route = resolve_route(task, engine=engine, harbor=self.harbor)
        selected = route.engine
        if self.owns_environment and not selected and (self.harbor or 'docker' in self.engines):
            selected = 'docker'
            route = route.model_copy(update={'engine': selected})
        if self.owns_environment and self.engines and ('host' if selected == 'local' else selected) not in self.engines:
            raise ValueError(f'{name} does not support {selected}. Supported engines: {self.engines}')
        if not selected:
            raise ValueError(f'{name}: select an external agent environment or enable sandbox.')
        if not self.owns_environment and selected not in list_environments():
            raise ValueError(f'{name}: unknown external agent environment {selected}.')
        return route

"""An importable Harbor agent borrowing the trial's workspace and verifier."""

import math
import shlex
import time
from pathlib import Path
from typing import Any

from harbor.agents.base import BaseAgent

from evalscope.agent.external.adapter import build_runner, prepare_instruction, run_external_agent_async
from evalscope.api.agent import AgentEnvironment, ExecResult
from evalscope.api.dataset import Sample


class TrialWorkspace(AgentEnvironment):
    """Borrow Harbor's command and file operations. Trial retains resource ownership."""

    def __init__(self, environment: Any, engine: str) -> None:
        self.environment = environment
        self.name = engine

    async def exec(
        self,
        cmd: list[str],
        *,
        cwd: str | None = None,
        input: str | None = None,
        timeout: float | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        """Translate an argv invocation without interpolating the task instruction."""
        command = shlex.join(cmd)
        if input is not None:
            command = f'printf %s {shlex.quote(input)} | {command}'
        start = time.monotonic()
        result = await self.environment.exec(
            command=command, cwd=cwd, env=env, timeout_sec=max(1, math.ceil(timeout)) if timeout else None
        )
        return ExecResult(
            stdout=result.stdout or '',
            stderr=result.stderr or '',
            returncode=result.return_code,
            duration=time.monotonic() - start,
        )

    async def put_dir(self, source_dir: str | Path, target_dir: str) -> None:
        """Stage skills inside the current trial."""
        await self.environment.upload_dir(source_dir, target_dir)

    async def close(self) -> None:
        """Trial owns the environment and runs its verifier after this agent."""


class EvalScopeAgent(BaseAgent):
    """Single custom agent entry point for registered EvalScope runners."""

    evidence = None
    partial_events = ()

    @staticmethod
    def name() -> str:
        """Identify the adapter to Harbor."""
        return 'evalscope'

    def version(self) -> str:
        """Report the version of the adapter package."""
        from evalscope.version import __version__

        return __version__

    def bind(self, task: Any, model: Any, sample: Sample, engine: str, benchmark: str | None = None) -> None:
        """Keep runtime objects out of serialized Harbor job configuration."""
        self.benchmark = benchmark
        self.task, self.model, self.sample, self.engine = task, model, sample, engine

    async def setup(self, environment: Any) -> None:
        """Run installation under Harbor's setup budget."""
        self.workspace = TrialWorkspace(environment, self.engine)
        config = self.task.agent_config
        self.runner = build_runner(config, self.task.model)
        await self.runner.setup(self.workspace)

    async def run(self, instruction: str, environment: Any, context: Any) -> None:
        """Run inside the current trial loop without starting another sandbox."""
        config = self.task.agent_config
        instruction, skills = prepare_instruction(config, self.sample, instruction)
        self.sample.metadata['agent_instruction'] = instruction
        try:
            self.evidence = await run_external_agent_async(
                config,
                self.model,
                self.sample,
                instruction,
                skills,
                self.workspace,
                None,
                False,
                self.task,
                prepared_runner=self.runner,
                benchmark=self.benchmark,
            )
        except Exception as exc:
            # Trial serializes the exception before returning control to EvalScope.
            self.partial_events = getattr(exc, 'trace_events', ())
            raise

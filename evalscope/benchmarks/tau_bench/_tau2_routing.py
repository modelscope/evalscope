"""Bind Sierra's shared generation entry point to one τ² or τ³ prediction."""

import sys
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial, wraps
from typing import TYPE_CHECKING, Any, Callable, Iterator

import tau2.utils.llm_utils as llm_utils

from evalscope.api.model import GenerateConfig, Model, get_model
from evalscope.constants import EvalType
from evalscope.utils.function_utils import run_once

if TYPE_CHECKING:
    from .tau2_bench.tau2_bench_adapter import Tau2BenchAdapter
    from .tau3_bench.tau3_bench_adapter import Tau3BenchAdapter

_generate: ContextVar[Callable[..., Any] | None] = ContextVar('tau_generate', default=None)


@run_once
def _install_dispatcher() -> None:
    original = getattr(llm_utils, 'generate', None)
    if original is None:
        raise RuntimeError('tau2.utils.llm_utils.generate not found')

    @wraps(original)
    def dispatch(*args: Any, **kwargs: Any) -> Any:
        generate = _generate.get() or original
        return generate(*args, **kwargs)

    llm_utils.generate = dispatch
    # Sierra also imports generate directly in its agent, user and evaluator modules.
    for name, module in list(sys.modules.items()):
        if module is None or not isinstance(name, str) or not (name == 'tau2' or name.startswith('tau2.')):
            continue
        try:
            for attr, value in list(vars(module).items()):
                if value is original:
                    setattr(module, attr, dispatch)
        except Exception:
            # As before, skip optional modules whose loaders disallow rebinding.
            continue


@contextmanager
def use_tau_models(
    agent: Model, adapter: 'Tau2BenchAdapter | Tau3BenchAdapter', generate: Callable[..., Any]
) -> Iterator[None]:
    """Keep model selection local to run_task, including nested calls and failures."""
    user = get_model(
        model=adapter.user_model,
        eval_type=EvalType.OPENAI_API,
        base_url=adapter.api_base,
        api_key=adapter.api_key,
        config=GenerateConfig(**adapter.generation_config),
    )
    _install_dispatcher()
    token = _generate.set(partial(generate, agent, user))
    try:
        yield
    finally:
        _generate.reset(token)

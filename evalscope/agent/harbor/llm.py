import asyncio
from typing import Any, List

from harbor.llms.base import BaseLLM, LLMResponse, UsageInfo
from pydantic import BaseModel, ConfigDict, PrivateAttr

from evalscope.api.messages.chat_message import dict_to_chat_message
from evalscope.api.messages.perf_metrics import PerformanceMetrics
from evalscope.api.model.model import Model
from evalscope.models.utils.openai import openai_chat_choices


class HarborLLM(BaseModel, BaseLLM):
    """Adapt the EvalScope model to the Terminus inference interface."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    _model: Model = PrivateAttr()
    _perf_metrics: List[PerformanceMetrics] = PrivateAttr(default_factory=list)

    def __init__(self, model: Model, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._model = model

    @property
    def model(self) -> Model:
        return self._model

    @property
    def perf_metrics(self) -> List[PerformanceMetrics]:
        return list(self._perf_metrics)

    async def call(self, prompt: str, **kwargs: Any) -> LLMResponse:
        message_history = kwargs.get('message_history', [])
        messages = message_history + [{'role': 'user', 'content': prompt}]

        # Run the blocking generate call in a separate thread
        loop = asyncio.get_running_loop()
        completion = await loop.run_in_executor(
            None, lambda: self._model.generate(input=[dict_to_chat_message(msg) for msg in messages])
        )
        if completion.perf_metrics is not None:
            self._perf_metrics.append(completion.perf_metrics)

        # Process the completion to extract content and usage
        oa_choices = openai_chat_choices(completion.choices, include_reasoning=False)
        choice = oa_choices[0]
        msg = choice.message

        usage = completion.usage.model_dump(exclude_none=True) if completion.usage is not None else None
        return LLMResponse(
            content=msg.content,
            usage=(
                UsageInfo(
                    prompt_tokens=usage.get('input_tokens', 0),
                    completion_tokens=usage.get('output_tokens', 0),
                    cache_tokens=usage.get('input_tokens_cache_read', 0),
                    cost_usd=usage.get('cost_usd', 0.0),
                )
                if usage is not None
                else None
            ),
        )

    def get_model_context_limit(self) -> int:
        """Use a separate context budget regardless of the generation token cap."""
        return 100_000

    def get_model_output_limit(self) -> int:
        """Honor the per-response limit."""
        return self._model.config.max_tokens or 16384

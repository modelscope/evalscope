import os
import time
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Tuple, Union

from openai import APIStatusError, AsyncStream, Stream
from openai._types import NOT_GIVEN

from evalscope.api.messages import ChatMessage
from evalscope.api.messages.perf_metrics import PerformanceMetrics
from evalscope.api.model import ChatCompletionChoice, GenerateConfig, ModelOutput
from evalscope.api.tool import ToolChoice, ToolInfo
from evalscope.utils import get_logger
from evalscope.utils.argument_utils import get_supported_params
from evalscope.utils.function_utils import async_retry_call, retry_call

from .openai_compatible import NON_RETRYABLE_OPENAI_ERRORS, OpenAICompatibleAPI
from .utils.openai import EmptyCompletionError, openai_handle_bad_request
from .utils.openai_responses import (
    async_collect_response_stream,
    chat_choices_from_openai_response,
    collect_response_stream,
    model_output_from_openai_response,
    openai_response_messages,
    openai_response_params,
    openai_response_tool_choice,
    openai_response_tools,
)

try:
    from openai.types.responses import Response
except ImportError as ex:
    Response = None
    _OPENAI_RESPONSES_IMPORT_ERROR: Optional[ImportError] = ex
else:
    _OPENAI_RESPONSES_IMPORT_ERROR = None

logger = get_logger()


class OpenAIResponsesAPI(OpenAICompatibleAPI):
    """OpenAI official Responses API provider."""

    def __init__(
        self,
        model_name: str,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        config: GenerateConfig = GenerateConfig(),
        **model_args: Any,
    ) -> None:
        resolved_base_url = base_url or os.environ.get('EVALSCOPE_BASE_URL', None)
        if resolved_base_url is not None:
            resolved_base_url = resolved_base_url.rstrip('/').removesuffix('/responses')
        super().__init__(
            model_name=model_name,
            base_url=resolved_base_url,
            api_key=api_key,
            config=config,
            **model_args,
        )
        self._validate_responses_client()

    def _validate_responses_client(self) -> None:
        if _OPENAI_RESPONSES_IMPORT_ERROR is not None or not hasattr(self.client, 'responses'):
            raise RuntimeError(
                'The installed version of the "openai" library does not support the Responses API. '
                'Please upgrade to openai>=1.56.0.'
            )

    @staticmethod
    def _raise_if_failed(response: Any) -> None:
        """Reject a Response whose terminal status is ``failed``.

        Both the streaming and non-streaming ``responses.create`` paths can hand back a
        ``Response`` with ``status == 'failed'`` (and an ``error`` describing why) after
        HTTP 200. Downstream code otherwise reads it as an empty assistant reply, so a
        failed request is scored as a blank answer. Mirror the #1918 OpenAI/LiteLLM fix
        by raising ``EmptyCompletionError`` so the sample is recorded as an error and the
        request is retried through the same path. Background and cancelled responses are
        validated separately after this retry boundary.
        """
        if getattr(response, 'status', None) != 'failed':
            return
        error = getattr(response, 'error', None)
        if error is not None:
            detail = f'{getattr(error, "code", None)}: {getattr(error, "message", None)}'
        else:
            detail = 'no error detail'
        raise EmptyCompletionError(f'Responses API returned status=failed ({detail})')

    def generate(
        self,
        input: List[ChatMessage],
        tools: List[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        """Generate a response, retrying the entire request if its stream is interrupted."""
        request, tools, config = self._build_request(input, tools, tool_choice, config)

        try:
            t_start = time.monotonic()
            ttft: Optional[float] = None

            def _create_and_collect() -> Tuple[Response, Optional[float]]:
                raw_response = self.client.responses.create(**request)
                if self._is_response_object(raw_response):
                    response, stream_ttft = raw_response, None
                else:
                    with raw_response if isinstance(raw_response, Stream) else nullcontext():
                        response, stream_ttft = collect_response_stream(raw_response, request_start=t_start)
                self._raise_if_failed(response)
                return response, stream_ttft

            response, ttft = retry_call(
                _create_and_collect,
                retries=config.retries,
                sleep_interval=config.retry_interval,
                no_retry_exceptions=NON_RETRYABLE_OPENAI_ERRORS,
            )

            total_time = time.monotonic() - t_start
            return self._build_output(response, tools, total_time, ttft)

        except NON_RETRYABLE_OPENAI_ERRORS as ex:
            return self.handle_bad_request(ex)
        except ValueError as ex:
            logger.error(f'Model [{self.model_name}] returned an invalid response: {ex}')
            raise

    async def generate_async(
        self,
        input: List[ChatMessage],
        tools: List[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        """Generate asynchronously with stream consumption inside the retry boundary."""
        request, tools, config = self._build_request(input, tools, tool_choice, config)

        try:
            t_start = time.monotonic()
            ttft: Optional[float] = None

            async def _create_and_collect() -> Tuple[Response, Optional[float]]:
                raw_response = await self.async_client.responses.create(**request)
                if self._is_response_object(raw_response):
                    response, stream_ttft = raw_response, None
                else:
                    async with raw_response if isinstance(raw_response, AsyncStream) else nullcontext():
                        response, stream_ttft = await async_collect_response_stream(raw_response, request_start=t_start)
                self._raise_if_failed(response)
                return response, stream_ttft

            response, ttft = await async_retry_call(
                _create_and_collect,
                retries=config.retries,
                sleep_interval=config.retry_interval,
                no_retry_exceptions=NON_RETRYABLE_OPENAI_ERRORS,
            )

            total_time = time.monotonic() - t_start
            return self._build_output(response, tools, total_time, ttft)

        except NON_RETRYABLE_OPENAI_ERRORS as ex:
            return self.handle_bad_request(ex)
        except ValueError as ex:
            logger.error(f'Model [{self.model_name}] returned an invalid response: {ex}')
            raise

    def _build_request(
        self,
        input: List[ChatMessage],
        tools: List[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> Tuple[Dict[str, Any], List[ToolInfo], GenerateConfig]:
        tools, tool_choice, config = self.resolve_tools(tools, tool_choice, config)
        request = dict(
            input=openai_response_messages(input),
            tools=openai_response_tools(tools) if len(tools) > 0 else NOT_GIVEN,
            tool_choice=openai_response_tool_choice(tool_choice) if len(tools) > 0 else NOT_GIVEN,
            **self.response_params(config=config, tools=len(tools) > 0),
        )
        self.validate_request_params(request)
        return request, tools, config

    @staticmethod
    def _is_response_object(response: Any) -> bool:
        return Response is not None and isinstance(response, Response)

    def _build_output(
        self,
        response: Any,
        tools: List[ToolInfo],
        total_time: float,
        ttft: Optional[float],
    ) -> ModelOutput:
        status = getattr(response, 'status', None)
        if status in ('queued', 'in_progress', 'cancelled'):
            raise ValueError(f'Responses API returned status={status}; no finished response is available to evaluate.')
        self.on_response(response.model_dump())
        choices = self.chat_choices_from_response(response, tools)
        output = model_output_from_openai_response(response, choices)
        output.time = total_time
        usage = output.usage
        output.message.perf_metrics = PerformanceMetrics(
            latency=total_time,
            ttft=ttft,
            input_tokens=usage.input_tokens if usage else 0,
            output_tokens=usage.output_tokens if usage else 0,
        )
        return output

    def response_params(self, config: GenerateConfig, tools: bool) -> Dict[str, Any]:
        self._warn_on_openai_reasoning_sampling(config)
        return openai_response_params(
            model=self.model_name,
            config=config,
            tools=tools,
            base_url=self.base_url,
        )

    def validate_request_params(self, params: Dict[str, Any]) -> None:
        if not hasattr(self, '_valid_params'):
            self._valid_params = get_supported_params(self.client.responses.create)

        extra_body = params.get('extra_body', {})
        for key in list(params.keys()):
            if key not in self._valid_params:
                extra_body[key] = params.pop(key)

        if extra_body:
            params['extra_body'] = extra_body

    def chat_choices_from_response(self, response: Response, tools: List[ToolInfo]) -> List[ChatCompletionChoice]:
        return chat_choices_from_openai_response(response, tools)

    def handle_bad_request(self, ex: APIStatusError) -> Union[ModelOutput, Exception]:
        return openai_handle_bad_request(self.model_name, ex)

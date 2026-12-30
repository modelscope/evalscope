import base64
import json
import re
import time
from collections import defaultdict
from collections.abc import AsyncIterable, Iterable
from contextlib import nullcontext
from copy import copy
from typing import Any, Dict, List, Literal, Optional, Tuple, Union, cast
from urllib.parse import urlsplit

from openai import APIStatusError, AsyncStream, OpenAIError, Stream
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionAssistantMessageParam,
    ChatCompletionChunk,
    ChatCompletionContentPartImageParam,
    ChatCompletionContentPartInputAudioParam,
    ChatCompletionContentPartParam,
    ChatCompletionContentPartRefusalParam,
    ChatCompletionContentPartTextParam,
    ChatCompletionDeveloperMessageParam,
    ChatCompletionMessage,
    ChatCompletionMessageParam,
    ChatCompletionMessageToolCall,
    ChatCompletionMessageToolCallParam,
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionToolChoiceOptionParam,
    ChatCompletionToolMessageParam,
    ChatCompletionToolParam,
    ChatCompletionUserMessageParam,
)
from openai.types.chat.chat_completion import Choice, ChoiceLogprobs
from openai.types.chat.chat_completion_message_tool_call import Function
from openai.types.completion_usage import CompletionUsage
from openai.types.shared_params.function_definition import FunctionDefinition
from pydantic import JsonValue

from evalscope.api.messages import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    Content,
    ContentAudio,
    ContentImage,
    ContentReasoning,
    ContentText,
    ContentVideo,
    parse_content_with_reasoning,
)
from evalscope.api.model import (
    ChatCompletionChoice,
    GenerateConfig,
    Logprobs,
    ModelOutput,
    ModelUsage,
    StopReason,
    as_stop_reason,
)
from evalscope.api.tool import ToolCall, ToolChoice, ToolFunction, ToolInfo, parse_tool_call
from evalscope.utils import get_logger, get_secret_value
from evalscope.utils.media_utils import guess_video_format, video_as_data_uri
from evalscope.utils.uri_utils import data_uri_to_base64, file_as_data_uri, is_data_uri, is_http_url

logger = get_logger()

ReasoningFormat = Literal['think_tag', 'reasoning_field', 'none']

BASE_64_DATA_REMOVED = '<base64-data-removed>'


class _ProviderChoice(Choice):
    """Accept provider finish reasons while retaining the SDK's other choice fields."""

    finish_reason: str


class OpenAIResponseError(OpenAIError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message

    def __str__(self) -> str:
        return f'{self.code}: {self.message}'


class EmptyCompletionError(ValueError):
    """A 200 response whose body carried no choices."""


class _NonRetryableEmptyCompletionError(EmptyCompletionError):
    pass


_NON_RETRYABLE_GATEWAY_CODES = {'400', '401', '402', '403', '404', '422'}


def raise_if_error_payload(completion: ChatCompletion) -> None:
    """Reject a completion with no choices before converting it to model output."""
    if completion.choices:
        return
    error = (completion.model_extra or {}).get('error')
    detail = f': {error}' if error else ' (no error detail in body)'
    error_type = (
        _NonRetryableEmptyCompletionError
        if isinstance(error, dict) and str(error.get('code')) in _NON_RETRYABLE_GATEWAY_CODES
        else EmptyCompletionError
    )
    raise error_type(f'Gateway returned a response with no choices{detail}')


def openai_chat_tool_call(tool_call: ToolCall) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        type='function',
        id=tool_call.id,
        function=Function(name=tool_call.function.name, arguments=json.dumps(tool_call.function.arguments)),
    )


def openai_chat_tool_call_param(tool_call: ToolCall) -> ChatCompletionMessageToolCallParam:
    return ChatCompletionMessageToolCallParam(
        id=tool_call.id,
        function=dict(name=tool_call.function.name, arguments=json.dumps(tool_call.function.arguments)),
        type='function',
    )


def _is_dashscope_endpoint(base_url: Optional[str]) -> bool:
    """Check if the base_url points to a DashScope endpoint."""
    return base_url is not None and 'dashscope' in base_url


def openai_chat_completion_part(
    content: Content,
    base_url: Optional[str] = None,
) -> Union[ChatCompletionContentPartParam, Dict[str, Any]]:
    if content.type == 'text':
        return ChatCompletionContentPartTextParam(type='text', text=content.text)
    elif content.type == 'image':
        # API takes URL or base64 encoded file. If it's a remote file or
        # data URL leave it alone, otherwise encode it
        image_url = content.image
        detail = content.detail

        if not is_http_url(image_url):
            image_url = file_as_data_uri(image_url)

        return ChatCompletionContentPartImageParam(
            type='image_url',
            image_url=dict(url=image_url, detail=detail),
        )
    elif content.type == 'audio':
        # Standard OpenAI / vllm: raw base64 (no data URI prefix)
        # DashScope: requires data URI prefix (data:<mime>;base64,...)
        audio_mime = 'audio/wav' if content.format == 'wav' else 'audio/mpeg'
        audio_data = file_as_data_uri(content.audio, default_mime_type=audio_mime)
        if not _is_dashscope_endpoint(base_url):
            audio_data = data_uri_to_base64(audio_data)
        return ChatCompletionContentPartInputAudioParam(
            type='input_audio', input_audio=dict(data=audio_data, format=content.format)
        )
    elif content.type == 'video':
        video_url = content.video
        if not is_http_url(video_url) and not is_data_uri(video_url):
            video_url = video_as_data_uri(video_url, content.format)
        part: Dict[str, Any] = {'type': 'video_url', 'video_url': {'url': video_url}}
        # DashScope extension: fps hint for video frame sampling
        if content.fps is not None:
            part['fps'] = content.fps
        return part
    else:
        raise RuntimeError(f'Content type {content.type} is not currently supported by OpenAI chat models.')


def openai_chat_message(
    message: ChatMessage,
    system_role: Literal['user', 'system', 'developer'] = 'system',
    reasoning_format: ReasoningFormat = 'think_tag',
    base_url: Optional[str] = None,
) -> ChatCompletionMessageParam:
    """Serialize a :class:`ChatMessage` into an OpenAI chat-completions message param.

    ``reasoning_format`` controls how prior-turn ``ContentReasoning`` parts on
    assistant messages are encoded for the wire — see
    :func:`openai_assistant_content` for the per-mode behavior. When
    ``'reasoning_field'`` is selected, the last ``ContentReasoning`` is also
    promoted to a top-level ``reasoning_content`` key on the assistant dict
    (required by DeepSeek V4 thinking and recommended for Qwen3 thinking).
    """
    if message.role == 'system':
        if system_role == 'user':
            return ChatCompletionUserMessageParam(role='user', content=message.text)
        elif system_role == 'system':
            return ChatCompletionSystemMessageParam(role=message.role, content=message.text)
        elif system_role == 'developer':
            return ChatCompletionDeveloperMessageParam(role='developer', content=message.text)
    elif message.role == 'user':
        return ChatCompletionUserMessageParam(
            role=message.role,
            content=(
                message.content
                if isinstance(message.content, str)
                else [openai_chat_completion_part(content, base_url=base_url) for content in message.content]
            ),
        )
    elif message.role == 'assistant':
        return _openai_assistant_message_param(message, reasoning_format)
    elif message.role == 'tool':
        return ChatCompletionToolMessageParam(
            role=message.role,
            content=(f'Error: {message.error.message}' if message.error else message.text),
            tool_call_id=str(message.tool_call_id),
        )
    else:
        raise ValueError(f'Unexpected message role {message.role}')


def _openai_assistant_message_param(
    message: ChatMessageAssistant,
    reasoning_format: ReasoningFormat,
) -> ChatCompletionAssistantMessageParam:
    """Build the assistant-role message dict, optionally with a top-level
    ``reasoning_content`` field when ``reasoning_format='reasoning_field'``.

    The OpenAI Python SDK's ``ChatCompletionAssistantMessageParam`` is a
    ``TypedDict(total=False)``; extra keys are not stripped at runtime and the
    SDK forwards them verbatim to the server. We build a plain dict so the
    extra ``reasoning_content`` key survives, then cast it back to the
    TypedDict for the caller's signature.
    """
    payload: Dict[str, Any] = {'role': message.role, 'content': openai_assistant_content(message, reasoning_format)}
    if message.tool_calls:
        payload['tool_calls'] = [openai_chat_tool_call_param(call) for call in message.tool_calls]
    if reasoning_format == 'reasoning_field':
        reasoning_text = _extract_last_reasoning(message)
        if reasoning_text is not None:
            if not reasoning_text.strip():
                logger.debug(
                    'reasoning_field mode: extracted reasoning is blank; '
                    'injecting single-space placeholder to satisfy strict server validation '
                    '(e.g. DeepSeek V4 thinking mode rejects empty reasoning_content).'
                )
                reasoning_text = ' '
            payload['reasoning_content'] = reasoning_text
    return cast(ChatCompletionAssistantMessageParam, payload)


def _extract_last_reasoning(message: ChatMessageAssistant) -> Optional[str]:
    """Return the last ``ContentReasoning.reasoning`` from a multi-part assistant
    message, or ``None`` if the message has no reasoning parts (e.g. content is
    a plain string, or all parts are text/other).

    Multiple ``ContentReasoning`` parts are deduplicated to the last one to
    match litellm's behavior in
    ``litellm/llms/deepseek/chat/transformation.py``.
    """
    if isinstance(message.content, str):
        return None
    last_reasoning: Optional[str] = None
    for c in message.content:
        if c.type == 'reasoning':
            last_reasoning = c.reasoning
    return last_reasoning


def openai_chat_messages(
    messages: List[ChatMessage],
    system_role: Literal['user', 'system', 'developer'] = 'system',
    reasoning_format: ReasoningFormat = 'think_tag',
    base_url: Optional[str] = None,
) -> List[ChatCompletionMessageParam]:
    return [openai_chat_message(message, system_role, reasoning_format, base_url=base_url) for message in messages]


_OPENAI_REASONING_MODEL_PATTERN = re.compile(r'^(?:o[1-9](?:-|$)|gpt-[5-9])')


def is_openai_reasoning_model(model: str) -> bool:
    """Return True when the model belongs to an OpenAI reasoning family (o-series, gpt-5 or later)."""
    name = model.rsplit('/', 1)[-1].strip().lower()
    return _OPENAI_REASONING_MODEL_PATTERN.match(name) is not None


def is_openai_official_endpoint(base_url: Optional[str]) -> bool:
    """Return True when ``base_url`` points at OpenAI's own API host."""
    if not base_url:
        return False
    return urlsplit(base_url).hostname == 'api.openai.com'


def _uses_openai_reasoning_defaults(model: str, base_url: Optional[str]) -> bool:
    """True when the request goes to api.openai.com for a reasoning model.

    Those models reject ``max_tokens`` (they take ``max_completion_tokens``) and reject a
    ``temperature`` other than 1, so the sampling parameters have to be left out. Other
    OpenAI-compatible endpoints keep the historical parameters.
    """
    return is_openai_official_endpoint(base_url) and is_openai_reasoning_model(model)


def openai_completion_params(
    model: str,
    config: GenerateConfig,
    tools: bool,
    base_url: Optional[str] = None,
) -> Dict[str, Any]:
    params: Dict[str, Any] = dict(model=model)
    openai_reasoning = _uses_openai_reasoning_defaults(model, base_url)
    # handle stream option
    if config.stream is not None:
        params['stream'] = config.stream
        if config.stream:
            params['stream_options'] = {'include_usage': True}
    if config.timeout is not None:
        params['timeout'] = config.timeout
    if config.max_tokens is not None:
        if openai_reasoning:
            params['max_completion_tokens'] = config.max_tokens
        else:
            params['max_tokens'] = config.max_tokens
    if config.frequency_penalty is not None:
        params['frequency_penalty'] = config.frequency_penalty
    if config.stop_seqs is not None:
        params['stop'] = config.stop_seqs
    if config.presence_penalty is not None:
        params['presence_penalty'] = config.presence_penalty
    if config.repetition_penalty is not None:
        params['repetition_penalty'] = config.repetition_penalty
    if config.logit_bias is not None:
        params['logit_bias'] = config.logit_bias
    if config.seed is not None:
        params['seed'] = config.seed
    if config.temperature is not None and not openai_reasoning:
        params['temperature'] = config.temperature
    if config.top_p is not None and not openai_reasoning:
        params['top_p'] = config.top_p
    if config.top_k is not None:
        params['top_k'] = config.top_k
    if config.n is not None:
        params['n'] = config.n
    if config.logprobs is not None:
        params['logprobs'] = config.logprobs
    if config.top_logprobs is not None:
        params['top_logprobs'] = config.top_logprobs
    if tools and config.parallel_tool_calls is not None:
        params['parallel_tool_calls'] = config.parallel_tool_calls
    if config.reasoning_effort is not None:
        params['reasoning_effort'] = config.reasoning_effort
    if config.response_schema is not None:
        params['response_format'] = dict(
            type='json_schema',
            json_schema=dict(
                name=config.response_schema.name,
                schema=config.response_schema.json_schema.model_dump(exclude_none=True),
                description=config.response_schema.description,
                strict=config.response_schema.strict,
            ),
        )
    if config.extra_body:
        params['extra_body'] = config.extra_body
    if config.extra_query:
        params['extra_query'] = config.extra_query
    if config.extra_headers:
        params['extra_headers'] = get_secret_value(config.extra_headers)

    return params


def openai_assistant_content(
    message: ChatMessageAssistant,
    reasoning_format: ReasoningFormat = 'think_tag',
) -> str:
    """Render the assistant message's ``content`` field for an OpenAI-compatible payload.

    In agent bridge scenarios, ``ChatMessageAssistant`` can carry concepts
    (``ContentReasoning``, ``.internal``) that are not part of the OpenAI
    choices API. ``reasoning_format`` controls how ``ContentReasoning`` parts
    are handled:

    - ``'think_tag'`` (default): smuggle reasoning into the plain text as
      ``<think>...</think>`` so it survives multi-turn round-trips on
      providers that accept inline <think> blocks (e.g. OpenAI, Together, Groq).
    - ``'reasoning_field'``: drop reasoning from the content string; the
      caller is expected to write it as a top-level ``reasoning_content``
      field on the assistant message dict.
    - ``'none'``: drop reasoning entirely; the wire payload carries no trace
      of the prior-turn CoT. Required for DeepSeek R1 (legacy), which
      forbids ``reasoning_content`` in request messages.

    ``.internal`` smuggling via ``<internal>...</internal>`` is preserved
    across all modes (agent-bridge invariant).
    """
    if isinstance(message.content, str):
        content = message.content
    else:
        content = ''
        for c in message.content:
            if c.type == 'reasoning':
                if reasoning_format == 'think_tag':
                    attribs = ''
                    if c.signature is not None:
                        attribs = f'{attribs} signature="{c.signature}"'
                    if c.redacted:
                        attribs = f'{attribs} redacted="true"'
                    content = f'{content}\n<think{attribs}>\n{c.reasoning}\n</think>\n'
                # 'reasoning_field' and 'none' both drop reasoning from content
            elif c.type == 'text':
                content = f'{content}\n{c.text}'

    if message.internal:
        content = f"""{content}\n<internal>{
            base64.b64encode(json.dumps(message.internal).encode('utf-8')).decode('utf-8')
        }</internal>\n"""
    return content


def openai_chat_choices(choices: List[ChatCompletionChoice], include_reasoning: bool = True) -> List[Choice]:
    oai_choices: List[Choice] = []
    # Translate the legacy ``include_reasoning`` toggle into the new
    # ``reasoning_format`` axis. ``False`` historically meant "strip reasoning
    # from the assistant content before handing it back to tau/terminal_bench",
    # which is exactly the ``'none'`` mode; ``True`` preserves the prior
    # ``<think>``-tag inlining.
    reasoning_format: ReasoningFormat = 'think_tag' if include_reasoning else 'none'

    for index, choice in enumerate(choices):
        # Handle content
        content = openai_assistant_content(choice.message, reasoning_format=reasoning_format)

        # Handle tool calls
        if choice.message.tool_calls:
            tool_calls = [openai_chat_tool_call(tc) for tc in choice.message.tool_calls]
        else:
            tool_calls = None
        message = ChatCompletionMessage(role='assistant', content=content, tool_calls=tool_calls)
        oai_choices.append(
            Choice(
                finish_reason=openai_finish_reason(choice.stop_reason),
                index=index,
                message=message,
                logprobs=ChoiceLogprobs(**choice.logprobs.model_dump()) if choice.logprobs is not None else None,
            )
        )

    return oai_choices


def openai_completion_usage(usage: ModelUsage) -> CompletionUsage:
    return CompletionUsage(
        completion_tokens=usage.output_tokens,
        prompt_tokens=usage.input_tokens,
        total_tokens=usage.total_tokens,
    )


def openai_finish_reason(
    stop_reason: StopReason,
) -> Literal['stop', 'length', 'tool_calls', 'content_filter', 'function_call']:
    if stop_reason in ('stop', 'tool_calls', 'content_filter'):
        return stop_reason
    elif stop_reason == 'model_length':
        return 'length'
    else:
        return 'stop'


def openai_chat_tool_param(tool: ToolInfo) -> ChatCompletionToolParam:
    function = FunctionDefinition(
        name=tool.name,
        description=tool.description,
        parameters=tool.parameters.model_dump(exclude_none=True),
    )
    return ChatCompletionToolParam(type='function', function=function)


def openai_chat_tools(tools: List[ToolInfo]) -> List[ChatCompletionToolParam]:
    return [openai_chat_tool_param(tool) for tool in tools]


def openai_chat_tool_choice(
    tool_choice: ToolChoice,
) -> ChatCompletionToolChoiceOptionParam:
    if isinstance(tool_choice, ToolFunction):
        return ChatCompletionNamedToolChoiceParam(type='function', function=dict(name=tool_choice.name))
    # openai supports 'any' via the 'required' keyword
    elif tool_choice == 'any':
        return 'required'
    else:
        return tool_choice


def chat_tool_calls_from_openai(message: ChatCompletionMessage, tools: List[ToolInfo]) -> Optional[List[ToolCall]]:
    if message.tool_calls:
        return [
            parse_tool_call(call.id, call.function.name, call.function.arguments, tools) for call in message.tool_calls
        ]
    else:
        return None


def chat_messages_from_openai(
    model: str,
    messages: List[ChatCompletionMessageParam],
) -> List[ChatMessage]:
    # track tool names by id
    tool_names: Dict[str, str] = {}

    chat_messages: List[ChatMessage] = []

    for message in messages:
        content: Union[str, List[Content]] = []
        if message['role'] == 'system' or message['role'] == 'developer':
            sys_content = message['content']
            if isinstance(sys_content, str):
                chat_messages.append(ChatMessageSystem(content=sys_content))
            else:
                content = []
                for sc in sys_content:
                    content.extend(content_from_openai(sc))
                chat_messages.append(ChatMessageSystem(content=content))
        elif message['role'] == 'user':
            user_content = message['content']
            if isinstance(user_content, str):
                chat_messages.append(ChatMessageUser(content=user_content))
            else:
                content = []
                for uc in user_content:
                    content.extend(content_from_openai(uc))
                chat_messages.append(ChatMessageUser(content=content))
        elif message['role'] == 'assistant':
            # resolve content
            refusal: Optional[Literal[True]] = None
            internal: Optional[JsonValue] = None
            asst_content = message.get('content', None)
            if isinstance(asst_content, str):
                # Even though the choices API doesn't take advantage of .internal,
                # we could be transforming from OpenAI choices to Inspect for agent
                # bridge scenarios where a different model (that does use .internal)
                # is the actual model being used.
                asst_content, internal = _parse_content_with_internal(asst_content)
                asst_content, smuggled_reasoning = parse_content_with_reasoning(asst_content)
                if smuggled_reasoning:
                    content = [
                        smuggled_reasoning,
                        ContentText(text=asst_content),
                    ]
                else:
                    content = asst_content
            elif asst_content is None:
                content = message.get('refusal', None) or ''
                if content:
                    refusal = True
            else:
                content = []
                for ac in asst_content:
                    content.extend(content_from_openai(ac, parse_reasoning=True))

            # resolve reasoning (OpenAI doesn't suport this however OpenAI-compatible
            # interfaces e.g. DeepSeek do include this field so we pluck it out)
            reasoning = message.get('reasoning_content', None) or message.get('reasoning', None)
            if reasoning is not None:
                # normalize content to an array
                if isinstance(content, str):
                    content = [ContentText(text=content, refusal=refusal)]

                # insert reasoning
                content.insert(0, ContentReasoning(reasoning=str(reasoning)))

            # return message
            if 'tool_calls' in message:
                tool_calls: List[ToolCall] = []
                for call in message['tool_calls']:
                    tool_calls.append(tool_call_from_openai(call))
                    tool_names[call['id']] = call['function']['name']

            else:
                tool_calls = []

            chat_messages.append(
                ChatMessageAssistant(
                    content=content,
                    tool_calls=tool_calls or None,
                    model=model,
                    source='generate',
                    internal=internal,
                )
            )
        elif message['role'] == 'tool':
            tool_content = message.get('content', None) or ''
            if isinstance(tool_content, str):
                # If tool_content is a simple str, it could be the result of some
                # sub-agent tool call that has <think> or <internal> smuggled inside
                # of it to support agent bridge scenarios. We have to strip that
                # data. To be clear, if it's <think>, we'll strip the <think> tag,
                # but the reasoning summary itself will remain in the content.
                content, _ = _parse_content_with_internal(tool_content)
                content, _ = parse_content_with_reasoning(content)
            else:
                content = []
                for tc in tool_content:
                    content.extend(content_from_openai(tc))
            chat_messages.append(
                ChatMessageTool(
                    content=content,
                    tool_call_id=message['tool_call_id'],
                    function=tool_names.get(message['tool_call_id'], ''),
                )
            )
        else:
            raise ValueError(f'Unexpected message param type: {type(message)}')

    return chat_messages


def tool_call_from_openai(tool_call: ChatCompletionMessageToolCallParam) -> ToolCall:
    return parse_tool_call(
        tool_call['id'],
        tool_call['function']['name'],
        tool_call['function']['arguments'],
    )


def _input_audio_source(data: str, audio_format: str) -> str:
    """Wrap bare OpenAI audio in a data URI while preserving dataset paths and URLs."""
    # An extensionless filename can also be valid base64. Check just the audio header
    # without decoding a potentially large recording.
    if len(data) < 16 or len(data) % 4 or not re.fullmatch(r'[A-Za-z0-9+/]+={0,2}', data):
        return data
    header = base64.b64decode(data[:16])
    if audio_format == 'wav' and header.startswith(b'RIFF') and header[8:12] == b'WAVE':
        return f'data:audio/wav;base64,{data}'
    # MP3 can start with an ID3 tag or directly with an MPEG frame sync.
    if audio_format == 'mp3' and (header.startswith(b'ID3') or (header[0] == 0xFF and header[1] & 0xE0 == 0xE0)):
        return f'data:audio/mpeg;base64,{data}'
    return data


def content_from_openai(
    content: Union[ChatCompletionContentPartParam, ChatCompletionContentPartRefusalParam, Content],
    parse_reasoning: bool = False,
) -> List[Content]:
    # already-parsed shortcut
    if isinstance(content, Content):
        return [content]

    # Some providers omit the type tag and use "object-with-a-single-field" encoding
    if 'type' not in content and len(content) == 1:
        content['type'] = list(content.keys())[0]  # type: ignore[arg-type]
    if content['type'] == 'text':
        text = content['text']
        if parse_reasoning:
            content_text, content_reasoning = parse_content_with_reasoning(text)
            if content_reasoning:
                return [
                    content_reasoning,
                    ContentText(text=content_text),
                ]
            else:
                return [ContentText(text=text)]
        else:
            return [ContentText(text=text)]
    elif content['type'] == 'reasoning':  # type: ignore[comparison-overlap]
        return [ContentReasoning(reasoning=content['reasoning'])]
    elif content['type'] == 'image_url':
        return [ContentImage(image=content['image_url']['url'], detail=content['image_url'].get('detail', 'auto'))]
    elif content['type'] == 'input_audio':
        audio = content['input_audio']
        return [ContentAudio(audio=_input_audio_source(audio['data'], audio['format']), format=audio['format'])]
    elif content['type'] == 'video_url':  # type: ignore[comparison-overlap]
        video_url = content['video_url']
        if isinstance(video_url, str):
            video = video_url
            video_format = guess_video_format(video)
            start = None
            end = None
            fps = None
        else:
            video = video_url['url']
            video_format = video_url.get('format') or guess_video_format(video)
            start = video_url.get('start')
            end = video_url.get('end')
            fps = video_url.get('fps')
        return [ContentVideo(video=video, format=video_format, start=start, end=end, fps=fps)]
    elif content['type'] == 'refusal':
        return [ContentText(text=content['refusal'], refusal=True)]
    else:
        content_type = content['type']
        raise ValueError(f"Unexpected content type '{content_type}' in message.")


def chat_message_assistant_from_openai(
    model: str,
    message: ChatCompletionMessage,
    tools: List[ToolInfo],
    reasoning_tokens: Optional[int] = None,
) -> ChatMessageAssistant:
    refusal = getattr(message, 'refusal', None)
    reasoning = getattr(message, 'reasoning_content', None) or getattr(message, 'reasoning', None)

    msg_content = refusal or message.content or ''
    if reasoning is not None:
        content: Union[str, List[Content]] = [
            ContentReasoning(reasoning=str(reasoning), reasoning_tokens=reasoning_tokens),
            ContentText(text=msg_content, refusal=True if refusal else None),
        ]
    elif refusal is not None:
        content = [ContentText(text=msg_content, refusal=True)]
    else:
        content = msg_content

    return ChatMessageAssistant(
        content=content,
        model=model,
        source='generate',
        tool_calls=chat_tool_calls_from_openai(message, tools),
    )


def model_output_from_openai(
    completion: ChatCompletion,
    choices: list[ChatCompletionChoice],
) -> ModelOutput:
    finish_reasons: Dict[str, str] = {
        str(choice.index): choice.finish_reason
        for choice in completion.choices
        if choice.finish_reason is not None and as_stop_reason(choice.finish_reason) == 'unknown'
    }
    return ModelOutput(
        id=completion.id,
        model=completion.model,
        choices=choices,
        metadata={'finish_reasons': finish_reasons} if finish_reasons else None,
        usage=(
            ModelUsage(
                # Some providers omit a count (Gemini's completion_tokens when max_tokens is hit during reasoning).
                input_tokens=completion.usage.prompt_tokens or 0,
                output_tokens=completion.usage.completion_tokens or 0,
                input_tokens_cache_read=(
                    completion.usage.prompt_tokens_details.cached_tokens
                    if completion.usage.prompt_tokens_details is not None
                    else None
                ),
                input_tokens_cache_write=(
                    getattr(completion.usage.prompt_tokens_details, 'cache_write_tokens', None)
                    if completion.usage.prompt_tokens_details is not None
                    else None
                ),
                reasoning_tokens=(
                    completion.usage.completion_tokens_details.reasoning_tokens
                    if completion.usage.completion_tokens_details is not None
                    else None
                ),
                total_tokens=completion.usage.total_tokens or 0,
            )
            if completion.usage
            else None
        ),
    )


def chat_choices_from_openai(response: ChatCompletion, tools: List[ToolInfo]) -> List[ChatCompletionChoice]:
    if response.choices is None:
        raise ValueError(
            f'Model response contains no choices (choices=None). '
            f'Response id={getattr(response, "id", "unknown")}, '
            f'model={getattr(response, "model", "unknown")}. '
            f'This may indicate the model returned an empty or malformed response.'
        )
    # Extract reasoning_tokens from usage.completion_tokens_details if available
    reasoning_tokens: Optional[int] = None
    if response.usage and getattr(response.usage, 'completion_tokens_details', None) is not None:
        reasoning_tokens = getattr(response.usage.completion_tokens_details, 'reasoning_tokens', None)

    choices = list(response.choices)
    choices.sort(key=lambda c: c.index)
    return [
        ChatCompletionChoice(
            message=chat_message_assistant_from_openai(
                response.model,
                choice.message,
                tools,
                reasoning_tokens=reasoning_tokens,
            ),
            stop_reason=as_stop_reason(choice.finish_reason),
            logprobs=(
                Logprobs(**choice.logprobs.model_dump())
                if choice.logprobs and choice.logprobs.content is not None
                else None
            ),
        )
        for choice in choices
    ]


def _bad_request_message(e: APIStatusError) -> str:
    if isinstance(e.body, dict) and 'message' in e.body:
        return str(e.body.get('message'))
    return e.message


def bad_request_stop_reason(e: APIStatusError) -> Optional[StopReason]:
    """Stop reason a bad-request error can be degraded to, or ``None`` when it must fail.

    Shared by :func:`openai_handle_bad_request` and the ``retry_status_codes`` gate so
    context-length / content-filter errors keep degrading instead of being retried.
    """
    if e.code == 'context_length_exceeded':
        return 'model_length'
    elif (
        e.code == 'invalid_prompt'  # seems to happen for o1/o3
        or e.code == 'content_policy_violation'  # seems to happen for vision
        or e.code == 'content_filter'  # seems to happen on azure
    ):
        return 'content_filter'

    # Provider-specific message-pattern fallback for non-OpenAI APIs that
    # surface context-window overflow under generic error codes (e.g. DashScope
    # uses code='invalid_parameter_error' with "Range of input length ...").
    msg = (_bad_request_message(e) or '').lower()
    if any(
        p in msg
        for p in (
            'input length',
            'maximum context length',
            'context window',
            'too many tokens',
        )
    ):
        return 'model_length'
    return None


def openai_handle_bad_request(model_name: str, e: APIStatusError) -> Union[ModelOutput, Exception]:
    content = _bad_request_message(e)
    stop_reason = bad_request_stop_reason(e)
    if stop_reason:
        return ModelOutput.from_content(model=model_name, content=content, stop_reason=stop_reason)
    raise e


def openai_media_filter(key: Optional[JsonValue], value: JsonValue) -> JsonValue:
    # remove images from raw api call
    if key == 'output' and isinstance(value, dict) and 'image_url' in value:
        value = copy(value)
        value.update(image_url=BASE_64_DATA_REMOVED)
    if key == 'image_url' and isinstance(value, dict) and 'url' in value:
        url = str(value.get('url'))
        if url.startswith('data:'):
            value = copy(value)
            value.update(url=BASE_64_DATA_REMOVED)
    elif key == 'input_audio' and isinstance(value, dict) and 'data' in value:
        value = copy(value)
        value.update(data=BASE_64_DATA_REMOVED)
    elif key == 'video_url' and isinstance(value, dict) and 'url' in value:
        url = str(value.get('url'))
        if url.startswith('data:'):
            value = copy(value)
            value.update(url=BASE_64_DATA_REMOVED)
    return value


def _parse_content_with_internal(
    content: str,
) -> Tuple[str, Optional[JsonValue]]:
    """
    Extracts and removes a smuggled <internal>...</internal> tag from the content string, if present.

    Note:
        This OpenAI model does not natively use `.internal`. However, in bridge
        scenarios—where output from a model that does use `.internal` is routed
        through this code—such a tag may be present and should be handled.

    Args:
        content: The input string, possibly containing an <internal> tag with
        base64-encoded JSON.

    Returns:
        tuple[str, JsonValue | None]:
            - The content string with the <internal>...</internal> tag removed (if present), otherwise the original string.
            - The decoded and parsed internal value (if present), otherwise None.

    Raises:
        json.JSONDecodeError: If the content of the <internal> tag is not valid JSON after decoding.
        UnicodeDecodeError: If the content of the <internal> tag is not valid UTF-8 after base64 decoding.
    """  # noqa: E501
    internal_pattern = r'<internal>(.*?)</internal>'
    internal_match = re.search(r'<internal>(.*?)</internal>', content, re.DOTALL)

    return (
        (
            re.sub(internal_pattern, '', content, flags=re.DOTALL).strip(),
            json.loads(base64.b64decode(internal_match.group(1)).decode('utf-8')),
        )
        if internal_match
        else (content, None)
    )


def _stream_finish_reasons(
    chunks: List[ChatCompletionChunk], finish_reason_chunks: Optional[List[ChatCompletionChunk]]
) -> Dict[int, str]:
    """Require an explicit terminal state for every choice observed in a stream."""
    indices = {choice.index for chunk in chunks for choice in chunk.choices}
    finish_reasons: Dict[int, str] = {}
    for chunk in chunks if finish_reason_chunks is None else finish_reason_chunks:
        for choice in chunk.choices:
            indices.add(choice.index)
            if choice.finish_reason:
                finish_reasons[choice.index] = choice.finish_reason

    if not indices:
        raise RuntimeError('No valid chat completion chunks received from stream')
    unfinished = indices - finish_reasons.keys()
    if unfinished:
        raise RuntimeError(f'Stream ended without a finish reason for choices {sorted(unfinished)}')
    return finish_reasons


def _stream_tool_call_key(calls: Dict[Any, Dict[str, Any]], tool_call: Any) -> Any:
    """Return the key of the call a streamed tool-call delta belongs to.

    Chunks normally carry the ``index`` of their call. Some OpenAI-compatible endpoints (for
    example Gemini's) omit it, which would merge every parallel call into one. Without an
    index, a delta continues the latest call, unless it starts a new one: it carries a different
    id, or it names a function when the latest call already has a name.
    """
    index = getattr(tool_call, 'index', None)
    if index is not None:
        return index
    if not calls:
        return 0
    last_key = next(reversed(calls))
    last = calls[last_key]
    call_id = getattr(tool_call, 'id', None)
    name = getattr(getattr(tool_call, 'function', None), 'name', None)
    if call_id:
        starts_new_call = last['id'] is not None and call_id != last['id']
    else:
        starts_new_call = bool(name) and bool(last['function']['name'])
    return last_key + 1 if starts_new_call else last_key


def requested_choice_count(request: Dict[str, Any]) -> Optional[int]:
    extra_body = request.get('extra_body') or {}
    expected = extra_body.get('n', request.get('n'))
    return expected if isinstance(expected, int) and expected >= 1 else None


def require_stream_choices(completion: ChatCompletion, expected: Optional[int]) -> None:
    if expected is None:
        return
    received = {choice.index for choice in completion.choices if 0 <= choice.index < expected}
    if len(received) != expected:
        raise RuntimeError(
            f'Stream ended before sending all {expected} requested choices (received indices {sorted(received)})'
        )


def collect_stream_response(
    response_stream: Iterable[ChatCompletionChunk],
    request_start: Optional[float] = None,
    finish_reason_chunks: Optional[List[ChatCompletionChunk]] = None,
) -> Tuple[ChatCompletion, Optional[float]]:
    """Consume a streaming chat completion and aggregate chunks into a single ChatCompletion.

    Args:
        response_stream: Iterable of ChatCompletionChunk objects from the OpenAI SDK.
        request_start: ``time.monotonic()`` timestamp captured immediately before the
            underlying HTTP request was initiated (e.g. before ``retry_call``).  When
            provided, TTFT is measured from that point so that connection-establishment
            and header-receive latency are included.  When ``None``, TTFT is measured
            from the moment this function is entered (legacy behaviour).
        finish_reason_chunks: Original terminal chunks recorded by a provider adapter
            before normalization. When supplied, use these instead of normalized
            finish reasons, which may be synthesized or lost by a provider wrapper.

    Returns:
        A tuple of:
        - The assembled :class:`ChatCompletion` object.
        - Time To First Token (TTFT) in seconds measured from ``request_start`` (or
          from function entry when ``request_start`` is ``None``) until the first chunk
          carrying non-empty content or tool-call data arrives.
          ``None`` if no content chunk was observed.

    Raises:
        RuntimeError: If the stream is empty or any choice lacks a finish reason.
    """
    with response_stream if isinstance(response_stream, Stream) else nullcontext():
        return _collect_stream_response(response_stream, request_start, finish_reason_chunks)


def _collect_stream_response(
    response_stream: Iterable[ChatCompletionChunk],
    request_start: Optional[float],
    finish_reason_chunks: Optional[List[ChatCompletionChunk]],
) -> Tuple[ChatCompletion, Optional[float]]:
    collected_chunks: List[ChatCompletionChunk] = []
    collected_messages = defaultdict(list)
    collected_refusals = defaultdict(list)
    collected_reasoning = defaultdict(list)
    collected_tool_calls = defaultdict(dict)
    collected_logprobs = defaultdict(dict)

    t_start = request_start if request_start is not None else time.monotonic()
    ttft: Optional[float] = None

    usage = None
    for chunk in response_stream:
        if getattr(chunk, 'usage', None) is not None:
            usage = chunk.usage
        if not getattr(chunk, 'choices', None):
            # vLLM/SGLang report a failure after HTTP 200 as an SSE event with
            # object == 'error' (no choices). The OpenAI SDK only raises on the
            # {"error": ...} form; the {"object": "error", ...} form reaches
            # here and must not be silently skipped, otherwise a partial reply
            # is counted as success. See modelscope/evalscope#1906.
            if getattr(chunk, 'object', None) == 'error':
                raise EmptyCompletionError(f'Stream returned an error event with no choices: {chunk.model_extra or {}}')
            continue
        collected_chunks.append(chunk)
        for choice in chunk.choices:
            reasoning_content = getattr(choice.delta, 'reasoning_content', None)
            if reasoning_content is None or reasoning_content == '':
                reasoning_content = getattr(choice.delta, 'reasoning', None)

            refusal = getattr(choice.delta, 'refusal', None)

            # Detect first meaningful content chunk for TTFT
            has_content = (
                (choice.delta.content is not None and choice.delta.content != '')
                or bool(refusal)
                or (reasoning_content is not None and reasoning_content != '')
                or (hasattr(choice.delta, 'tool_calls') and choice.delta.tool_calls)
            )
            if ttft is None and has_content:
                ttft = time.monotonic() - t_start

            # Handle reasoning content
            if reasoning_content is not None:
                collected_reasoning[choice.index].append(str(reasoning_content))

            # Handle regular content
            if choice.delta.content is not None:
                collected_messages[choice.index].append(choice.delta.content)
            if refusal:
                collected_refusals[choice.index].append(refusal)

            if choice.logprobs is not None:
                logprobs = collected_logprobs[choice.index]
                for field in ('content', 'refusal'):
                    tokens = getattr(choice.logprobs, field)
                    if tokens is not None:
                        logprobs.setdefault(field, []).extend(tokens)

            # Handle tool calls
            if hasattr(choice.delta, 'tool_calls') and choice.delta.tool_calls:
                for tool_call in choice.delta.tool_calls:
                    tool_id = _stream_tool_call_key(collected_tool_calls[choice.index], tool_call)

                    # Initialize tool call if not present
                    if tool_id not in collected_tool_calls[choice.index]:
                        collected_tool_calls[choice.index][tool_id] = {
                            'id': tool_call.id if hasattr(tool_call, 'id') and tool_call.id else None,
                            'type': tool_call.type if hasattr(tool_call, 'type') and tool_call.type else None,
                            'function': {'name': '', 'arguments': ''},
                        }

                    # Update tool call with new chunks
                    if hasattr(tool_call, 'function'):
                        if hasattr(tool_call.function, 'name') and tool_call.function.name:
                            collected_tool_calls[choice.index][tool_id]['function']['name'] += tool_call.function.name

                        if hasattr(tool_call.function, 'arguments') and tool_call.function.arguments:
                            collected_tool_calls[choice.index][tool_id]['function']['arguments'] += (
                                tool_call.function.arguments
                            )

                    # Update ID if it was received later
                    if hasattr(tool_call, 'id') and tool_call.id:
                        collected_tool_calls[choice.index][tool_id]['id'] = tool_call.id

    finish_reasons = _stream_finish_reasons(collected_chunks, finish_reason_chunks)
    choices = []
    for index, finish_reason in finish_reasons.items():
        full_reply_content = ''.join(collected_messages.get(index, []))
        reasoning = ''.join(collected_reasoning.get(index, []))

        # Process tool_calls for this choice if any exists
        tool_calls_list = None
        if index in collected_tool_calls and collected_tool_calls[index]:
            tool_calls_list = list(collected_tool_calls[index].values())
            # Filter out any tool calls with None id (incomplete tool calls)
            tool_calls_list = [tc for tc in tool_calls_list if tc['id'] is not None]

        message_kwargs = {'role': 'assistant', 'content': full_reply_content}
        if index in collected_refusals:
            message_kwargs['refusal'] = ''.join(collected_refusals[index])

        if reasoning:
            message_kwargs['reasoning_content'] = reasoning

        if tool_calls_list:
            message_kwargs['tool_calls'] = tool_calls_list

        choice = _ProviderChoice(
            finish_reason=finish_reason,
            index=index,
            message=ChatCompletionMessage(**message_kwargs),
            logprobs=ChoiceLogprobs(**collected_logprobs[index]) if index in collected_logprobs else None,
        )
        choices.append(choice)

    # build the final completion object
    return ChatCompletion(
        id=collected_chunks[0].id,
        choices=choices,
        created=collected_chunks[0].created,
        model=collected_chunks[0].model,
        object='chat.completion',
        usage=usage if usage is not None else getattr(collected_chunks[-1], 'usage', None),
    ), ttft


async def async_collect_stream_response(
    response_stream: AsyncIterable[ChatCompletionChunk],
    request_start: Optional[float] = None,
    finish_reason_chunks: Optional[List[ChatCompletionChunk]] = None,
) -> Tuple[ChatCompletion, Optional[float]]:
    """Async version of :func:`collect_stream_response`.

    Consumes an ``AsyncStream[ChatCompletionChunk]`` returned by
    ``AsyncOpenAI.chat.completions.create(stream=True)`` and assembles the
    chunks into a single :class:`ChatCompletion`.

    Args:
        response_stream: Async iterable of ``ChatCompletionChunk`` objects.
        request_start: ``time.monotonic()`` timestamp for TTFT measurement.
        finish_reason_chunks: Original terminal chunks recorded before provider
            normalization, as in :func:`collect_stream_response`.

    Returns:
        A tuple of the assembled ``ChatCompletion`` and TTFT in seconds
        (or ``None`` if no content chunk was observed).

    Raises:
        RuntimeError: If the stream is empty or any choice lacks a finish reason.
    """
    async with response_stream if isinstance(response_stream, AsyncStream) else nullcontext():
        return await _async_collect_stream_response(response_stream, request_start, finish_reason_chunks)


async def _async_collect_stream_response(
    response_stream: AsyncIterable[ChatCompletionChunk],
    request_start: Optional[float],
    finish_reason_chunks: Optional[List[ChatCompletionChunk]],
) -> Tuple[ChatCompletion, Optional[float]]:
    collected_chunks: List[ChatCompletionChunk] = []
    collected_messages = defaultdict(list)
    collected_refusals = defaultdict(list)
    collected_reasoning = defaultdict(list)
    collected_tool_calls = defaultdict(dict)
    collected_logprobs = defaultdict(dict)

    t_start = request_start if request_start is not None else time.monotonic()
    ttft: Optional[float] = None

    usage = None
    async for chunk in response_stream:
        if getattr(chunk, 'usage', None) is not None:
            usage = chunk.usage
        if not getattr(chunk, 'choices', None):
            # vLLM/SGLang report a failure after HTTP 200 as an SSE event with
            # object == 'error' (no choices). The OpenAI SDK only raises on the
            # {"error": ...} form; the {"object": "error", ...} form reaches
            # here and must not be silently skipped, otherwise a partial reply
            # is counted as success. See modelscope/evalscope#1906.
            if getattr(chunk, 'object', None) == 'error':
                raise EmptyCompletionError(f'Stream returned an error event with no choices: {chunk.model_extra or {}}')
            continue
        collected_chunks.append(chunk)
        for choice in chunk.choices:
            reasoning_content = getattr(choice.delta, 'reasoning_content', None)
            if reasoning_content is None or reasoning_content == '':
                reasoning_content = getattr(choice.delta, 'reasoning', None)

            refusal = getattr(choice.delta, 'refusal', None)

            # Detect first meaningful content chunk for TTFT
            has_content = (
                (choice.delta.content is not None and choice.delta.content != '')
                or bool(refusal)
                or (reasoning_content is not None and reasoning_content != '')
                or (hasattr(choice.delta, 'tool_calls') and choice.delta.tool_calls)
            )
            if ttft is None and has_content:
                ttft = time.monotonic() - t_start

            # Handle reasoning content
            if reasoning_content is not None:
                collected_reasoning[choice.index].append(str(reasoning_content))

            # Handle regular content
            if choice.delta.content is not None:
                collected_messages[choice.index].append(choice.delta.content)
            if refusal:
                collected_refusals[choice.index].append(refusal)

            if choice.logprobs is not None:
                logprobs = collected_logprobs[choice.index]
                for field in ('content', 'refusal'):
                    tokens = getattr(choice.logprobs, field)
                    if tokens is not None:
                        logprobs.setdefault(field, []).extend(tokens)

            # Handle tool calls
            if hasattr(choice.delta, 'tool_calls') and choice.delta.tool_calls:
                for tool_call in choice.delta.tool_calls:
                    tool_id = _stream_tool_call_key(collected_tool_calls[choice.index], tool_call)

                    # Initialize tool call if not present
                    if tool_id not in collected_tool_calls[choice.index]:
                        collected_tool_calls[choice.index][tool_id] = {
                            'id': tool_call.id if hasattr(tool_call, 'id') and tool_call.id else None,
                            'type': tool_call.type if hasattr(tool_call, 'type') and tool_call.type else None,
                            'function': {'name': '', 'arguments': ''},
                        }

                    # Update tool call with new chunks
                    if hasattr(tool_call, 'function'):
                        if hasattr(tool_call.function, 'name') and tool_call.function.name:
                            collected_tool_calls[choice.index][tool_id]['function']['name'] += tool_call.function.name

                        if hasattr(tool_call.function, 'arguments') and tool_call.function.arguments:
                            collected_tool_calls[choice.index][tool_id]['function']['arguments'] += (
                                tool_call.function.arguments
                            )

                    # Update ID if it was received later
                    if hasattr(tool_call, 'id') and tool_call.id:
                        collected_tool_calls[choice.index][tool_id]['id'] = tool_call.id

    finish_reasons = _stream_finish_reasons(collected_chunks, finish_reason_chunks)
    choices = []
    for index, finish_reason in finish_reasons.items():
        full_reply_content = ''.join(collected_messages.get(index, []))
        reasoning = ''.join(collected_reasoning.get(index, []))

        # Process tool_calls for this choice if any exists
        tool_calls_list = None
        if index in collected_tool_calls and collected_tool_calls[index]:
            tool_calls_list = list(collected_tool_calls[index].values())
            # Filter out any tool calls with None id (incomplete tool calls)
            tool_calls_list = [tc for tc in tool_calls_list if tc['id'] is not None]

        message_kwargs = {'role': 'assistant', 'content': full_reply_content}
        if index in collected_refusals:
            message_kwargs['refusal'] = ''.join(collected_refusals[index])

        if reasoning:
            message_kwargs['reasoning_content'] = reasoning

        if tool_calls_list:
            message_kwargs['tool_calls'] = tool_calls_list

        choice = _ProviderChoice(
            finish_reason=finish_reason,
            index=index,
            message=ChatCompletionMessage(**message_kwargs),
            logprobs=ChoiceLogprobs(**collected_logprobs[index]) if index in collected_logprobs else None,
        )
        choices.append(choice)

    # build the final completion object
    return ChatCompletion(
        id=collected_chunks[0].id,
        choices=choices,
        created=collected_chunks[0].created,
        model=collected_chunks[0].model,
        object='chat.completion',
        usage=usage if usage is not None else getattr(collected_chunks[-1], 'usage', None),
    ), ttft

import json
import math
import os
from collections import defaultdict
from copy import deepcopy
from typing import Any, Dict, List, Union

import aiohttp

from evalscope.perf.arguments import Arguments
from evalscope.perf.multi_turn_args import _sample_int_or_range
from evalscope.perf.plugin.api.default_api import DefaultApiPlugin, _parse_chat_delta
from evalscope.perf.plugin.datasets.utils import load_tokenizer, tokenize_chat_messages
from evalscope.perf.plugin.registry import register_api
from evalscope.perf.utils.benchmark_util import BenchmarkData
from evalscope.utils.io_utils import base64_to_PIL
from evalscope.utils.logger import get_logger

logger = get_logger()


@register_api(['openai', 'local_vllm', 'local'])
class OpenaiPlugin(DefaultApiPlugin):
    """Base of openai interface."""

    def __init__(self, param: Arguments, *, tokenizer: Any = None):
        """Initialize the OpenaiPlugin.

        Args:
            param (Arguments): Configuration object containing parameters
                such as the tokenizer path and model details. If a tokenizer
                path is provided, it is used to initialize the tokenizer.
            tokenizer: Optional tokenizer shared within a trace run.
        """
        super().__init__(param=param)
        if getattr(param, '_audio_transcription', False):
            from .openai_audio import OpenAIAudioRequest

            self._audio = OpenAIAudioRequest(param)
            self.tokenizer = self._audio.tokenizer
        else:
            self._audio = None
            self.tokenizer = tokenizer
            if tokenizer is None and param.tokenizer_path is not None:
                self.tokenizer = load_tokenizer(param.tokenizer_path)

    def build_request(self, messages: Union[List[Dict], str, List[int], Dict], param: Arguments = None) -> Dict:
        """Build the openai format request based on prompt, dataset

        Args:
            messages (List[Dict] | str | List[int] | Dict): The basic message to generator query.
                When param.tokenize_prompt is True, this may also be a list of token IDs
                (List[int]) produced by the random dataset plugin.
            param (QueryParameters): The query parameters.

        Raises:
            ValueError: If the messages cannot be tokenized on the --tokenize-prompt path.
            FileNotFoundError: If the `--query-template` file does not exist.
            json.JSONDecodeError: If `--query-template` is not valid JSON.

        Returns:
            Dict: The request body.
        """
        param = param or self.param
        audio = getattr(self, '_audio', None)
        if audio is not None:
            return audio.build_request(messages, param)

        # Failures below are configuration errors (unusable tokenizer, malformed
        # --query-template) that are identical for every request, so they are left
        # to propagate and abort the run instead of degrading into a None request.

        # --tokenize-prompt path: convert messages/text/token-IDs to a token-ID list
        # and send as a /v1/completions request with `prompt=[int, ...]`.
        if param.tokenize_prompt and not isinstance(messages, dict):
            token_ids = self._messages_to_token_ids(messages, param)
            query = {'prompt': token_ids}
            return self.__compose_query_from_parameter(query, param)

        if param.query_template is not None:
            if param.query_template.startswith('@'):
                file_path = param.query_template[1:]
                if os.path.exists(file_path):
                    with open(file_path, 'r', encoding='utf-8') as file:
                        query = json.load(file)
                else:
                    raise FileNotFoundError(f'{file_path}')
            else:
                query = json.loads(param.query_template)

            query = self._render_query_template(query, messages, param.model)
        elif isinstance(messages, dict):
            # A complete request body (e.g. a line_by_line JSON object). Honor the
            # user-provided fields and only fill in generation params that are
            # missing, so CLI-level defaults do not silently overwrite the body.
            return self.__compose_query_from_parameter(dict(messages), param, preserve_existing=True)
        elif isinstance(messages, str):
            query = {'prompt': messages}
        else:
            query = {'messages': messages}
        return self.__compose_query_from_parameter(query, param)

    async def process_request(
        self, client_session: aiohttp.ClientSession, url: str, headers: Dict, body: Dict
    ) -> BenchmarkData:
        """Route only on a plugin configured for multipart, keeping chat untouched."""
        audio = getattr(self, '_audio', None)
        if audio is not None:
            return await audio.process_request(client_session, url, headers, body)
        return await super().process_request(client_session, url, headers, body)

    def _render_query_template(
        self, query: Dict, messages: Union[List[Dict], str, List[int], Dict], model: str
    ) -> Dict:
        """Fill `%m` and `%p` in a `--query-template` body with the model name and the dataset prompt."""
        if model is not None:
            self.replace_values(query, model, '%p')  # `%m` only, before any dataset text is inserted

        history = [{'role': 'user', 'content': messages}] if isinstance(messages, str) else messages
        if not isinstance(history, list):
            history = []
        prompts = [m.get('content') for m in history if isinstance(m, dict) and m.get('role') == 'user']

        template_messages = query.pop('messages', None)
        fills_field = '%p' in json.dumps(query)
        if prompts:
            content = prompts[-1]
            if isinstance(content, list):
                content = '\n'.join(part['text'] for part in content if part.get('type') == 'text')
            self.replace_values(query, '%m', content)

        slots = [i for i, message in enumerate(template_messages or []) if '%p' in json.dumps(message.get('content'))]
        if slots and prompts:
            # The last `%p` message wraps every user turn; the messages around it are sent once, so
            # multi-turn and multi-message histories keep the same template on each request.
            slot = slots[-1]
            prefix = [self._fill_prompt(m, prompts[0]) for m in template_messages[:slot]]
            turns = [
                self._fill_prompt(template_messages[slot], m.get('content')) if m.get('role') == 'user' else m
                for m in history
            ]
            query['messages'] = prefix + turns + template_messages[slot + 1 :]
        elif template_messages is not None or not fills_field:
            # No `%p` to fill in the messages: send the dataset messages as they are.
            query['messages'] = messages
        return query

    def _fill_prompt(self, template_message: Dict, prompt: Union[str, List[Dict]]) -> Dict:
        """Return a copy of `template_message` with `%p` replaced by a text or multimodal prompt."""
        message = deepcopy(template_message)
        if isinstance(prompt, str):
            self.replace_values(message, '%m', prompt)
            return message

        content = message.get('content')
        if '%p' not in json.dumps(content):
            return message
        parts = [{'type': 'text', 'text': content}] if isinstance(content, str) else content
        filled = []
        for part in parts:
            if part.get('type') != 'text' or '%p' not in part['text']:
                filled.append(part)
                continue
            # Splice the dataset's content parts (text, images, ...) where `%p` stands.
            for index, text in enumerate(part['text'].split('%p')):
                if index:
                    filled.extend(prompt)
                if text:
                    filled.append({**part, 'text': text})
        message['content'] = filled
        return message

    def _messages_to_token_ids(self, messages: Union[List[Dict], str, List[int]], param: Arguments) -> List[int]:
        """Convert messages / plain text / existing token IDs to a flat token-ID list.

        This is used by the --tokenize-prompt path to produce a token-ID list that
        is sent directly as `prompt` in a /v1/completions request, bypassing any
        server-side re-tokenization.

        Args:
            messages: Chat message dicts, a plain-text string, or an already-computed
                      list of token IDs (e.g. from the random dataset plugin).
            param: Current arguments (used to access apply_chat_template setting).

        Returns:
            List[int]: Flat list of token IDs ready to be sent as `prompt`.
        """
        if self.tokenizer is None:
            raise ValueError('A tokenizer is required for --tokenize-prompt. Please specify --tokenizer-path.')
        # Already token IDs (random dataset fast path)
        if isinstance(messages, list) and messages and isinstance(messages[0], int):
            return messages
        # Chat messages -> apply chat template to obtain token IDs.
        if isinstance(messages, list) and messages and isinstance(messages[0], dict):
            return tokenize_chat_messages(self.tokenizer, messages)
        # Plain-text string
        if isinstance(messages, str):
            return self.tokenizer.encode(messages, add_special_tokens=False)
        # Fallback: empty list (should not happen in practice)
        logger.warning(f'_messages_to_token_ids: unexpected messages type {type(messages)}, returning []')
        return []

    def __compose_query_from_parameter(self, payload: Dict, param: Arguments, preserve_existing: bool = False):
        def _set(key: str, value: Any) -> None:
            if preserve_existing:
                payload.setdefault(key, value)
            else:
                payload[key] = value

        if param.model is not None:
            _set('model', param.model)
        if param.max_tokens is not None:
            _set('max_tokens', _sample_int_or_range(param.max_tokens))
        if param.min_tokens is not None:
            _set('min_tokens', param.min_tokens)
        if param.frequency_penalty is not None:
            _set('frequency_penalty', param.frequency_penalty)
        if param.repetition_penalty is not None:
            _set('repetition_penalty', param.repetition_penalty)
        if param.logprobs is not None:
            _set('logprobs', param.logprobs)
        if param.n_choices is not None:
            _set('n', param.n_choices)
        if param.seed is not None:
            _set('seed', param.seed)
        if param.stop is not None:
            _set('stop', param.stop)
        if param.stream is not None:
            _set('stream', param.stream)
        if param.stop_token_ids is not None:
            _set('stop_token_ids', param.stop_token_ids)
        if param.temperature is not None:
            _set('temperature', param.temperature)
        if param.top_p is not None:
            _set('top_p', param.top_p)
        if param.top_k is not None:
            _set('top_k', param.top_k)
        if param.extra_args is not None:
            if preserve_existing:
                for k, v in param.extra_args.items():
                    payload.setdefault(k, v)
            else:
                payload.update(param.extra_args)

        # extra_args can supply both stream and stream_options.
        if payload.get('stream') is True:
            payload.setdefault('stream_options', {'include_usage': True})
        else:
            payload.pop('stream_options', None)
        return payload

    def _parse_chat_responses(self, responses: List[Dict], request: str = None, **kwargs) -> tuple[int, int]:
        """Parser responses and return number of request and response tokens.
        Only one response for non-stream, multiple responses for stream.
        """

        if not responses:
            logger.error(
                'Received empty response list (responses=[])! '
                'This usually means the model service returned no data. '
                'Possible causes: (1) the service crashed or timed out, '
                '(2) the request was rejected (e.g. content filter / rate limit), '
                '(3) network error. '
                'Please check the model service logs and ensure it is running correctly.'
            )
            return 0, 0

        try:
            # when stream, the last response is the full usage
            # when non-stream, the last response is the first response
            last_response_js = responses[-1]
            usage = last_response_js.get('usage') if isinstance(last_response_js, dict) else None
            if isinstance(usage, dict) and ('prompt_tokens' in usage or 'completion_tokens' in usage):
                # Some OpenAI-compatible endpoints (e.g. Vertex AI's Gemini 2.5
                # reasoning mode) omit `completion_tokens` (or set it to null)
                # when `max_tokens` is reached with only reasoning tokens emitted.
                # Derive any missing count from `total_tokens` or
                # `completion_tokens_details.reasoning_tokens`, falling back to
                # content counting when a tokenizer is configured.
                input_tokens = usage.get('prompt_tokens')
                output_tokens = usage.get('completion_tokens')
                total_tokens = usage.get('total_tokens')

                def _is_non_negative_int(value: Any) -> bool:
                    return isinstance(value, int) and not isinstance(value, bool) and value >= 0

                if output_tokens is None:
                    if (
                        _is_non_negative_int(total_tokens)
                        and _is_non_negative_int(input_tokens)
                        and (total_tokens >= input_tokens)
                    ):
                        output_tokens = total_tokens - input_tokens
                    elif not self._has_visible_text(responses):
                        details = usage.get('completion_tokens_details')
                        reasoning_tokens = details.get('reasoning_tokens') if isinstance(details, dict) else None
                        if _is_non_negative_int(reasoning_tokens):
                            output_tokens = reasoning_tokens

                if input_tokens is None:
                    if (
                        _is_non_negative_int(total_tokens)
                        and _is_non_negative_int(output_tokens)
                        and (total_tokens >= output_tokens)
                    ):
                        input_tokens = total_tokens - output_tokens

                if input_tokens is None and self.tokenizer is not None and request is not None:
                    try:
                        input_tokens = self._count_input_tokens(request)
                    except Exception as e:
                        logger.warning(f'Failed to count input tokens from request for partial usage: {e}')

                if output_tokens is None and self.tokenizer is not None:
                    try:
                        delta_contents = self._collect_delta_contents(responses)
                        output_tokens = sum(
                            self._count_output_tokens(''.join(choice_contents))
                            for choice_contents in delta_contents.values()
                        )
                    except Exception as e:
                        logger.warning(f'Failed to count output tokens from content for partial usage: {e}')

                if input_tokens is None or output_tokens is None:
                    missing = [
                        name
                        for name, value in (('prompt_tokens', input_tokens), ('completion_tokens', output_tokens))
                        if value is None
                    ]
                    logger.warning(
                        f'Partial usage block is missing {", ".join(missing)} and could not be derived '
                        f'or counted; defaulting missing count(s) to 0 (TPOT/output throughput metrics '
                        f'may be omitted or understated). Configure --tokenizer-path to count tokens from content.'
                    )

                return input_tokens or 0, output_tokens or 0
        except Exception as e:
            logger.error(f'Failed to parse usage from response: {e}. Response: {responses}')
            return 0, 0

        # no usage information in the response, parse the response to get the tokens
        delta_contents = self._collect_delta_contents(responses)
        input_tokens, output_tokens = self.__calculate_tokens_from_content(request, delta_contents)
        return input_tokens, output_tokens

    def parse_responses(self, responses: List[Dict], request: str = None, **kwargs) -> tuple[int, int]:
        """Use reported transcription usage when there is no tokenizer to count text."""
        audio = getattr(self, '_audio', None)
        if audio is not None and not any(
            isinstance(response, dict) and 'choices' in response for response in responses
        ):
            return audio.parse_responses(responses, request=request, **kwargs)
        return self._parse_chat_responses(responses, request=request, **kwargs)

    @staticmethod
    def _has_visible_text(responses: List[Dict]) -> bool:
        """Return True if any response choice carries visible non-reasoning text."""
        for response in responses:
            if not isinstance(response, dict):
                continue
            choices = response.get('choices')
            if not isinstance(choices, list):
                continue
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                if isinstance(choice.get('text'), str) and choice['text']:
                    return True
                for key in ('delta', 'message'):
                    payload = choice.get(key)
                    if isinstance(payload, dict) and isinstance(payload.get('content'), str) and payload['content']:
                        return True
        return False

    def _collect_delta_contents(self, responses: List[Dict]) -> Dict[int, List[str]]:
        delta_contents = defaultdict(list)
        for response in responses:
            if 'object' in response:
                self.__process_response_object(response, delta_contents)
            else:
                self.__process_no_object(response, delta_contents)
        return delta_contents

    def __process_response_object(self, response, delta_contents):
        if not response.get('choices'):
            return
        if response['object'] == 'chat.completion':
            for choice in response['choices']:
                # Reasoning is generated text too (it already counts for TTFT/ITL).
                delta_contents[choice['index']] = [_parse_chat_delta(choice['message'])[0]]
        elif response['object'] == 'text_completion':
            for choice in response['choices']:
                if 'text' in choice and 'index' in choice:
                    delta_contents[choice['index']].append(choice.get('text') or '')
        elif response['object'] == 'chat.completion.chunk':
            for choice in response['choices']:
                if 'delta' in choice and 'index' in choice:
                    delta_contents[choice['index']].append(_parse_chat_delta(choice['delta'])[0])

    def __process_no_object(self, response, delta_contents):
        #  assume the response is a single choice
        if not response.get('choices'):
            return
        for choice in response['choices']:
            if 'delta' in choice:
                delta_contents[choice['index']].append(_parse_chat_delta(choice['delta'])[0])
            else:
                delta_contents[choice['index']] = [_parse_chat_delta(choice['message'])[0]]

    def __calculate_tokens_from_content(self, request, content):
        input_tokens = output_tokens = 0
        if self.tokenizer is not None:
            # Calculate input tokens
            input_tokens += self._count_input_tokens(request)
            for idx, choice_contents in content.items():
                full_response_content = ''.join(choice_contents)
                # Calculate output tokens
                output_tokens += self._count_output_tokens(full_response_content)
        else:
            raise ValueError(
                'Error: Unable to retrieve usage information\n\n'
                'This error occurs when:\n'
                '1. The API response does not contain usage data, AND\n'
                '2. No tokenizer has been specified or found.\n\n'
                'To resolve this issue, do ONE of the following:\n'
                "a) Ensure that the API you're using supports and returns usage information, OR\n"
                'b) Specify a tokenizer using the `--tokenizer-path` parameter.\n\n'
                'If you continue to experience issues, '
                'please open an issue on our GitHub repository https://github.com/modelscope/evalscope .'
            )
        return input_tokens, output_tokens

    def _count_input_tokens(self, request_str: str) -> int:
        """Count the number of input tokens in the request.

        This method handles different types of requests and calculates tokens for:
        - Text content in messages or prompts
        - Images in multimodal messages (converted to patch tokens)
        - Token-ID lists sent directly via --tokenize-prompt

        Args:
            request_str (str): The request json str containing either 'messages' for chat
                          completion or 'prompt' for text completion (or token-ID list).

        Returns:
            int: The total number of input tokens including text and image tokens.
        """
        input_tokens = 0
        request = json.loads(request_str)
        if 'messages' in request:
            input_content = tokenize_chat_messages(self.tokenizer, request['messages'])
            input_tokens += len(input_content)
            # handle image tokens if any
            for message in request['messages']:
                content = message.get('content', '')
                if isinstance(content, str):
                    continue
                for cont in content:
                    if cont['type'] == 'image_url':
                        try:
                            # assuming image_url is base64 string
                            image_base64 = cont['image_url']['url']
                            image = base64_to_PIL(image_base64)
                            # Use math.ceil for more accurate token count when image dimensions
                            # aren't perfectly divisible by patch size
                            n_patches = math.ceil(image.height / self.param.image_patch_size) * math.ceil(
                                image.width / self.param.image_patch_size
                            )
                            input_tokens += n_patches
                        except Exception as e:
                            logger.warning(f'Failed to process image for token counting: {e}')
                            # Continue processing other content without failing
        elif 'prompt' in request:
            prompt = request['prompt']
            # Fast path: token-ID list sent via --tokenize-prompt
            if isinstance(prompt, list):
                input_tokens += len(prompt)
            else:
                input_tokens += len(self.tokenizer.encode(prompt, add_special_tokens=False))
        return input_tokens

    def _count_output_tokens(self, response: str) -> int:
        """Count the number of output tokens in the response. Only string response is supported.

        Args:
            response (str): The API response text.

        Returns:
            int: The number of output tokens.
        """
        return len(self.tokenizer.encode(response, add_special_tokens=False))

import json
import math
import os
from collections import defaultdict
from typing import Any, Dict, List, Union

from evalscope.perf.arguments import Arguments
from evalscope.perf.multi_turn_args import _sample_int_or_range
from evalscope.perf.plugin.api.default_api import DefaultApiPlugin, _parse_chat_delta
from evalscope.perf.plugin.datasets.utils import load_tokenizer, tokenize_chat_messages
from evalscope.perf.plugin.registry import register_api
from evalscope.utils.io_utils import base64_to_PIL
from evalscope.utils.logger import get_logger

logger = get_logger()


@register_api(['openai', 'local_vllm', 'local'])
class OpenaiPlugin(DefaultApiPlugin):
    """Base of openai interface."""

    def __init__(self, param: Arguments):
        """Initialize the OpenaiPlugin.

        Args:
            param (Arguments): Configuration object containing parameters
                such as the tokenizer path and model details. If a tokenizer
                path is provided, it is used to initialize the tokenizer.
        """
        super().__init__(param=param)
        if param.tokenizer_path is not None:
            self.tokenizer = load_tokenizer(param.tokenizer_path)
        else:
            self.tokenizer = None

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

            query['messages'] = self._render_template_messages(query.get('messages'), messages)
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

    @staticmethod
    def _render_template_messages(
        template_messages: Any, messages: Union[List[Dict], str, List[int], Dict]
    ) -> Union[List[Dict], str, List[int], Dict]:
        # A single text user message supplies the prompt without discarding conversation history.
        if not isinstance(template_messages, list) or not isinstance(messages, list) or len(messages) != 1:
            return messages
        user_message = messages[0]
        if not isinstance(user_message, dict) or user_message.get('role') != 'user':
            return messages
        prompt = user_message.get('content')
        if not isinstance(prompt, str):
            return messages

        substituted = False
        for message in template_messages:
            content = message.get('content') if isinstance(message, dict) else None
            if isinstance(content, str) and '%p' in content:
                message['content'] = content.replace('%p', prompt)
                substituted = True
        return template_messages if substituted else messages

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
        if payload.get('stream') is True:
            if not preserve_existing or 'stream_options' not in payload:
                payload['stream_options'] = {'include_usage': True}
        else:
            payload.pop('stream_options', None)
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
        return payload

    def parse_responses(self, responses: List[Dict], request: str = None, **kwargs) -> tuple[int, int]:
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
                # Use .get() with safe defaults so a missing or null
                # `completion_tokens` does not erase a valid `prompt_tokens`,
                # and vice versa. Some OpenAI-compatible endpoints (e.g.
                # Vertex AI's Gemini 2.5 reasoning mode) omit
                # `completion_tokens` from the usage block when `max_tokens`
                # is reached with only reasoning tokens emitted and no
                # surface text. Bracket access used to raise KeyError, which
                # the broad except caught and turned into (0, 0), silently
                # discarding the valid `prompt_tokens`.
                input_tokens = usage.get('prompt_tokens') or 0
                output_tokens = usage.get('completion_tokens') or 0
                return input_tokens, output_tokens
        except Exception as e:
            logger.error(f'Failed to parse usage from response: {e}. Response: {responses}')
            return 0, 0

        # no usage information in the response, parse the response to get the tokens
        delta_contents = defaultdict(list)
        for response in responses:
            if 'object' in response:
                self.__process_response_object(response, delta_contents)
            else:
                self.__process_no_object(response, delta_contents)

        input_tokens, output_tokens = self.__calculate_tokens_from_content(request, delta_contents)
        return input_tokens, output_tokens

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

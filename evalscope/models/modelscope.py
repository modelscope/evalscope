from __future__ import annotations

import copy
import functools
import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from logging import getLogger
from queue import Empty, Queue
from threading import Lock, Thread
from typing import Any, Dict, List, Literal, Optional, Protocol, Union, cast

import torch  # type: ignore
from modelscope import AutoModelForCausalLM, AutoTokenizer
from typing_extensions import override

from evalscope.api.messages import (
    ChatMessage,
    ChatMessageAssistant,
    ContentAudio,
    ContentImage,
    ContentText,
    ContentVideo,
)
from evalscope.api.messages.perf_metrics import PerformanceMetrics
from evalscope.api.model import (
    ChatCompletionChoice,
    GenerateConfig,
    Logprob,
    Logprobs,
    ModelAPI,
    ModelOutput,
    ModelUsage,
    TopLogprob,
)
from evalscope.api.tool import ToolChoice, ToolInfo
from evalscope.models.utils.openai import openai_chat_tools
from evalscope.models.utils.tool_call_text import parse_tool_calls_from_text
from evalscope.utils.model_utils import get_device

logger = getLogger()


class ModelScopeAPI(ModelAPI):
    def __init__(
        self,
        model_name: str,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        config: GenerateConfig = GenerateConfig(),
        **model_args: Any,
    ):
        super().__init__(
            model_name=model_name,
            base_url=base_url,
            api_key=api_key,
            config=config,
        )

        # collect known model_args (then delete them so we can pass the rest on)
        def collect_model_arg(name: str) -> Optional[Any]:
            nonlocal model_args
            value = model_args.get(name, None)
            if value is not None:
                model_args.pop(name)
            return value

        model_path = collect_model_arg('model_path')
        device_map = collect_model_arg('device_map')
        torch_dtype = collect_model_arg('precision')
        tokenizer_path = collect_model_arg('tokenizer_path')
        self.chat_template = collect_model_arg('chat_template')
        self.tokenizer_call_args = collect_model_arg('tokenizer_call_args')
        self.enable_thinking = collect_model_arg('enable_thinking')
        if self.tokenizer_call_args is None:
            self.tokenizer_call_args = {}

        # device
        self.device = device_map or get_device()

        # torch dtype
        DTYPE_MAP = {
            'float16': torch.float16,
            'torch.float16': torch.float16,
            'bfloat16': torch.bfloat16,
            'torch.bfloat16': torch.bfloat16,
            'half': torch.half,
            'torch.half': torch.half,
            'float32': torch.float32,
            'torch.float32': torch.float32,
            'float64': torch.float64,
            'torch.float64': torch.float64,
            'auto': 'auto',
        }

        if isinstance(torch_dtype, str) and torch_dtype != 'auto':
            torch_dtype = DTYPE_MAP.get(torch_dtype, torch.float32)
        self.torch_dtype = torch_dtype

        # model
        model_name_or_path = model_path or model_name
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            device_map=self.device,
            token=self.api_key,
            torch_dtype=self.torch_dtype,
            trust_remote_code=True,
            **model_args,
        )

        # tokenizer
        tokenizer_name_or_path = tokenizer_path or model_name_or_path
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name_or_path, trust_remote_code=True)
        # LLMs generally don't have a pad token and we need one for batching
        if self.tokenizer.pad_token is None:
            if self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                # add a pad token
                self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        # set padding side to left for LLMs
        self.tokenizer.padding_side = 'left'
        # set chat template if provided
        if self.chat_template:
            self.tokenizer.chat_template = self.chat_template
            logger.info(f'Using custom chat template: {self.chat_template}')

    def generate(
        self,
        input: List[ChatMessage],
        tools: List[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:

        # create chat
        chat = self.ms_chat(input, tools, extra_body=config.extra_body)
        chat = self._strip_duplicate_prefix(chat)

        assert isinstance(self.tokenizer_call_args, dict)
        # prepare tokenizer
        tokenizer = functools.partial(
            self.tokenizer,
            return_tensors='pt',
            padding=True,
            **self.tokenizer_call_args,
        )

        # prepare generator
        kwargs: Dict[str, Any] = {}
        if config.do_sample is not None:
            kwargs['do_sample'] = config.do_sample
        if config.n is not None:
            if config.n > 1:
                assert config.do_sample, 'n > 1 requires do_sample=True in GenerateConfig'
            kwargs['num_return_sequences'] = config.n
        if config.max_tokens is not None:
            kwargs['max_new_tokens'] = config.max_tokens
        if config.temperature == 0 and not config.do_sample:
            # Temperature 0 means greedy decoding, as with API models. Transformers rejects it when the
            # model's own generation config samples, as for Qwen and Llama instruct models.
            kwargs['do_sample'] = False
        elif config.temperature is not None:
            kwargs['temperature'] = config.temperature
        if config.top_p is not None:
            kwargs['top_p'] = config.top_p
        if config.top_k is not None:
            kwargs['top_k'] = config.top_k
        if config.repetition_penalty is not None:
            kwargs['repetition_penalty'] = config.repetition_penalty
        if config.logprobs is not None:
            kwargs['output_logits'] = config.logprobs
        if 'return_dict_in_generate' in kwargs:
            assert kwargs['return_dict_in_generate']
        stop_criterion = None
        if config.stop_seqs is not None:
            from transformers.generation import StopStringCriteria  # type: ignore

            stop_criterion = StopStringCriteria(self.tokenizer, config.stop_seqs)
            kwargs['stopping_criteria'] = [stop_criterion]

        # Handle extra_body parameters
        if config.extra_body:
            # Pass through other extra_body parameters to generator if they're valid
            for key, value in config.extra_body.items():
                if key not in ['enable_thinking'] and key not in kwargs:
                    kwargs[key] = value

        kwargs['return_dict_in_generate'] = True
        generation_config = kwargs.get('generation_config')
        if generation_config is None:
            generation_config = getattr(self.model, 'generation_config', None)
        eos_token_id = kwargs.get('eos_token_id', getattr(generation_config, 'eos_token_id', None))

        text_stop = None
        num_beams = kwargs.get('num_beams', getattr(generation_config, 'num_beams', 1))
        if stop_criterion is not None and num_beams in (None, 1):
            # Greedy decoding and sampling keep each row in place. Beam search reorders rows.
            text_stop = _TextStopTracker(stop_criterion)
            kwargs['stopping_criteria'] = [text_stop]
        generator = functools.partial(self.model.generate, **kwargs)

        # prepare decoder
        decoder = functools.partial(
            self.tokenizer.batch_decode,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        # generate
        responses = batched_generate(
            GenerateInput(
                input=chat,
                device=self.model.device,
                tokenizer=tokenizer,
                generator=generator,
                eos_token_id=eos_token_id,
                text_stop=text_stop,
                decoder=decoder,
                batch_size=config.batch_size or self.max_connections(),
                config=config,
            )
        )

        choices: List[ChatCompletionChoice] = []
        for response in responses:
            # gather logprobs
            final_logprobs = None
            if config.logprobs:
                final_logprobs = extract_logprobs(
                    response=response,
                    top=config.top_logprobs,
                    tokenizer=self.tokenizer,
                )

            # construct choice
            output = truncate_at_stop_seqs(response.output, config.stop_seqs)
            content, tool_calls = parse_tool_calls_from_text(output, tools)
            # A parsed call is what a tool-calling benchmark reads as the model's
            # choice. The local path only reports stop/max_tokens, so mirror the
            # hosted providers and report tool_calls when a call was parsed.
            stop_reason = 'tool_calls' if tool_calls else response.stop_reason
            choice = ChatCompletionChoice(
                message=ChatMessageAssistant(
                    content=content, tool_calls=tool_calls, model=self.model_name, source='generate'
                ),
                logprobs=(Logprobs(content=final_logprobs) if final_logprobs is not None else None),
                stop_reason=stop_reason,
            )
            choices.append(choice)

        # Aggregate usage over all returned choices: with n > 1 the loop above
        # leaves `response` bound to the last choice only, undercounting tokens.
        input_tokens = sum(r.input_tokens for r in responses)
        output_tokens = sum(r.output_tokens for r in responses)
        total_time = max(r.time for r in responses)

        # return output
        output = ModelOutput(
            model=self.model_name,
            choices=choices,
            usage=ModelUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
            ),
            time=total_time,
        )
        # Populate PerformanceMetrics from the already-available fields.
        # Local models do not produce TTFT (no streaming chunks), so ttft stays None.
        output.message.perf_metrics = PerformanceMetrics(
            latency=total_time,
            ttft=None,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        return output

    @override
    def max_tokens(self) -> Optional[int]:
        """Default is 2048, bump it up to a value suitable for evals."""
        return 2048

    def max_connections(self) -> int:
        """Effectively the batch size."""
        return 8

    def _strip_duplicate_prefix(self, chat: str) -> str:
        """Drop special tokens, such as BOS, that the rendered chat starts with and the tokenizer prepends again."""
        if 'add_special_tokens' in self.tokenizer_call_args or self.tokenizer.chat_template is None:
            return chat
        with_special = self.tokenizer(chat)['input_ids']
        without_special = self.tokenizer(chat, add_special_tokens=False)['input_ids']
        added = len(with_special) - len(without_special)
        prepended = next(
            (k for k in range(1, added + 1) if with_special[k : k + len(without_special)] == without_special), 0
        )
        prefix = with_special[:prepended]
        if not prefix or without_special[:prepended] != prefix:
            return chat
        prefix_text = self.tokenizer.decode(prefix)
        if not chat.startswith(prefix_text):
            return chat
        stripped = chat[len(prefix_text) :]
        if self.tokenizer(stripped)['input_ids'] != (
            prefix + without_special[prepended:] + with_special[prepended + len(without_special) :]
        ):
            return chat
        return stripped

    def ms_chat(
        self, messages: List[ChatMessage], tools: List[ToolInfo], *, extra_body: Optional[Dict[str, Any]] = None
    ) -> str:
        # convert to ms format
        tools_list = []
        ms_messages = copy.deepcopy(messages)
        if len(tools) > 0:
            # Chat templates expect tools in the OpenAI format that serving engines pass them,
            # {'type': 'function', 'function': {...}}. Some read `tool.function` and fail without it.
            tools_list = openai_chat_tools(tools)

        ms_messages = message_content_to_string(ms_messages)
        # apply chat template
        if self.tokenizer.chat_template is not None:
            template_kwargs = {
                'add_generation_prompt': True,
                'tokenize': False,
            }
            if len(tools_list) > 0:
                template_kwargs['tools'] = tools_list
            enable_thinking = (extra_body or {}).get('enable_thinking', self.enable_thinking)
            if enable_thinking is not None:
                template_kwargs['enable_thinking'] = enable_thinking

            # Chat templates take messages as plain dicts; transformers>=5.23 calls `.items()` on each one.
            chat = self.tokenizer.apply_chat_template(
                [message.model_dump() for message in ms_messages],
                **template_kwargs,
            )
        else:
            chat = ''
            for message in ms_messages:
                chat += f'{message.role}: {message.content}\n'
        # return
        return cast(str, chat)


def truncate_at_stop_seqs(text: str, stop_seqs: Optional[List[str]]) -> str:
    """Cut a completion at its first stop sequence.

    StopStringCriteria ends generation on the token that completes a stop sequence, so the decoded text still
    contains the stop sequence and any characters of that token after it. API servers return the text before it.
    """
    positions = [text.find(stop) for stop in stop_seqs or [] if stop]
    positions = [position for position in positions if position != -1]
    return text[: min(positions)] if positions else text


def message_content_to_string(messages: List[ChatMessage]) -> List[ChatMessage]:
    """Convert list of content in `ChatMessageAssistant`, `ChatMessageUser` or `ChatMessageSystem` to a string."""
    for message in messages:
        if isinstance(message.content, list):
            is_multimodal = any(
                isinstance(item, (ContentAudio, ContentImage, ContentVideo)) for item in message.content
            )
            if is_multimodal:
                raise NotImplementedError(
                    'Transformer model does not support multimodal content, please provide text inputs only.'
                )
            message.content = message.text
    return messages


# return value from generate as a result of specifying return_dict_in_generate
class ModelGenerateOutput:
    sequences: torch.Tensor
    logits: tuple[torch.Tensor]


class Tokenizer(Protocol):
    def __call__(self, input: List[str]) -> Dict[Literal['input_ids', 'attention_mask'], torch.Tensor]: ...


class Generator(Protocol):
    def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor: ...


class Decoder(Protocol):
    def __call__(self, sequences: torch.Tensor) -> list[str]: ...


class _TextStopTracker:
    """Record the first text stop in each generated row before padding is added."""

    def __init__(self, criterion: Callable[..., torch.Tensor]) -> None:
        self.criterion = criterion
        self.positions: Optional[torch.Tensor] = None

    def __call__(self, input_ids: torch.Tensor, scores: Any, **kwargs: Any) -> torch.Tensor:
        stopped = self.criterion(input_ids, scores, **kwargs)
        if self.positions is None:
            self.positions = torch.zeros_like(stopped, dtype=torch.long)
        self.positions = torch.where(stopped & self.positions.eq(0), input_ids.size(1), self.positions)
        return stopped


@dataclass
class GenerateInput:
    eos_token_id: Optional[Union[int, List[int]]] = field(default=None, kw_only=True)
    text_stop: Optional[_TextStopTracker] = field(default=None, kw_only=True)
    input: str
    device: str
    tokenizer: functools.partial[Dict[Literal['input_ids', 'attention_mask'], torch.Tensor]]
    generator: functools.partial[ModelGenerateOutput]
    decoder: Decoder
    batch_size: int
    config: GenerateConfig

    def can_batch_with(self, other: GenerateInput) -> bool:
        try:
            return (
                self.generator.func == other.generator.func
                and self.tokenizer.func is other.tokenizer.func
                and self.device == other.device
                and self.batch_size == other.batch_size
                and self.tokenizer.keywords == other.tokenizer.keywords
                and self.config == other.config
            )
        except (TypeError, ValueError, RuntimeError):
            # Extra generation options can contain tensors or other objects without boolean equality.
            return False


@dataclass
class GenerateOutput:
    output: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    logprobs: Optional[torch.Tensor]
    time: float
    stop_reason: Optional[str] = None
    token_ids: Optional[torch.Tensor] = None


@dataclass
class _QueueItem:
    input: GenerateInput
    future: Future[List[GenerateOutput]]


batch_thread: Optional[Thread] = None
batch_thread_lock = Lock()
batch_queue: 'Queue[_QueueItem]' = Queue()


def batched_generate(input: GenerateInput) -> List[GenerateOutput]:
    global batch_thread
    with batch_thread_lock:
        if batch_thread is None:
            worker = Thread(target=process_batches, args=(batch_queue,), daemon=True)
            worker.start()
            batch_thread = worker

    future = Future[List[GenerateOutput]]()
    batch_queue.put(_QueueItem(input=input, future=future))
    return future.result()


def process_batches(queue: Queue[_QueueItem]) -> None:
    pending: Optional[_QueueItem] = None
    while True:
        first = pending if pending is not None else queue.get()
        pending = None
        items = [first]
        while len(items) < first.input.batch_size:
            try:
                item = queue.get(timeout=2)
            except Empty:
                break
            if not first.input.can_batch_with(item.input):
                # The next request must start its own batch. Keep queue order.
                pending = item
                break
            items.append(item)

        try:
            # capture the generator and decoder functions
            start_time = time.monotonic()
            first_input = first.input
            device = first_input.device
            tokenizer = first_input.tokenizer
            generator = first_input.generator
            decoder = first_input.decoder
            max_new_tokens = generator.keywords.get('max_new_tokens', None)
            # In case some callers use max_length, honor it as a fallback:
            max_length = generator.keywords.get('max_length', None)

            # tokenize and move to device
            tokenized_inputs = tokenizer([item.input.input for item in items])
            input_ids = tokenized_inputs['input_ids']
            attention_mask = tokenized_inputs['attention_mask']
            prompt_token_counts = attention_mask.sum(dim=-1).tolist()
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            # generate
            with torch.inference_mode():
                generation_outputs = cast(
                    ModelGenerateOutput,
                    generator(input_ids=input_ids, attention_mask=attention_mask),
                )
                generate_ids = generation_outputs.sequences
                logits = generation_outputs.logits

            # Checkpoints can set num_return_sequences through the generation config.
            prompt_count = input_ids.size(0)
            num_return_sequences, remainder = divmod(generate_ids.size(0), prompt_count)
            if not num_return_sequences or remainder:
                raise ValueError(
                    f'Expected an equal number of completions for each of {prompt_count} prompts, '
                    f'but the checkpoint returned {generate_ids.size(0)} sequences.'
                )

            # get logprobs from logits
            logprobs = None
            if logits is not None:
                stacked_logits = torch.stack(logits).transpose(0, 1)
                logprobs = torch.nn.functional.log_softmax(stacked_logits, dim=-1)

            # decode
            prompt_width = input_ids.size(dim=1)
            generated_tokens = generate_ids[:, prompt_width:]
            text_stop = first_input.text_stop
            output_lengths = _generated_sequence_lengths(
                generated_tokens, first_input.eos_token_id, text_stop.positions if text_stop else None, prompt_width
            )
            if logprobs is not None:
                assert logprobs.shape[1] == generated_tokens.shape[1]
            outputs = decoder(sequences=generated_tokens)

            # call back futures
            total_time = time.monotonic() - start_time
            for input_index, item in enumerate(items):
                choices: List[GenerateOutput] = []
                # handle input
                future = item.future
                input_tokens = input_ids[input_index].shape[-1]
                # handle choices
                for choice_index in range(num_return_sequences):
                    output_index = input_index * num_return_sequences + choice_index
                    # handle out of
                    output = outputs[output_index]
                    output_tokens = output_lengths[output_index]
                    logprobs_tensor = logprobs[output_index, :output_tokens] if logprobs is not None else None

                    # Determine stop reason:
                    # 1) If the configured token limit was reached, treat as max_tokens.
                    #    - Prefer max_new_tokens; fallback to max_length when provided.
                    reached_max_tokens = False
                    if max_new_tokens is not None:
                        reached_max_tokens = output_tokens >= max_new_tokens
                    elif max_length is not None:
                        # max_length is total tokens (input + output)
                        reached_max_tokens = (input_tokens + output_tokens) >= max_length

                    if reached_max_tokens:
                        finish_reason = 'max_tokens'
                    else:
                        finish_reason = 'stop'  # covers EOS or stop string criteria

                    # Report the unpadded prompt length independently of the stopping limit.
                    prompt_tokens = prompt_token_counts[input_index]
                    choices.append(
                        GenerateOutput(
                            output=output,
                            input_tokens=prompt_tokens,
                            output_tokens=output_tokens,
                            total_tokens=prompt_tokens + output_tokens,
                            logprobs=logprobs_tensor,
                            time=total_time,
                            stop_reason=finish_reason,
                            token_ids=generated_tokens[output_index, :output_tokens]
                            if logprobs_tensor is not None
                            else None,
                        )
                    )

                future.set_result(choices)

        except Exception as ex:
            for item in items:
                if not item.future.done():
                    item.future.set_exception(ex)


def _generated_sequence_lengths(
    generated_tokens: torch.Tensor,
    eos_token_id: Optional[Union[int, List[int]]],
    text_stop_positions: Optional[torch.Tensor],
    prompt_width: int,
) -> List[int]:
    """Count actual tokens, including an emitted EOS or the token that matched a stop string."""
    width = generated_tokens.size(1)
    lengths = generated_tokens.new_full((generated_tokens.size(0),), width)
    if width and eos_token_id is not None:
        eos = torch.as_tensor(eos_token_id, device=generated_tokens.device).reshape(-1)
        final_tokens = generated_tokens.unsqueeze(-1).eq(eos).any(dim=-1)
        first_eos = final_tokens.to(torch.int32).argmax(dim=1) + 1
        lengths = torch.where(final_tokens.any(dim=1), first_eos, lengths)
    if text_stop_positions is not None:
        text_lengths = text_stop_positions - prompt_width
        lengths = torch.where(text_lengths > 0, torch.minimum(text_lengths, lengths), lengths)
    return lengths.tolist()


def extract_logprobs(
    response: GenerateOutput,
    top: Optional[int],
    tokenizer,
) -> List[Logprob]:
    assert response.logprobs is not None and response.token_ids is not None
    k = top if top is not None else 1
    topk_values, topk_inds = response.logprobs.topk(k=k, dim=-1)
    final_logprobs = []
    for token_id, logprobs, toks, vals in zip(response.token_ids, response.logprobs, topk_inds, topk_values):
        sampled_id = token_id.item()
        sampled_token = tokenizer.convert_ids_to_tokens(sampled_id)
        top_logprobs: List[TopLogprob] = []
        for tok, val in zip(toks, vals):
            # TODO: you get byte artifacts converting single ids to tokens like this...
            # but `tokenizer.decode` strips spaces. There must be a better way to do this.
            token_str = tokenizer.convert_ids_to_tokens(tok.item())
            top_logprobs.append(
                TopLogprob(
                    token=token_str,
                    logprob=val,
                    bytes=list(map(ord, token_str)),
                )
            )
        final_logprobs.append(
            Logprob(
                token=sampled_token,
                logprob=logprobs[sampled_id].item(),
                bytes=list(map(ord, sampled_token)),
                top_logprobs=top_logprobs,
            )
        )
    return final_logprobs

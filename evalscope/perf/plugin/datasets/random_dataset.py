import math
import multiprocessing
import os
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing.context import BaseContext
from threading import Event
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np

from evalscope.perf.arguments import Arguments
from evalscope.perf.plugin.datasets.base import DatasetPluginBase
from evalscope.perf.plugin.datasets.utils import gen_prompt_decode_to_target_len, load_tokenizer, tokenize_chat_messages
from evalscope.perf.plugin.registry import register_dataset
from evalscope.utils import get_logger
from evalscope.utils.tqdm_utils import TqdmLogging as tqdm

logger = get_logger()

_RANDOM_GENERATION_WORKER_STATE: Optional['_RandomGenerationWorkerState'] = None
_MIN_AUTO_PARALLEL_PROMPT_LENGTH = 8192
_MIN_AUTO_PARALLEL_TOKEN_WORK = 4 * 1024 * 1024


@dataclass
class _RandomGenerationWorkerState:
    """Process-local state initialized once per random generation worker."""

    tokenizer: Optional[Any]
    tokenize_prompt: bool
    apply_chat_template: bool
    prefix_pool: List[List[int]]
    allowed_tokens: np.ndarray


def _get_random_generation_context() -> BaseContext:
    """Return the spawn context used for random request generation workers."""
    return multiprocessing.get_context('spawn')


def _init_random_generation_worker(
    tokenizer_path: str,
    tokenize_prompt: bool,
    apply_chat_template: bool,
    prefix_pool: List[List[int]],
    allowed_tokens: np.ndarray,
) -> None:
    """Initialize per-process state for random request generation."""
    global _RANDOM_GENERATION_WORKER_STATE
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    tokenizer = None if tokenize_prompt else load_tokenizer(tokenizer_path)
    _RANDOM_GENERATION_WORKER_STATE = _RandomGenerationWorkerState(
        tokenizer=tokenizer,
        tokenize_prompt=tokenize_prompt,
        apply_chat_template=apply_chat_template,
        prefix_pool=prefix_pool,
        allowed_tokens=np.asarray(allowed_tokens),
    )


def _assemble_token_sequence(
    allowed_tokens: np.ndarray,
    prefix_pool: List[List[int]],
    offset: int,
    index: int,
    input_len: int,
) -> List[int]:
    """Build a prompt using the prefix selected by its stable request index."""
    prefix_ids = prefix_pool[index % len(prefix_pool)]
    inner_seq = allowed_tokens[(offset + index + np.arange(input_len)) % len(allowed_tokens)].tolist()
    return prefix_ids + inner_seq


def _build_one_random_message(
    tokenizer: Optional[Any],
    allowed_tokens: np.ndarray,
    prefix_pool: List[List[int]],
    tokenize_prompt: bool,
    apply_chat_template: bool,
    input_len: int,
    offset: int,
    index: int,
    seed: Optional[int] = None,
) -> Tuple[Union[List[Dict], List[int], str], int]:
    """Build one random message (shared by serial and worker paths).

    This is a pure function that does not depend on instance or global state
    so that both the in-process serial path and spawned worker processes can
    call it without code duplication.
    """
    token_sequence = _assemble_token_sequence(allowed_tokens, prefix_pool, offset, index, input_len)

    if tokenize_prompt:
        return token_sequence, 0

    target_token_len = len(prefix_pool[0]) + int(input_len)

    rng = np.random.RandomState(seed) if seed is not None else None
    prompt, _, token_mismatch = gen_prompt_decode_to_target_len(
        tokenizer=tokenizer,
        token_sequence=token_sequence,
        target_token_len=target_token_len,
        add_special_tokens=False,
        allowed_tokens=allowed_tokens,
        rng=rng,
    )

    if apply_chat_template:
        return [{'role': 'user', 'content': prompt}], token_mismatch
    return prompt, token_mismatch


def _build_random_message_worker(
    task: Tuple[int, int, int, Optional[int]],
) -> Tuple[int, Union[List[Dict], List[int], str], int]:
    """Worker entry point: unpack task tuple and delegate to shared builder."""
    if _RANDOM_GENERATION_WORKER_STATE is None:
        raise RuntimeError('Random request generation worker state is not initialized.')

    index, input_len, offset, seed = task
    state = _RANDOM_GENERATION_WORKER_STATE
    if seed is None and not state.tokenize_prompt:
        raise ValueError('Parallel random request generation requires a per-item seed.')
    message, token_mismatch = _build_one_random_message(
        tokenizer=state.tokenizer,
        allowed_tokens=state.allowed_tokens,
        prefix_pool=state.prefix_pool,
        tokenize_prompt=state.tokenize_prompt,
        apply_chat_template=state.apply_chat_template,
        input_len=input_len,
        offset=offset,
        index=index,
        seed=seed,
    )
    return index, message, token_mismatch


@register_dataset('random')
class RandomDatasetPlugin(DatasetPluginBase):
    """Read dataset and return prompt."""

    supports_prompt_length_control = True

    def __init__(self, query_parameters: Arguments) -> None:
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
        assert query_parameters.tokenizer_path, (
            'Tokenizer path is required for random data generation, please provide it with `--tokenizer-path`.'
        )  # noqa: E501
        super().__init__(query_parameters)

        assert self.tokenizer is not None, 'Tokenizer should be initialized for random data generation.'  # noqa: E501
        self.prefix_length = self.query_parameters.prefix_length
        # Include warmup_count so the generator produces enough unique items
        # to cover both warmup and benchmark requests without cycling reuse.
        self.number = self.query_parameters.total_count

        # Filter out special tokens and byte-fallback tokens from vocabulary.
        # Byte-fallback tokens (e.g. <0xE4>) are NOT in all_special_ids but decode to
        # raw bytes that produce Mojibake when decoded as Latin-1 and re-encoded by the
        # server tokenizer, causing 3-5x token count inflation for CJK/multi-byte content.
        full_vocab_size = len(self.tokenizer)
        prohibited_tokens = set(self.tokenizer.all_special_ids)
        prohibited_tokens.update(self._get_byte_fallback_token_ids())
        all_tokens = np.arange(full_vocab_size)
        self.allowed_tokens = np.array(list(set(all_tokens) - prohibited_tokens))

        # Preserve the legacy first-prefix draw, including its RNG consumption.
        self.prefix_pool = self._create_prefix_pool()

        logger.info(
            f'Using {len(self.allowed_tokens)} allowed tokens out of {full_vocab_size} total tokens '
            f'(excluded {len(prohibited_tokens)} special/byte-fallback tokens)'
        )

    def build_messages(self) -> Iterator[Union[List[Dict], List[int], str]]:
        """Yield prompts as text messages or, when --tokenize-prompt is set, as raw
        token-ID lists that bypass the decode/re-encode round-trip entirely."""
        yield from self._build_messages_for_count(self.number)

    def _build_messages_for_count(
        self,
        total_count: int,
        plan: Optional[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = None,
        start_index: int = 0,
        stop: Optional[Event] = None,
    ) -> Iterator[Union[List[Dict], List[int], str]]:
        """Yield random prompts for a fixed item count."""
        if plan is None:
            plan = self._create_generation_plan(total_count, include_seeds=not self.query_parameters.tokenize_prompt)
        token_mismatch_total = 0
        for index, input_len, offset, seed in self._iter_generation_plan(plan):
            if stop is not None and stop.is_set():
                return
            message, token_mismatch = self._build_random_message(input_len, offset, start_index + index, seed)
            token_mismatch_total += token_mismatch
            yield message

        self._log_token_mismatch(token_mismatch_total)

    def replacement_messages(self, start_index: int, stop: Event) -> Iterator[Union[List[Dict], List[int], str]]:
        """Continue prefix rotation and the legacy batched RNG stream, yielding one message at a time."""
        args = self.query_parameters
        seed = np.random.SeedSequence(args.seed, spawn_key=(0,)).generate_state(4)
        rng = np.random.RandomState(seed)
        batch_size = max(args.parallel, args.prefix_count)
        while not stop.is_set():
            plan = self._create_generation_plan(batch_size, include_seeds=not args.tokenize_prompt, rng=rng)
            yield from self._build_messages_for_count(batch_size, plan=plan, start_index=start_index, stop=stop)
            start_index += batch_size

    def supports_parallel_message_generation(self, total_count: Optional[int] = None) -> bool:
        """Random prompts are independent by index and can be generated in worker processes.

        Args:
            total_count: Override for the item count used in auto-parallel heuristics.
                When ``None``, falls back to ``self.number`` (the value set at
                ``__init__`` time).  The caller in ``benchmark.py`` always passes
                the resolved ``total_count`` explicitly; the default exists for
                convenient use in tests and standalone scripts.
        """
        if self.query_parameters.num_workers > 1:
            return True
        if self.query_parameters.tokenize_prompt:
            return False
        count = self.number if total_count is None else total_count
        prompt_length_estimate = (
            self.query_parameters.min_prompt_length + self.query_parameters.max_prompt_length
        ) // 2
        token_work_estimate = prompt_length_estimate * count
        return (
            prompt_length_estimate >= _MIN_AUTO_PARALLEL_PROMPT_LENGTH
            and token_work_estimate >= _MIN_AUTO_PARALLEL_TOKEN_WORK
        )

    def build_messages_parallel(
        self,
        total_count: int,
        workers: int,
        rng: Optional[np.random.RandomState] = None,
        *,
        start_index: int = 0,
        stop: Optional[Event] = None,
    ) -> List[Union[List[Dict], List[int], str]]:
        """Build random messages, optionally continuing a cancellable serial batch."""
        if (start_index or stop is not None) and workers != 1:
            raise ValueError('Continued random batches require a single worker.')
        if total_count <= 0 or (stop is not None and stop.is_set()):
            return []

        plan = self._create_generation_plan(
            total_count,
            include_seeds=not self.query_parameters.tokenize_prompt,
            rng=rng,
        )
        # Defensive guard: benchmark.py already ensures workers > 1 before
        # calling this method, but direct callers may pass any value.
        workers = max(1, min(workers, total_count))
        if workers == 1:
            return list(self._build_messages_for_count(total_count, plan=plan, start_index=start_index, stop=stop))

        process_context = _get_random_generation_context()
        messages: List[Union[List[Dict], List[int], str, None]] = [None] * total_count
        token_mismatch_total = 0
        chunk_size = max(1, min(64, math.ceil(total_count / (workers * 8))))

        with tqdm(total=total_count, desc='Generating[requests]', logger=logger) as pbar:
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=process_context,
                initializer=_init_random_generation_worker,
                initargs=(
                    self.query_parameters.tokenizer_path,
                    self.query_parameters.tokenize_prompt,
                    self.query_parameters.apply_chat_template,
                    self.prefix_pool,
                    self.allowed_tokens,
                ),
            ) as executor:
                for index, message, token_mismatch in executor.map(
                    _build_random_message_worker,
                    self._iter_generation_plan(plan),
                    chunksize=chunk_size,
                ):
                    messages[index] = message
                    token_mismatch_total += token_mismatch
                    pbar.update(1)

        missing = [index for index, message in enumerate(messages) if message is None]
        if missing:
            raise RuntimeError(f'Parallel random request generation missed {len(missing)} items.')

        self._log_token_mismatch(token_mismatch_total)
        return messages

    def _resolve_prompt_length_bounds(self) -> Tuple[int, int]:
        """Resolve the random prompt length sampling interval."""
        if self.query_parameters.apply_chat_template and not self.query_parameters.tokenize_prompt:
            template_len = self.get_template_len()
            min_prompt_length = self.query_parameters.min_prompt_length - template_len
            max_prompt_length = self.query_parameters.max_prompt_length - template_len + 1
            if min_prompt_length < 0:
                logger.warning(
                    f'min_prompt_length is less than the template length {template_len}, '
                    'setting min_prompt_length to 0.'
                )
                min_prompt_length = 0
        else:
            min_prompt_length = self.query_parameters.min_prompt_length
            max_prompt_length = self.query_parameters.max_prompt_length + 1

        assert max_prompt_length >= min_prompt_length, (
            'max_prompt_length should be greater than or equal to min_prompt_length.'
        )  # noqa: E501
        logger.info(f'Sampling input lengths from [{min_prompt_length}, {max_prompt_length})')
        return min_prompt_length, max_prompt_length

    def _create_generation_plan(
        self,
        total_count: int,
        include_seeds: bool,
        rng: Optional[np.random.RandomState] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Pre-sample all per-index random inputs in the parent process."""
        random = np.random if rng is None else rng
        min_prompt_length, max_prompt_length = self._resolve_prompt_length_bounds()
        input_lens = random.randint(min_prompt_length, max_prompt_length, size=total_count)
        global_offset = self.query_parameters.dataset_offset
        offsets = (random.randint(0, len(self.allowed_tokens), size=total_count) + global_offset) % len(
            self.allowed_tokens
        )
        seeds = None
        if include_seeds:
            seeds = random.randint(0, np.iinfo(np.uint32).max, size=total_count, dtype=np.uint32)
        return input_lens, offsets, seeds

    def _iter_generation_plan(
        self,
        plan: Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
    ) -> Iterator[Tuple[int, int, int, Optional[int]]]:
        """Iterate over pre-sampled generation tasks."""
        input_lens, offsets, seeds = plan
        for index in range(len(input_lens)):
            seed = None if seeds is None else int(seeds[index])
            yield index, int(input_lens[index]), int(offsets[index]), seed

    def _build_random_message(
        self,
        input_len: int,
        offset: int,
        index: int,
        seed: Optional[int] = None,
    ) -> Tuple[Union[List[Dict], List[int], str], int]:
        """Build one random message in the current process.

        Delegates to the shared pure function ``_build_one_random_message`` so
        that serial and parallel paths share identical generation logic.
        """
        return _build_one_random_message(
            tokenizer=self.tokenizer,
            allowed_tokens=self.allowed_tokens,
            prefix_pool=self.prefix_pool,
            tokenize_prompt=self.query_parameters.tokenize_prompt,
            apply_chat_template=self.query_parameters.apply_chat_template,
            input_len=input_len,
            offset=offset,
            index=index,
            seed=seed,
        )

    def _log_token_mismatch(self, token_mismatch_total: int) -> None:
        """Log aggregate token mismatch from decode/re-encode prompt generation."""
        if not self.query_parameters.tokenize_prompt and token_mismatch_total != 0:
            sign = 'more' if token_mismatch_total > 0 else 'fewer'
            logger.warning(
                f'Across all generated prompts, there were {abs(token_mismatch_total)} {sign} tokens '
                'than expected after decoding and re-encoding. This is expected due to the '
                'imperfect nature of the sampling procedure.'
            )

    def generate_token_ids_only(
        self,
        input_len: int,
        offset: int,
        index: int,
    ) -> List[int]:
        """Return a raw token-ID list of exactly `prefix_length + input_len` tokens.

        Unlike `generate_token_sequence`, this method never decodes tokens to text
        and therefore avoids any token ID → text → token ID round-trip inflation.
        The result is intended to be sent directly as `prompt=[int, ...]` to the
        /v1/completions endpoint via the --tokenize-prompt path.
        """
        return _assemble_token_sequence(self.allowed_tokens, self.prefix_pool, offset, index, input_len)

    def generate_token_sequence(
        self,
        input_len: int,
        offset: int,
        index: int,
    ) -> Tuple[str, int, int]:
        """
        Generate a token sequence and return (prompt, total_input_len, token_mismatch).

        Uses a deterministic sequence based on offset and index to ensure reproducibility,
        then decodes and re-encodes to handle tokenizer inconsistencies.
        """
        token_sequence = _assemble_token_sequence(self.allowed_tokens, self.prefix_pool, offset, index, input_len)
        # Decode, then re-encode with retry logic to match target length
        total_input_len = self.prefix_length + int(input_len)
        prompt, adjusted_token_sequence, token_mismatch = gen_prompt_decode_to_target_len(
            tokenizer=self.tokenizer,
            token_sequence=token_sequence,
            target_token_len=total_input_len,
            add_special_tokens=False,
            allowed_tokens=self.allowed_tokens,
        )
        total_input_len = len(adjusted_token_sequence)

        return prompt, total_input_len, token_mismatch

    def _get_byte_fallback_token_ids(self) -> set:
        """Return the set of token IDs that are byte-fallback tokens.

        Byte-fallback tokens (e.g. <0x00>–<0xFF>) are used by sentencepiece/tiktoken
        BPE tokenizers to represent raw bytes when a character sequence is out of
        vocabulary. They are NOT listed in `all_special_ids` but decode to a single
        raw byte. When a sequence of such tokens is decoded client-side and then
        re-encoded by the server tokenizer, the byte sequences are interpreted as
        Latin-1 / Mojibake, causing CJK or other multi-byte characters to expand
        into 3-5x more tokens than expected.

        Detection strategy: a token is a byte-fallback token if
        `tokenizer.convert_ids_to_tokens(id)` matches the pattern `<0xHH>`.
        """
        byte_pattern = re.compile(r'^<0x[0-9A-Fa-f]{2}>$')
        byte_ids = set()
        try:
            vocab = self.tokenizer.get_vocab()  # {str_token: int_id}
            for token_str, token_id in vocab.items():
                if byte_pattern.match(token_str):
                    byte_ids.add(token_id)
        except Exception:
            # Fallback: iterate over all IDs (use len(tokenizer), not vocab_size,
            # to cover added special tokens whose IDs are >= base vocab_size)
            for i in range(len(self.tokenizer)):
                try:
                    tok_str = self.tokenizer.convert_ids_to_tokens(i)
                    if tok_str and byte_pattern.match(tok_str):
                        byte_ids.add(i)
                except Exception:
                    pass
        return byte_ids

    def _create_prefix_pool(self) -> List[List[int]]:
        """Build distinct raw prefixes with bounded collision resolution."""
        count = self.query_parameters.prefix_count
        if count == 1:
            return [self.get_random_inputs(self.prefix_length)]

        # Saturate at count rather than computing an enormous vocabulary power.
        capacity = 1
        for _ in range(self.prefix_length):
            capacity *= len(self.allowed_tokens)
            if capacity >= count or capacity == 0:
                break
        if capacity < count:
            raise ValueError(
                f'--prefix-count {count} exceeds the distinct prefix space for '
                f'{len(self.allowed_tokens)} allowed tokens and --prefix-length {self.prefix_length}.'
            )

        pool = []
        seen = set()
        token_positions = {int(token): position for position, token in enumerate(self.allowed_tokens)}
        for _ in range(count):
            candidate = self.get_random_inputs(self.prefix_length)
            # Resolve collisions by advancing a base-vocabulary counter. At most
            # len(seen) occupied candidates can be visited before a free one;
            # this also terminates when the requested pool fills the entire space.
            for _ in range(len(seen) + 1):
                if tuple(candidate) not in seen:
                    break
                for position in range(self.prefix_length - 1, -1, -1):
                    next_token = (token_positions[candidate[position]] + 1) % len(self.allowed_tokens)
                    candidate[position] = int(self.allowed_tokens[next_token])
                    if next_token != 0:
                        break
            seen.add(tuple(candidate))
            pool.append(candidate)
        return pool

    def get_random_inputs(self, length: int) -> List[int]:
        """Generate random prefix tokens from allowed vocabulary."""
        if length <= 0:
            return []
        return self.allowed_tokens[np.random.randint(0, len(self.allowed_tokens), size=length)].tolist()

    def get_template_len(self):
        empty_message = [self.create_message(text='')]
        return len(tokenize_chat_messages(self.tokenizer, empty_message))

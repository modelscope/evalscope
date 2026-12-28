from dataclasses import dataclass, field
from statistics import median
from typing import Any, List, Optional

from evalscope.perf.utils.perf_constants import Metrics
from evalscope.utils.import_utils import check_import
from evalscope.utils.logger import get_logger

logger = get_logger()

# ===========================================================================
# Layer 1: Single-request data container
# ===========================================================================


def is_stream_body(body: Any) -> bool:
    """Best-effort stream classification from the request body.

    Used only when no response is available (error/timeout paths), where the
    body may be ``None`` or a non-dict type.
    """
    if isinstance(body, dict):
        return body.get('stream') is True
    return False


@dataclass
class BenchmarkData:
    """Data container for a single benchmark request/response cycle.

    Populated incrementally: raw fields are set by the HTTP client, then
    :meth:`finalize` is called once to derive timing/token metrics.
    """

    # --- Request ---
    request: str = None  # JSON-serialized request body
    start_time: float = 0.0
    completed_time: float = 0.0
    chunk_times: List[float] = field(default_factory=list)
    success: bool = False
    is_stream: bool = False
    response_messages: List[Any] = field(default_factory=list)

    # --- Derived timing (populated by finalize) ---
    query_latency: float = 0.0
    first_chunk_latency: Optional[float] = None
    """Seconds to the first output, or ``None`` if it was never observed."""
    time_per_output_token: float = 0.0
    inter_chunk_latency: List[float] = field(default_factory=list)
    pd_handoff_latency: Optional[float] = None
    pd_handoff_overhead: Optional[float] = None
    max_gpu_memory_cost = 0  # class-level default; updated by update_gpu_usage

    # --- Response content ---
    generated_text: str = ''
    error: Optional[str] = None
    status_code: Optional[int] = None  # HTTP status code; set for non-200 responses
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None

    # --- Multi-turn specific (only populated in multi-turn benchmark mode) ---
    input_num_turns: int = 0
    """Number of user turns in the conversation context when this request was sent."""
    real_cached_tokens: Optional[int] = None
    """Real cached token count from server response usage.prompt_tokens_details.cached_tokens."""
    cached_tokens: Optional[int] = None
    """Server-reported KV-cached tokens; ``None`` means unknown, never a local estimate."""
    reasoning_tokens: Optional[int] = None
    """Server-reported reasoning tokens (usage.completion_tokens_details.reasoning_tokens for
    Chat Completions, usage.output_tokens_details.reasoning_tokens for Responses).
    ``None`` means the server did not report the field (unknown), never a local estimate.
    Already included in ``completion_tokens``/output tokens; never added to totals twice."""

    # --- Conversation-level progress signal (multi-turn only) ---
    is_last_turn: bool = False
    """True when this BenchmarkData is the final turn of its conversation.
    Used by the metrics consumer to advance the per-conversation progress bar."""

    is_first_turn: bool = False
    """True when this BenchmarkData is the first turn of its conversation.
    Used by per-turn-position metric grouping (cold vs. warm TTFT).
    Always False for single-turn benchmarks."""

    trace_id: Optional[str] = None
    """Stable identifier of the conversation this BenchmarkData belongs to,
    for trace-level aggregation in multi-turn benchmarks.  None for single-turn
    runs.  Format is opaque (e.g. ``trace-42`` from MultiTurnStrategy)."""

    request_id: Optional[str] = None
    """Optional identifier from trace data for correlating benchmark results
    with original production requests.  None for non-trace benchmarks."""

    # --- Warmup ---
    is_warmup: bool = False
    """True when this request is a warmup request, excluded from final metrics."""

    is_transition: bool = False
    """True for a non-warmup request sent while warmup is still in flight."""

    # --- Speculative decoding specific ---
    n_decode_chunks: int = 0
    """Streamed chunks from the first output on, including ones whose delta is empty."""
    decoded_tokens_per_iter: float = 0.0
    """Average decoded tokens per iteration: (completion_tokens - 1) / (n_chunks - 1).
    Approximates speculative decoding acceptance length L."""

    api: Optional[str] = None
    """Effective protocol for per-record routing, including failed requests."""

    def finalize(self, api_plugin, enable_pd_metrics: bool = False) -> None:
        """Parse token counts and compute all derived timing metrics.

        Must be called after the response is fully received.  Idempotent:
        token counts already present will not be re-parsed.
        """
        if self.prompt_tokens is None or self.completion_tokens is None:
            self.prompt_tokens, self.completion_tokens = api_plugin.parse_responses(
                self.response_messages, request=self.request
            )

        # tpot = (latency - ttft) / (output_len - 1)
        if self.first_chunk_latency is not None and self.completion_tokens and self.completion_tokens > 1:
            self.time_per_output_token = (self.query_latency - self.first_chunk_latency) / (self.completion_tokens - 1)

        # Derive inter-chunk latencies from chunk timestamps when not already set
        if not self.inter_chunk_latency and self.chunk_times:
            self.inter_chunk_latency = [t2 - t1 for t1, t2 in zip(self.chunk_times[:-1], self.chunk_times[1:])]

        if enable_pd_metrics and self.inter_chunk_latency:
            self.pd_handoff_latency = self.inter_chunk_latency[0]
            steady_decode_latencies = self.inter_chunk_latency[1:]
            if steady_decode_latencies:
                self.pd_handoff_overhead = max(0.0, self.pd_handoff_latency - median(steady_decode_latencies))

        # Compute average decoded tokens per iteration for speculative decoding estimation
        # Formula: L = (tokens - 1) / (chunks - 1)
        # n_chunks comes from the plugin's decode-chunk count, which includes empty deltas that
        # inter_chunk_latency leaves out; otherwise from chunk_times, or len(inter_chunk_latency) + 1.
        if self.n_decode_chunks:
            n_chunks = self.n_decode_chunks
        elif self.chunk_times:
            n_chunks = len(self.chunk_times)
        elif self.inter_chunk_latency:
            n_chunks = len(self.inter_chunk_latency) + 1
        else:
            n_chunks = 0
        if self.completion_tokens and self.completion_tokens > 1 and n_chunks > 1:
            self.decoded_tokens_per_iter = (self.completion_tokens - 1) / (n_chunks - 1)

        # Sync server-reported cached tokens for single-turn runs; don't overwrite.
        if self.cached_tokens is None and self.real_cached_tokens is not None:
            self.cached_tokens = self.real_cached_tokens

    def update_gpu_usage(self) -> None:
        """Update max GPU/NPU memory usage across all visible devices."""
        if check_import('torch', raise_warning=False):
            import torch

            from evalscope.utils.model_utils import get_device

            device = get_device()
            if device == 'cuda' and torch.cuda.is_available():
                total_memory = sum(torch.cuda.max_memory_allocated(i) / 2**30 for i in range(torch.cuda.device_count()))
                self.max_gpu_memory_cost = max(self.max_gpu_memory_cost, total_memory)
            elif device == 'npu' and hasattr(torch, 'npu') and torch.npu.is_available():
                total_memory = sum(torch.npu.max_memory_allocated(i) / 2**30 for i in range(torch.npu.device_count()))
                self.max_gpu_memory_cost = max(self.max_gpu_memory_cost, total_memory)


# ===========================================================================
# Layer 2: Real-time metrics accumulator (mutable, updated per request)
# ===========================================================================


@dataclass
class MetricsAccumulator:
    """Stateful accumulator updated after every request during a benchmark run.

    Call :meth:`update` for each completed :class:`BenchmarkData`, then call
    :meth:`to_result` to obtain a computed :class:`BenchmarkMetrics` snapshot.
    Latency averages use running totals so snapshots do not scan past intervals.
    """

    # --- Test configuration ---
    concurrency: int = 0
    rate: float = 0.0
    enable_pd_metrics: bool = False
    device_count: Optional[int] = None

    # --- Request counts ---
    n_total: int = 0
    n_success: int = 0

    # --- Wall-clock time window (private; exposed via wall_time property) ---
    _wall_start: Optional[float] = field(default=None, repr=False)
    _wall_end: Optional[float] = field(default=None, repr=False)

    # --- Cumulative sums (all use total_ prefix) ---
    total_latency: float = 0.0
    total_first_chunk_latency: float = 0.0
    n_first_chunk_latency: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_time_per_output_token: float = 0.0
    total_pd_handoff_latency: float = 0.0
    total_pd_handoff_overhead: float = 0.0
    n_pd_handoff_latency: int = 0
    n_pd_handoff_overhead: int = 0
    total_inter_token_latency: float = 0.0
    n_inter_token_latencies: int = 0
    total_steady_inter_token_latency: float = 0.0
    n_steady_inter_token_latencies: int = 0

    # --- Stream-only cumulative sums (stream requests only) ---
    # ITL is intentionally *not* bucketed here: non-stream requests contribute an
    # empty inter_chunk_latency list, so total_inter_token_latency is already
    # stream-only by construction and needs no separate accumulator.
    n_stream_success: int = 0
    n_stream_total: int = 0
    n_non_stream_total: int = 0
    total_first_chunk_latency_stream: float = 0.0
    n_first_chunk_latency_stream: int = 0
    total_time_per_output_token_stream: float = 0.0
    n_stream_tpot: int = 0  # streamed replies with a decode phase (> 1 token)

    # --- Multi-turn cumulative sums ---
    total_input_turns: int = 0
    # Hit rate and coverage use server-reported values only; missing values are unknown.
    total_cached_tokens: int = 0
    total_prompt_tokens_for_cache: int = 0  # denominator: prompt_tokens of turns with cached_tokens set
    n_cache_turns: int = 0  # number of turns contributing to the cache ratio
    n_cache_eligible: int = 0  # successful requests with prompt_tokens (could have reported cache info)

    # --- Reasoning tokens (server-reported only; missing = unknown, not zero) ---
    total_reasoning_tokens: int = 0
    n_reasoning_reported: int = 0  # successful requests that actually reported reasoning_tokens

    # First-turn vs subsequent-turn TTFT split (multi-turn only).
    # First-turn TTFT reflects cold prefill of the initial user prompt; subsequent
    # turns benefit from prefix-cache reuse and report markedly lower TTFT.
    # Only turns with input_num_turns > 0 (i.e. multi-turn turns) are bucketed,
    # so single-turn benchmarks leave both bucket counters at 0.
    total_first_turn_ttft: float = 0.0
    n_first_turn: int = 0
    total_subsequent_turn_ttft: float = 0.0
    n_subsequent_turn: int = 0

    # --- Speculative decoding cumulative sums ---
    total_decoded_tokens_per_iter: float = 0.0
    n_decoded_samples: int = 0

    # -----------------------------------------------------------------------
    # Properties
    # -----------------------------------------------------------------------

    @property
    def n_failed(self) -> int:
        """Number of failed requests (derived from totals)."""
        return self.n_total - self.n_success

    @property
    def wall_time(self) -> float:
        """Elapsed time from the earliest request start to the latest completion."""
        if self._wall_start is not None and self._wall_end is not None:
            return max(self._wall_end - self._wall_start, 0.0)
        return 1.0  # guard against division-by-zero before any data arrives

    # -----------------------------------------------------------------------
    # Update
    # -----------------------------------------------------------------------

    def update(self, data: BenchmarkData, api_plugin) -> None:
        """Ingest one completed request and update all running totals."""
        if data.is_warmup:
            return  # Warmup requests are excluded from all metrics

        self.n_total += 1
        if data.is_stream:
            self.n_stream_total += 1
        else:
            self.n_non_stream_total += 1

        if data.success:
            self.n_success += 1
            data.finalize(api_plugin, enable_pd_metrics=self.enable_pd_metrics)

            self.total_latency += data.query_latency
            self.total_prompt_tokens += data.prompt_tokens
            self.total_completion_tokens += data.completion_tokens
            self.total_time_per_output_token += data.time_per_output_token
            self.total_inter_token_latency += sum(data.inter_chunk_latency)
            self.n_inter_token_latencies += len(data.inter_chunk_latency)
            if self.enable_pd_metrics:
                if len(data.inter_chunk_latency) > 1:
                    self.total_steady_inter_token_latency += sum(data.inter_chunk_latency[1:])
                    self.n_steady_inter_token_latencies += len(data.inter_chunk_latency) - 1
                if data.pd_handoff_latency is not None:
                    self.total_pd_handoff_latency += data.pd_handoff_latency
                    self.n_pd_handoff_latency += 1
                if data.pd_handoff_overhead is not None:
                    self.total_pd_handoff_overhead += data.pd_handoff_overhead
                    self.n_pd_handoff_overhead += 1

            if data.is_stream:
                self.n_stream_success += 1

            if data.first_chunk_latency is not None:
                self.total_first_chunk_latency += data.first_chunk_latency
                self.n_first_chunk_latency += 1
                if data.is_stream:
                    self.total_first_chunk_latency_stream += data.first_chunk_latency
                    self.n_first_chunk_latency_stream += 1
                    # A one-token reply has no decode phase, so no TPOT to average.
                    if data.completion_tokens and data.completion_tokens > 1:
                        self.total_time_per_output_token_stream += data.time_per_output_token
                        self.n_stream_tpot += 1

            # Multi-turn specific
            if data.input_num_turns > 0:
                self.total_input_turns += data.input_num_turns
            # Bucket measured TTFT by turn position for cold and warm prefill.
            if data.input_num_turns > 0 and data.first_chunk_latency is not None:
                if data.is_first_turn:
                    self.total_first_turn_ttft += data.first_chunk_latency
                    self.n_first_turn += 1
                else:
                    self.total_subsequent_turn_ttft += data.first_chunk_latency
                    self.n_subsequent_turn += 1
            # Only server-reported values enter the hit-rate sample.
            if data.prompt_tokens:
                self.n_cache_eligible += 1
                if data.cached_tokens is not None:
                    self.total_cached_tokens += data.cached_tokens
                    self.total_prompt_tokens_for_cache += data.prompt_tokens
                    self.n_cache_turns += 1

            # Reasoning tokens: aggregate only requests that actually reported the
            # field; missing means unknown and stays out of both sum and coverage.
            # Reasoning tokens are already included in completion_tokens — never
            # added to total token counts a second time.
            # A negative count is not a measurement either: it would subtract from
            # the total, so it is ignored rather than aggregated.
            reasoning_tokens = data.reasoning_tokens
            if reasoning_tokens is not None and reasoning_tokens < 0:
                logger.warning(f'Ignoring negative reasoning_tokens: {reasoning_tokens}')
                reasoning_tokens = None
            if reasoning_tokens is not None:
                self.total_reasoning_tokens += reasoning_tokens
                self.n_reasoning_reported += 1

            # Speculative decoding specific
            # Only count samples where L > 1 (genuine speculative decoding acceleration).
            # L <= 1 means chunk count >= token count, which indicates empty/heartbeat
            # chunks in the stream rather than real speculative decoding.
            if data.decoded_tokens_per_iter > 1:
                self.total_decoded_tokens_per_iter += data.decoded_tokens_per_iter
                self.n_decoded_samples += 1

        self._update_wall_time(data)

    def _update_wall_time(self, data: BenchmarkData) -> None:
        """Expand the wall-clock window to cover *data*'s lifecycle.

        Records without a valid timing interval are skipped: folding an absent
        start or a completion before its start into the window would corrupt
        QPS and throughput.
        """
        if data.start_time <= 0 or data.completed_time < data.start_time:
            return
        if self._wall_start is None:
            self._wall_start = data.start_time
        else:
            self._wall_start = min(self._wall_start, data.start_time)

        if self._wall_end is None:
            self._wall_end = data.completed_time
        else:
            self._wall_end = max(self._wall_end, data.completed_time)

    # -----------------------------------------------------------------------
    # Result factory
    # -----------------------------------------------------------------------

    def to_result(self, device_count: Optional[int] = None) -> 'BenchmarkMetrics':
        """Compute averages and return an immutable :class:`BenchmarkMetrics` snapshot."""
        resolved_device_count = device_count if device_count is not None else self.device_count
        n = self.n_success
        t = self.wall_time

        def _safe_div(numerator, denominator, default=-1):
            return numerator / denominator if denominator else default

        try:
            avg_latency = _safe_div(self.total_latency, n)
            # Streaming-specific metrics use stream-only denominators to avoid
            # pollution from non-stream requests (whose first_chunk_latency equals
            # the full query latency and whose TPOT is 0). Pure non-stream runs
            # fall back to the all-request computation so their values are unchanged.
            if self.n_stream_success > 0:
                avg_first_chunk_latency = _safe_div(
                    self.total_first_chunk_latency_stream, self.n_first_chunk_latency_stream
                )
                avg_time_per_output_token = _safe_div(self.total_time_per_output_token_stream, self.n_stream_tpot)
            else:
                avg_first_chunk_latency = _safe_div(self.total_first_chunk_latency, self.n_first_chunk_latency)
                avg_time_per_output_token = _safe_div(self.total_time_per_output_token, n)
            avg_prompt_tokens = _safe_div(self.total_prompt_tokens, n)
            avg_completion_tokens = _safe_div(self.total_completion_tokens, n)
            # -1 (not 0.0) when no inter-token interval exists: pure non-stream
            # runs, one-token replies and all-failed runs have no ITL sample, so
            # the field is omitted instead of being written as a fake 0 ms.
            avg_inter_token_latency = (
                self.total_inter_token_latency / self.n_inter_token_latencies if self.n_inter_token_latencies else -1
            )
            avg_steady_inter_token_latency = (
                self.total_steady_inter_token_latency / self.n_steady_inter_token_latencies
                if self.n_steady_inter_token_latencies
                else -1
            )
            avg_pd_handoff_latency = (
                _safe_div(self.total_pd_handoff_latency, self.n_pd_handoff_latency)
                if self.n_pd_handoff_latency > 0
                else -1
            )
            avg_pd_handoff_overhead = (
                _safe_div(self.total_pd_handoff_overhead, self.n_pd_handoff_overhead)
                if self.n_pd_handoff_overhead > 0
                else -1
            )
            qps = _safe_div(n, t)
            # Deliberately population-wide, for all API types.
            # Use wall_time (t) as denominator ? total_first_chunk_latency is the sum of
            # per-request latencies, which grows with concurrency and would make throughput
            # appear to decrease as parallelism increases (10x deviation at concurrency 10).
            avg_input_token_throughput = _safe_div(self.total_prompt_tokens, t)
            avg_output_token_throughput = _safe_div(self.total_completion_tokens, t)
            avg_total_token_throughput = _safe_div(self.total_prompt_tokens + self.total_completion_tokens, t)
            avg_turns_per_request = _safe_div(self.total_input_turns, n) if self.total_input_turns > 0 else -1
            # Global KV-cache hit rate over requests with server-reported cache
            # information. Missing values remain unknown and stay out of the ratio.
            avg_cached_percent = (
                _safe_div(self.total_cached_tokens * 100.0, self.total_prompt_tokens_for_cache, default=-1)
                if self.n_cache_turns > 0
                else -1
            )
            if self.n_cache_turns > 0:
                cache_request_coverage_percent = _safe_div(self.n_cache_turns * 100.0, self.n_cache_eligible)
                cache_token_coverage_percent = _safe_div(
                    self.total_prompt_tokens_for_cache * 100.0, self.total_prompt_tokens
                )
            else:
                cache_request_coverage_percent = cache_token_coverage_percent = -1
            # Reasoning-token aggregation uses only requests that reported the
            # field; coverage is that count over all successful requests.
            avg_reasoning_tokens = (
                _safe_div(self.total_reasoning_tokens, self.n_reasoning_reported)
                if self.n_reasoning_reported > 0
                else -1
            )
            reasoning_request_coverage_percent = (
                _safe_div(self.n_reasoning_reported * 100.0, self.n_success) if self.n_reasoning_reported > 0 else -1
            )
            avg_decoded_tokens_per_iter = (
                _safe_div(self.total_decoded_tokens_per_iter, self.n_decoded_samples)
                if self.n_decoded_samples > 0
                else -1
            )
            # First-turn / subsequent-turn TTFT averages (multi-turn only).
            # -1 means "not applicable" (no multi-turn data observed).
            avg_first_turn_ttft = (
                _safe_div(self.total_first_turn_ttft, self.n_first_turn) if self.n_first_turn > 0 else -1
            )
            avg_subsequent_turn_ttft = (
                _safe_div(self.total_subsequent_turn_ttft, self.n_subsequent_turn) if self.n_subsequent_turn > 0 else -1
            )
        except ZeroDivisionError as e:
            logger.error(
                f'ZeroDivisionError while computing metrics: {e}. '
                f'total_first_chunk_latency={self.total_first_chunk_latency}, '
                f'wall_time={t}, n_success={n}. '
                'This is likely caused by all requests returning empty responses. '
                'Please check the model service and ensure it is returning valid responses.'
            )
            avg_latency = avg_first_chunk_latency = avg_prompt_tokens = avg_completion_tokens = -1
            avg_time_per_output_token = avg_inter_token_latency = qps = -1
            avg_steady_inter_token_latency = -1
            avg_pd_handoff_latency = avg_pd_handoff_overhead = -1
            avg_input_token_throughput = avg_output_token_throughput = avg_total_token_throughput = -1
            avg_turns_per_request = avg_cached_percent = avg_decoded_tokens_per_iter = -1
            cache_request_coverage_percent = cache_token_coverage_percent = -1
            avg_first_turn_ttft = avg_subsequent_turn_ttft = -1
            avg_reasoning_tokens = reasoning_request_coverage_percent = -1

        return BenchmarkMetrics(
            concurrency=self.concurrency,
            rate=self.rate,
            total_requests=self.n_total,
            succeed_requests=self.n_success,
            failed_requests=self.n_failed,
            stream_requests=self.n_stream_total,
            non_stream_requests=self.n_non_stream_total,
            total_time=t,
            avg_latency=avg_latency,
            avg_first_chunk_latency=avg_first_chunk_latency,
            avg_prompt_tokens=avg_prompt_tokens,
            avg_completion_tokens=avg_completion_tokens,
            avg_time_per_output_token=avg_time_per_output_token,
            avg_inter_token_latency=avg_inter_token_latency,
            avg_steady_inter_token_latency=avg_steady_inter_token_latency,
            avg_pd_handoff_latency=avg_pd_handoff_latency,
            avg_pd_handoff_overhead=avg_pd_handoff_overhead,
            qps=qps,
            avg_input_token_throughput=avg_input_token_throughput,
            avg_output_token_throughput=avg_output_token_throughput,
            avg_total_token_throughput=avg_total_token_throughput,
            avg_turns_per_request=avg_turns_per_request,
            avg_cached_percent=avg_cached_percent,
            cache_request_coverage_percent=cache_request_coverage_percent,
            cache_token_coverage_percent=cache_token_coverage_percent,
            avg_first_turn_ttft=avg_first_turn_ttft,
            avg_subsequent_turn_ttft=avg_subsequent_turn_ttft,
            total_reasoning_tokens=self.total_reasoning_tokens if self.n_reasoning_reported > 0 else 0,
            avg_reasoning_tokens=avg_reasoning_tokens,
            reasoning_request_coverage_percent=reasoning_request_coverage_percent,
            avg_decoded_tokens_per_iter=avg_decoded_tokens_per_iter,
            device_count=resolved_device_count,
        )

    def log_cache_coverage_warning(self) -> None:
        """Log a final warning for incomplete cache reporting."""
        if self.n_cache_eligible == 0 or self.n_cache_turns == self.n_cache_eligible:
            return

        request_coverage = self.n_cache_turns * 100.0 / self.n_cache_eligible
        token_coverage = self.total_prompt_tokens_for_cache * 100.0 / self.total_prompt_tokens
        coverage = f'{request_coverage:.1f}% of requests, {token_coverage:.1f}% of input tokens'
        if self.n_cache_turns > 0:
            logger.warning(
                f'KV cache hit rate is computed from {self.n_cache_turns}/{self.n_cache_eligible} '
                f'successful requests ({coverage}) that reported cached_tokens. Requests without the field '
                'are excluded, not counted as misses, so the hit rate may not represent the whole run.'
            )
        else:
            logger.warning(
                f'KV cache hit rate is unavailable: 0/{self.n_cache_eligible} successful requests '
                f'reported cached_tokens ({coverage}). Missing values are unknown, not cache misses.'
            )


# ===========================================================================
# Layer 3: Immutable result snapshot + serialization
# ===========================================================================


@dataclass
class BenchmarkMetrics:
    """Immutable snapshot of computed benchmark metrics.

    Produced by :meth:`MetricsAccumulator.to_result`.  Use
    :meth:`create_message` to serialize for logging or JSON export.
    """

    # --- Test configuration ---
    concurrency: int = 0
    rate: float = 0.0
    device_count: Optional[int] = None

    # --- Request statistics ---
    total_requests: int = 0
    succeed_requests: int = 0
    failed_requests: int = 0
    stream_requests: int = 0
    non_stream_requests: int = 0
    total_time: float = 0.0

    # --- Latency averages ---
    avg_latency: float = -1
    avg_first_chunk_latency: float = -1
    avg_time_per_output_token: float = -1
    avg_inter_token_latency: float = -1
    avg_steady_inter_token_latency: float = -1
    avg_pd_handoff_latency: float = -1
    avg_pd_handoff_overhead: float = -1

    # --- Throughput ---
    qps: float = -1
    avg_prompt_tokens: float = -1
    avg_completion_tokens: float = -1
    avg_input_token_throughput: float = -1
    avg_output_token_throughput: float = -1
    avg_total_token_throughput: float = -1

    # --- Multi-turn ---
    avg_turns_per_request: float = -1
    avg_cached_percent: float = -1
    """KV-cache hit rate over requests that reported ``cached_tokens``.  -1 = not applicable."""
    cache_request_coverage_percent: float = -1
    """Share of successful requests that reported ``cached_tokens``.  -1 = not applicable."""
    cache_token_coverage_percent: float = -1
    """Share of successful-request input tokens covered by the hit-rate sample.  -1 = not applicable."""
    avg_first_turn_ttft: float = -1
    """Avg TTFT (seconds) of first-turn requests (cold prefill).  -1 = not applicable."""
    avg_subsequent_turn_ttft: float = -1
    """Avg TTFT (seconds) of subsequent-turn requests (warm prefix cache).  -1 = not applicable."""

    # --- Reasoning tokens (server-reported only) ---
    total_reasoning_tokens: int = 0
    """Sum of reasoning tokens over requests that reported the field. 0 when none reported it."""
    avg_reasoning_tokens: float = -1
    """Avg reasoning tokens over requests that reported the field.  -1 = not applicable."""
    reasoning_request_coverage_percent: float = -1
    """Share of successful requests that reported reasoning_tokens.  -1 = not applicable."""

    # --- Speculative decoding ---
    avg_decoded_tokens_per_iter: float = -1
    """Average decoded tokens per iteration L = (tokens-1)/(chunks-1).
    Acceptance rate p can be derived as p = 1 - 1/L."""

    # -----------------------------------------------------------------------
    # Serialization
    # -----------------------------------------------------------------------

    def create_message(self, ndigits: int = 4, api_type: str = None, enable_pd_metrics: bool = False) -> dict:
        """Build a metrics dictionary suitable for logging or JSON export.

        Args:
            ndigits: Decimal places for rounding float values.
            api_type: API name string; selects LLM vs Embedding field set.
            enable_pd_metrics: Include PD-disaggregation handoff metrics when available.
        """
        base = self._build_common_fields(ndigits)
        specific = (
            self._build_embedding_fields(ndigits)
            if Metrics.is_input_only(api_type)
            else self._build_llm_fields(ndigits, enable_pd_metrics)
        )
        if api_type in ('systemone', 'autotrust'):
            specific[Metrics.INPUT_TOKEN_THROUGHPUT] = round(self.avg_prompt_tokens * self.qps, ndigits)
            specific['Not Applicable Metrics'] = [
                Metrics.AVERAGE_TIME_TO_FIRST_TOKEN,
                Metrics.AVERAGE_TIME_PER_OUTPUT_TOKEN,
                Metrics.AVERAGE_INTER_TOKEN_LATENCY,
            ]
        multiturn = self._build_multiturn_fields(ndigits)
        speculative = self._build_speculative_decoding_fields(ndigits)
        return {**base, **specific, **multiturn, **speculative}

    def _build_common_fields(self, r: int) -> dict:
        """Fields shared by all API types."""
        return {
            Metrics.TIME_TAKEN_FOR_TESTS: round(self.total_time, r),
            Metrics.NUMBER_OF_CONCURRENCY: self.concurrency,
            Metrics.REQUEST_RATE: self.rate,
            Metrics.TOTAL_REQUESTS: int(self.total_requests),
            Metrics.SUCCEED_REQUESTS: self.succeed_requests,
            Metrics.FAILED_REQUESTS: self.failed_requests,
            Metrics.STREAM_REQUESTS: self.stream_requests,
            Metrics.NON_STREAM_REQUESTS: self.non_stream_requests,
            Metrics.REQUEST_THROUGHPUT: round(self.qps, r),
            Metrics.AVERAGE_LATENCY: round(self.avg_latency, r),
            Metrics.AVERAGE_INPUT_TOKENS_PER_REQUEST: round(self.avg_prompt_tokens, r),
        }

    def _build_llm_fields(self, r: int, enable_pd_metrics: bool = False) -> dict:
        """Additional fields for LLM text-generation APIs."""
        fields = {
            Metrics.INPUT_TOKEN_THROUGHPUT: round(self.avg_input_token_throughput, r),
            Metrics.OUTPUT_TOKEN_THROUGHPUT: round(self.avg_output_token_throughput, r),
            Metrics.TOTAL_TOKEN_THROUGHPUT: round(self.avg_total_token_throughput, r),
            Metrics.AVERAGE_OUTPUT_TOKENS_PER_REQUEST: round(self.avg_completion_tokens, r),
        }
        # -1 marks a latency with no sample behind it; scaling it to milliseconds
        # would report -1000 ms, so leave it out as TPOT already is.
        if self.avg_first_chunk_latency >= 0:
            fields[Metrics.AVERAGE_TIME_TO_FIRST_TOKEN] = round(self.avg_first_chunk_latency * 1000, 2)
        if self.avg_inter_token_latency >= 0:
            fields[Metrics.AVERAGE_INTER_TOKEN_LATENCY] = round(self.avg_inter_token_latency * 1000, 2)
        # -1 means no request reported the field, so the metrics are left out entirely.
        if self.reasoning_request_coverage_percent >= 0:
            fields[Metrics.TOTAL_REASONING_TOKENS] = int(self.total_reasoning_tokens)
            fields[Metrics.AVERAGE_REASONING_TOKENS_PER_REQUEST] = round(self.avg_reasoning_tokens, r)
            fields[Metrics.REASONING_REQUEST_COVERAGE_PERCENT] = round(self.reasoning_request_coverage_percent, r)
        if self.avg_time_per_output_token >= 0:
            fields[Metrics.AVERAGE_TIME_PER_OUTPUT_TOKEN] = round(self.avg_time_per_output_token * 1000, 2)
        if self.device_count is not None and self.device_count >= 1:
            fields[Metrics.DEVICE_COUNT] = self.device_count
            if self.avg_output_token_throughput >= 0:
                fields[Metrics.OUTPUT_TOKEN_THROUGHPUT_PER_DEVICE] = round(
                    self.avg_output_token_throughput / self.device_count, r
                )
            if self.avg_total_token_throughput >= 0:
                fields[Metrics.TOTAL_TOKEN_THROUGHPUT_PER_DEVICE] = round(
                    self.avg_total_token_throughput / self.device_count, r
                )
        if enable_pd_metrics:
            fields.update(self._build_pd_handoff_fields())
        return fields

    def _build_pd_handoff_fields(self) -> dict:
        """Conditionally include PD handoff metrics for streaming runs with enough chunks."""
        result = {}
        if self.avg_steady_inter_token_latency >= 0:
            result[Metrics.AVERAGE_STEADY_INTER_TOKEN_LATENCY] = round(
                self.avg_steady_inter_token_latency * 1000,
                2,
            )
        if self.avg_pd_handoff_latency >= 0:
            result[Metrics.AVERAGE_PD_HANDOFF_LATENCY] = round(self.avg_pd_handoff_latency * 1000, 2)
        if self.avg_pd_handoff_overhead >= 0:
            result[Metrics.AVERAGE_PD_HANDOFF_OVERHEAD] = round(self.avg_pd_handoff_overhead * 1000, 2)
        return result

    def _build_embedding_fields(self, r: int) -> dict:
        """Additional fields for Embedding / Rerank APIs."""
        return {
            Metrics.INPUT_TOKEN_THROUGHPUT: round(self.avg_input_token_throughput, r),
        }

    def _build_multiturn_fields(self, r: int) -> dict:
        """Conditionally included multi-turn conversation metrics."""
        result = {}
        if self.avg_turns_per_request > 0:
            result[Metrics.AVERAGE_INPUT_TURNS_PER_REQUEST] = round(self.avg_turns_per_request, r)
        # Emit whenever multi-turn cache tracking was active (avg_cached_percent >= 0).
        # -1 means "not applicable" (no multi-turn data); 0 means active but no cache hits.
        if self.avg_cached_percent >= 0:
            result[Metrics.AVERAGE_CACHED_PERCENT] = round(self.avg_cached_percent, r)
            # Always emitted alongside the hit rate so readers can tell whether
            # it describes the whole run or only a subset of requests.
            if self.cache_request_coverage_percent >= 0:
                result[Metrics.CACHE_REQUEST_COVERAGE_PERCENT] = round(self.cache_request_coverage_percent, r)
            if self.cache_token_coverage_percent >= 0:
                result[Metrics.CACHE_TOKEN_COVERAGE_PERCENT] = round(self.cache_token_coverage_percent, r)
        # First-turn / subsequent-turn TTFT split (multi-turn only).  Stored in
        # seconds; report in ms for consistency with avg_ttft.
        if self.avg_first_turn_ttft >= 0:
            result[Metrics.AVERAGE_FIRST_TURN_TTFT] = round(self.avg_first_turn_ttft * 1000, 2)
        if self.avg_subsequent_turn_ttft >= 0:
            result[Metrics.AVERAGE_SUBSEQUENT_TURN_TTFT] = round(self.avg_subsequent_turn_ttft * 1000, 2)
        return result

    def _build_speculative_decoding_fields(self, r: int) -> dict:
        """Conditionally included speculative decoding metrics.

        Only emitted when chunk-level data is available (i.e. streaming responses
        with more than one chunk were observed).

        - ``avg_decoded_tokens_per_iter`` (L): average accepted tokens per
          speculative-decoding iteration, computed as (tokens-1)/(chunks-1).
        - ``approx_acceptance_rate`` (p): per-position draft-token acceptance
          probability, derived as p = 1 - 1/L.
        """
        result = {}
        if self.avg_decoded_tokens_per_iter > 0:
            L = self.avg_decoded_tokens_per_iter
            result[Metrics.AVERAGE_DECODED_TOKENS_PER_ITER] = round(L, r)
            # p = 1 - 1/L  (valid only when L > 1; clamp to [0, 1])
            p = max(0.0, min(1.0, 1.0 - 1.0 / L)) if L > 0 else 0.0
            result[Metrics.APPROX_SPECULATIVE_ACCEPTANCE_RATE] = round(p, r)
        return result

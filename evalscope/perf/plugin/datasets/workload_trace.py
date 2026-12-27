import json
import math
from typing import Any, Dict, Iterator, List, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, field_validator

from evalscope.perf.arguments import _OPENAI_RESPONSES_APIS, Arguments
from evalscope.perf.plugin.datasets.base import DatasetPluginBase
from evalscope.perf.plugin.datasets.dataset_args import BaseDatasetArgs
from evalscope.perf.plugin.registry import register_dataset
from evalscope.perf.utils.body_meta import (
    BODY_META_API,
    BODY_META_ARRIVAL_OFFSET,
    BODY_META_HEADERS,
    BODY_META_IS_WARMUP,
    BODY_META_REQUEST_ID,
)
from evalscope.utils.logger import get_logger

logger = get_logger()

RESERVED_BODY_KEYS = frozenset(
    {BODY_META_API, BODY_META_HEADERS, BODY_META_REQUEST_ID, BODY_META_ARRIVAL_OFFSET, BODY_META_IS_WARMUP}
)

# When match_output_length is enabled, ignore_eos=true is injected into the
# request body.  This is unsafe for requests that use constrained decoding
# (grammar / FSM) — the grammar terminates generation independently of EOS,
# and forcing past that point causes crashes (see vLLM#37506).
#
# _has_constrained_decoding() currently checks OpenAI-standard fields only
# (response_format, tools + tool_choice).  Engine-specific keys that also
# trigger constrained decoding are listed below for future reference:
#   vLLM legacy:  guided_json, guided_regex, guided_choice, guided_grammar
#   vLLM new:     structured_outputs
#   SGLang:       json_schema, regex, ebnf, structural_tag


class WorkloadTraceArgs(BaseDatasetArgs):
    speed: float = 1.0
    model_override: Optional[str] = None
    model_mapping: Optional[Dict[str, str]] = None
    match_output_length: bool = False
    """Set max_tokens from recorded completion_tokens and enable ignore_eos.
    Requires an endpoint that supports ignore_eos (e.g. vLLM)."""

    @field_validator('speed')
    @classmethod
    def _speed_must_be_positive(cls, v: float) -> float:
        if not math.isfinite(v) or v <= 0:
            raise ValueError(f'speed must be finite and > 0, got {v}')
        return v


def _normalise_timestamp(v: Any) -> float:
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        from datetime import datetime, timezone

        s = v.strip()
        try:
            return float(s)
        except ValueError:
            pass
        if s.endswith('Z') or s.endswith('z'):
            s = s[:-1] + '+00:00'
        try:
            dt = datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except Exception as e:
            raise ValueError(f'cannot parse timestamp: {v!r}') from e
    raise TypeError(f'timestamp must be a number or ISO-8601 string, got {type(v).__name__}')


def canonical_trace_api(api: str) -> str:
    """Normalize Responses aliases without inferring the protocol from the payload."""
    if api in _OPENAI_RESPONSES_APIS:
        return 'openai_responses'
    if api == 'openai':
        return api
    raise ValueError('trace api must be openai or openai_responses')


class TraceRecord(BaseModel):
    model_config = ConfigDict(extra='forbid')

    body: Dict[str, Any]
    timestamp: float
    headers: Optional[Dict[str, str]] = None
    request_id: Optional[str] = None
    completion_tokens: Optional[int] = None
    api: Optional[str] = None

    @field_validator('api', mode='before')
    @classmethod
    def _validate_api(cls, value: Any) -> str:
        # Omission inherits --api. An explicit null or empty string is an error.
        return canonical_trace_api(value)

    @field_validator('completion_tokens')
    @classmethod
    def _completion_tokens_must_be_positive(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and v <= 0:
            raise ValueError(f'completion_tokens must be > 0, got {v}')
        return v

    @field_validator('timestamp', mode='before')
    @classmethod
    def _parse_timestamp(cls, v: Any) -> float:
        timestamp = _normalise_timestamp(v)
        if not math.isfinite(timestamp):
            raise ValueError(f'timestamp must be finite, got {v!r}')
        return timestamp

    @field_validator('body', mode='before')
    @classmethod
    def _parse_body(cls, v: Any) -> Dict[str, Any]:
        if isinstance(v, str):
            try:
                parsed = json.loads(v)
            except json.JSONDecodeError as e:
                raise ValueError(f'body is a string but not valid JSON: {e}')
            if not isinstance(parsed, dict):
                raise ValueError(f'body JSON string must decode to a dict, got {type(parsed).__name__}')
            v = parsed
        if isinstance(v, dict):
            collisions = RESERVED_BODY_KEYS & v.keys()
            if collisions:
                raise ValueError(f'body contains reserved key(s) {collisions}; remove them from the trace body')
        return v


@register_dataset('workload_trace')
class WorkloadTraceDatasetPlugin(DatasetPluginBase):
    """Replay recorded production traffic traces with original arrival pattern.

    Each line in the JSONL dataset file must be a JSON object with:

    - ``body`` (dict or JSON string, required): Complete request body.
    - ``timestamp`` (number or ISO-8601 string, required): Arrival time.
    - ``api`` (str, optional): Override the global OpenAI protocol for this request.
    - ``headers`` (dict, optional): Per-request HTTP headers.
    - ``request_id`` (str, optional): ID for result correlation.

    Requires open-loop mode (``--open-loop``).
    """

    provides_arrival_schedule = True
    requires_model = False
    args_schema = WorkloadTraceArgs

    def __init__(self, query_parameters: Arguments):
        super().__init__(query_parameters)

        if not query_parameters.open_loop:
            raise ValueError('workload_trace requires open-loop mode. Add --open-loop to your command.')

        if not query_parameters.dataset_path:
            raise ValueError('workload_trace requires --dataset-path pointing to a JSONL trace file.')

        self.apis: List[str] = []
        self._records: List[TraceRecord] = []
        self._load_and_validate()
        self._schedule = self._compute_schedule()

        n = len(self._records)

        # --number: if user didn't pass it, use all records; if passed, truncate.
        if 'number' in query_parameters.model_fields_set:
            n = min(query_parameters._current_number(), n)
            self._records = self._records[:n]
            self._schedule = self._schedule[:n]
        if self._per_record_api:
            fallback = canonical_trace_api(query_parameters.api)
            self.apis = list(dict.fromkeys(r.api or fallback for r in self._records))
        query_parameters.number = n

        # --model does NOT rewrite trace bodies (issue #1489): each record
        # carries its own model, preserving the trace's multi-model routing.
        # Use --dataset-args model_override / model_mapping for explicit rewriting.
        if (
            'model' in query_parameters.model_fields_set
            and not self.dataset_args.model_override
            and not self.dataset_args.model_mapping
        ):
            logger.warning(
                f'workload_trace: --model {query_parameters.model!r} does not rewrite trace bodies; '
                'each request keeps its own model. Use --dataset-args '
                '\'{"model_override": ...}\' or model_mapping to rewrite.'
            )

        self._warmup_count = min(query_parameters.warmup_count, n)

        query_parameters.warmup_num = 0

        warmup_msg = f', warmup={self._warmup_count}' if self._warmup_count else ''
        logger.info(f'workload_trace: loaded {n} records, speed={self.dataset_args.speed}x{warmup_msg}')
        if self.dataset_args.match_output_length:
            logger.info(
                'workload_trace: match_output_length enabled — '
                'setting max_tokens from completion_tokens (requires ignore_eos support, e.g. vLLM)'
            )
        if not query_parameters.name:
            logger.info('Tip: use --name to set a meaningful output directory name.')

    def _load_and_validate(self) -> None:
        errors: List[str] = []
        path = self.query_parameters.dataset_path
        # Retain source locations only until validation, before sorting by time.
        line_numbers = []

        with open(path, 'r', encoding='utf-8') as f:
            for line_num, raw_line in enumerate(f, start=1):
                line = raw_line.strip()
                if not line:
                    continue

                try:
                    data = json.loads(line)
                except json.JSONDecodeError as e:
                    errors.append(f'line {line_num}: invalid JSON: {e}')
                    continue

                if not isinstance(data, dict):
                    errors.append(f'line {line_num}: expected JSON object, got {type(data).__name__}')
                    continue

                try:
                    self._records.append(TraceRecord(**data))
                    line_numbers.append(line_num)
                except Exception as e:
                    errors.append(f'line {line_num}: {e}')

        self._per_record_api = any(r.api is not None for r in self._records)
        if self._per_record_api:
            args = self.query_parameters
            default_api = canonical_trace_api(args.api)
            if args.query_template is not None or args.tokenize_prompt:
                raise ValueError('Per-record api is incompatible with --query-template and --tokenize-prompt')
            for line_num, record in zip(line_numbers, self._records):
                api = record.api or default_api
                body = record.body
                if api == 'openai':
                    messages = body.get('messages')
                    if (
                        'input' in body
                        or not isinstance(messages, list)
                        or not messages
                        or not all(isinstance(m, dict) for m in messages)
                    ):
                        errors.append(
                            f'line {line_num}: openai requires a non-empty list of message objects and no input'
                        )
                else:
                    if 'messages' in body or not isinstance(body.get('input'), (str, list)):
                        errors.append(f'line {line_num}: openai_responses requires string/list input and no messages')
                    if self.dataset_args.match_output_length:
                        errors.append(f'line {line_num}: match_output_length does not support Responses')

        if errors:
            raise ValueError(f'workload_trace validation failed ({len(errors)} error(s)):\n' + '\n'.join(errors))

        if not self._records:
            raise ValueError('workload_trace: dataset is empty')

        if any(self._records[i].timestamp < self._records[i - 1].timestamp for i in range(1, len(self._records))):
            logger.warning('workload_trace: timestamps not monotonic, sorting by timestamp')
        self._records.sort(key=lambda r: r.timestamp)

    def _compute_schedule(self) -> np.ndarray:
        if not self._records:
            return np.array([])
        t0 = self._records[0].timestamp
        return np.array([(r.timestamp - t0) / self.dataset_args.speed for r in self._records])

    def _rewrite_model(self, body: Dict[str, Any]) -> None:
        original = body.get('model')
        mapping = self.dataset_args.model_mapping
        override = self.dataset_args.model_override

        if mapping and original in mapping:
            body['model'] = mapping[original]
        elif override is not None:
            body['model'] = override

    @staticmethod
    def _has_constrained_decoding(body: Dict[str, Any]) -> bool:
        """Return True if *body* contains OpenAI fields that trigger constrained
        decoding (grammar / FSM), making ``ignore_eos`` unsafe.

        Checked fields (OpenAI standard only):

        - ``response_format`` with ``type`` in {``json_object``, ``json_schema``}.
          ``type=text`` does not trigger constrained decoding.
        - ``tools`` with ``tool_choice`` in {``required``, or a named function
          dict}.  ``tool_choice="auto"`` does **not** activate grammar
          constraints in vLLM or SGLang — the model freely decides whether to
          emit content or a tool call.

        Returns False for plain text generation and ``tool_choice="auto"``
        requests, where ``ignore_eos`` is safe to use.
        """
        # response_format with constrained type
        rf = body.get('response_format')
        if isinstance(rf, dict) and rf.get('type') in ('json_object', 'json_schema'):
            return True
        # tools + forced tool_choice ("required" or named function)
        # "auto" / "none" / absent → no grammar constraint
        tc = body.get('tool_choice')
        if body.get('tools') and tc not in (None, 'none', 'auto'):
            return True
        return False

    def build_messages(self) -> Iterator[Dict[str, Any]]:
        match_output = self.dataset_args.match_output_length
        skipped = 0
        for i, record in enumerate(self._records):
            body = dict(record.body)
            self._rewrite_model(body)

            if match_output and record.completion_tokens is not None:
                limit_key = 'max_completion_tokens' if 'max_completion_tokens' in body else 'max_tokens'
                body[limit_key] = record.completion_tokens
                if self._has_constrained_decoding(body):
                    # Skip ignore_eos to avoid crashing constrained-decoding
                    # requests; max_tokens still serves as an upper bound.
                    skipped += 1
                else:
                    body['ignore_eos'] = True

            body[BODY_META_ARRIVAL_OFFSET] = float(self._schedule[i])
            if i < self._warmup_count:
                body[BODY_META_IS_WARMUP] = True
            if self.apis:
                body[BODY_META_API] = record.api or canonical_trace_api(self.query_parameters.api)
            if record.headers:
                body[BODY_META_HEADERS] = dict(record.headers)
            if record.request_id:
                body[BODY_META_REQUEST_ID] = record.request_id

            yield body

        if skipped:
            logger.warning(
                'workload_trace: %d request(s) use constrained decoding '
                '(response_format / tools); ignore_eos skipped for these '
                '(max_tokens still set)',
                skipped,
            )

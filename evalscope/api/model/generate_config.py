# flake8: noqa: E501
from copy import deepcopy
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, RootModel, field_validator, model_validator

from evalscope.utils.argument_utils import secretize_auth_headers
from evalscope.utils.json_schema import JSONSchema


class RawResponseSchema(RootModel[Dict[str, Any]]):
    """A client-supplied response schema whose keywords must be preserved."""


class ResponseSchema(BaseModel):
    """Schema for model response when using Structured Output."""

    name: str
    """The name of the response schema. Must be a-z, A-Z, 0-9, or contain underscores and dashes, with a maximum length of 64."""

    json_schema: JSONSchema | RawResponseSchema
    """The schema for the response format, described as a JSON Schema object."""

    description: Optional[str] = Field(default=None)
    """A description of what the response format is for, used by the model to determine how to respond in the format."""

    strict: Optional[bool] = Field(default=None)
    """Whether to enable strict schema adherence when generating the output. If set to true, the model will always follow the exact schema defined in the schema field.
    OpenAI and Mistral only."""


class AnthropicCacheControl(BaseModel):
    """Anthropic prompt cache control."""

    model_config = {'extra': 'forbid'}

    type: Literal['ephemeral'] = Field(default='ephemeral')
    """Anthropic cache type."""

    ttl: Optional[Literal['5m', '1h']] = Field(default=None)
    """Optional cache time-to-live."""


class GenerateConfig(BaseModel):
    """Model generation options."""

    model_config = {'extra': 'allow'}

    timeout: Optional[float] = Field(default=None)
    """Request timeout (in seconds)."""

    retries: Optional[int] = Field(default=5)
    """Number of attempts (including the first) for the request. Only supported by OpenAI compatible models."""

    retry_interval: Optional[int] = Field(default=10)
    """Base retry interval in seconds. OpenAI-compatible chat requests use exponential backoff
    capped at 60 seconds, with numeric Retry-After headers as a minimum wait even when this
    interval is zero. Total outer-retry sleeping time is limited to 300 seconds.
    """

    retry_status_codes: Optional[List[int]] = Field(default=None)
    """HTTP status codes to retry even when the OpenAI SDK raises an error class that is
    normally non-retryable (e.g. ``[400]`` for gateways that report a transient backend
    failure as HTTP 400). Errors that ``openai_handle_bad_request`` degrades to
    ``model_length`` / ``content_filter`` are still not retried. Only supported by
    OpenAI-compatible chat completions requests; default ``None`` keeps the existing
    classification.
    """

    batch_size: Optional[int] = Field(default=None)
    """Maximum number of concurrent connections to the Model API, or batch size for generation.

    Internal field — synced from :class:`TaskConfig.eval_batch_size` during task
    initialization. Setting it directly in ``generation_config`` has no effect
    because :meth:`TaskConfig._post_init_generation_config` overwrites it with
    ``eval_batch_size``. Use ``--eval-batch-size`` instead.
    """

    stream: Optional[bool] = Field(default=None)
    """Whether to stream the response (default is model specific)."""

    max_tokens: Optional[int] = Field(default=None)
    """The maximum number of tokens that can be generated in the completion (default is model specific)."""

    top_p: Optional[float] = Field(default=None)
    """An alternative to sampling with temperature, called nucleus sampling, where the model considers the results of the tokens with top_p probability mass."""

    temperature: Optional[float] = Field(default=None)
    """What sampling temperature to use, between 0 and 2. Higher values like 0.8 will make the output more random, while lower values like 0.2 will make it more focused and deterministic."""

    stop_seqs: Optional[List[str]] = Field(default=None)
    """Sequences where the API will stop generating further tokens. The returned text will not contain the stop sequence."""

    frequency_penalty: Optional[float] = Field(default=None)
    """Number between -2.0 and 2.0. Positive values penalize new tokens based on their existing frequency in the text so far, decreasing the model's likelihood to repeat the same line verbatim. OpenAI, Google, Grok, Groq, vLLM, and SGLang only."""

    presence_penalty: Optional[float] = Field(default=None)
    """Number between -2.0 and 2.0. Positive values penalize new tokens based on whether they appear in the text so far, increasing the model's likelihood to talk about new topics. OpenAI, Google, Grok, Groq, vLLM, and SGLang only."""

    repetition_penalty: Optional[float] = Field(default=None)
    """Exponential penalty applied to existing tokens in the generated text. 1.0 means no penalty. OpenAI, HuggingFace, and vLLM only."""

    logit_bias: Optional[Dict[int, float]] = Field(default=None)
    """Map token Ids to an associated bias value from -100 to 100 (e.g. "42=10,43=-10"). OpenAI, Grok, Grok, and vLLM only."""

    seed: Optional[int] = Field(default=None)
    """Random seed. OpenAI, Google, Mistral, Groq, HuggingFace, and vLLM only."""

    do_sample: Optional[bool] = Field(default=None)
    """Whether to use sampling; use greedy decoding otherwise. Only transformers models support this parameter."""

    top_k: Optional[int] = Field(default=None)
    """Randomly sample the next word from the top_k most likely next words. Anthropic, Google, HuggingFace, vLLM, and SGLang only."""

    n: Optional[int] = Field(default=None)
    """How many chat completion choices to generate for each input message. OpenAI, Grok, Google, TogetherAI, vLLM, and SGLang only."""

    logprobs: Optional[bool] = Field(default=None)
    """Return log probabilities of the output tokens. OpenAI, Grok, TogetherAI, Huggingface, llama-cpp-python, vLLM, and SGLang only."""

    top_logprobs: Optional[int] = Field(default=None)
    """Number of most likely tokens (0-20) to return at each token position, each with an associated log probability. OpenAI, Grok, Huggingface, vLLM, and SGLang only."""

    parallel_tool_calls: Optional[bool] = Field(default=None)
    """Whether to enable parallel function calling during tool use (defaults to True). OpenAI and Groq only."""

    reasoning_effort: Optional[str] = Field(default=None)
    """Constrains effort on reasoning for reasoning models, passed through to the provider as-is.

    Not validated client-side: the accepted values are provider- and model-specific and keep
    expanding (OpenAI alone documents `none`, `minimal`, `low`, `medium`, `high`, `xhigh` and
    `max`, each supported by a different subset of models), and OpenAI-compatible servers such
    as vLLM and SGLang define their own. An unsupported value is rejected by the server rather
    than by this schema.
    """

    reasoning_tokens: Optional[int] = Field(default=None)
    """Maximum number of tokens to use for reasoning. Anthropic Claude models only."""

    anthropic_cache_control: Optional[AnthropicCacheControl] = Field(default=None)
    """Anthropic prompt cache control. Set to ``{"type": "ephemeral"}`` to enable prompt caching."""

    anthropic_cache_strategy: Literal['evaluation', 'recent_messages'] = Field(default='evaluation')
    """Anthropic prompt cache breakpoint placement strategy.

    ``evaluation`` caches stable evaluation prefixes such as tools, system prompts, and few-shot examples.
    ``recent_messages`` caches stable agent prefixes and the growing multi-turn conversation history.
    """

    reasoning_summary: Optional[Literal['concise', 'detailed', 'auto']] = Field(default=None)
    """Provide summary of reasoning steps (defaults to no summary). Use 'auto' to access the most detailed summarizer available for the current model. OpenAI reasoning models only."""

    reasoning_history: Optional[Literal['none', 'think_tag', 'reasoning_field']] = Field(default=None)
    """How to encode prior-turn ``reasoning_content`` in multi-turn requests sent to OpenAI-compatible servers.

    When ``None`` (default), treated as ``'reasoning_field'`` at consumption time.

    - ``'none'``: strip reasoning entirely from multi-turn history. Required for
      DeepSeek R1 (legacy ``deepseek-reasoner``), which forbids ``reasoning_content``
      in request messages. Safest cross-provider choice when reasoning continuity
      is not needed.
    - ``'think_tag'``: embed reasoning as ``<think>...</think>`` in the content
      string. Pre-fix behavior; use for providers that consume ``<think>`` tags
      inline (e.g., legacy Together/Groq deployments).
    - ``'reasoning_field'``: pass ``reasoning_content`` as a top-level field on
      each assistant message, with content kept clean (no ``<think>`` tag).
      Required for DeepSeek V4 thinking mode; recommended for Qwen3 thinking and
      any provider following the modern OpenAI-compatible reasoning protocol.
    """

    response_schema: Optional[ResponseSchema] = Field(default=None)
    """Request a response format as JSONSchema (output should still be validated). OpenAI, Google, and Mistral only."""

    extra_body: Optional[Dict[str, Any]] = Field(default=None)
    """Extra body to be sent with requests to OpenAI compatible servers. OpenAI, vLLM, and SGLang only."""

    extra_query: Optional[Dict[str, Any]] = Field(default=None)
    """Extra query parameters to be sent with requests to OpenAI- or Anthropic-compatible servers."""

    extra_headers: Optional[Dict[str, Any]] = Field(default=None)
    """Extra headers to be sent with requests to OpenAI- or Anthropic-compatible servers."""

    height: Optional[int] = Field(default=None)
    """Image height for image generation model only"""

    width: Optional[int] = Field(default=None)
    """Image width for image generation model only"""

    num_inference_steps: Optional[int] = Field(default=None)
    """Number of inference steps for image generation model only"""

    guidance_scale: Optional[float] = Field(default=None)
    """Guidance scale for image generation model only"""

    @model_validator(mode='before')
    @classmethod
    def reject_legacy_anthropic_cache_config(cls, data: Any) -> Any:
        if isinstance(data, dict) and 'anthropic_content_cache_control' in data:
            raise ValueError(
                '`anthropic_content_cache_control` has been replaced by `anthropic_cache_control`. '
                'Use `anthropic_cache_strategy` to choose breakpoint placement.'
            )
        return data

    @field_validator('extra_headers', mode='after')
    @classmethod
    def _validate_extra_headers(cls, value: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        return secretize_auth_headers(value)

    def merge(self, other: 'GenerateConfig') -> 'GenerateConfig':
        """Merge another model configuration into this one.

        Args:
           other (GenerateConfig):
              Configuration to merge.

        Returns:
           Merged configuration.
        """
        config = deepcopy(self)
        # Only fields the caller actually set: a per-call config's defaults (e.g. retries=5) must not
        # overwrite the user's generation_config.
        for key in other.model_fields_set & set(self.__class__.model_fields):
            value = getattr(other, key, None)
            if value is not None:
                setattr(config, key, value)
        if other.model_extra:
            config.model_extra.update(other.model_extra)
        return config

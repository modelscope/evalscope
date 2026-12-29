"""Validated configuration for optional external metrics collection."""

import argparse
import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union
from urllib.parse import urlsplit, urlunsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SecretStr,
    SerializeAsAny,
    field_validator,
    model_validator,
)


class MonitorFailure(RuntimeError):
    """A monitoring failure that the user explicitly requested to abort on."""


class MetricSelection(BaseModel):
    """Select complete metric families or exact sample names."""

    model_config = ConfigDict(extra='forbid', hide_input_in_errors=True)
    families: List[str] = Field(default_factory=list)
    samples: List[str] = Field(default_factory=list)

    @model_validator(mode='after')
    def validate_selection(self) -> 'MetricSelection':
        if not self.families and not self.samples:
            raise ValueError('Select at least one metric family or sample')
        if any(not name.strip() for name in self.families + self.samples):
            raise ValueError('Metric names cannot be empty')
        return self


class MonitorSourceConfig(BaseModel):
    """One Prometheus/OpenMetrics HTTP endpoint."""

    model_config = ConfigDict(extra='forbid', hide_input_in_errors=True)
    url: Optional[str] = None
    metrics: Union[Literal['*'], List[str], MetricSelection]
    interval_s: Optional[float] = Field(default=None, gt=0, le=3600, allow_inf_nan=False)
    timeout_s: Optional[float] = Field(default=None, gt=0, le=30, allow_inf_nan=False)
    match_labels: Dict[str, List[str]] = Field(default_factory=dict)
    exposition_format: Literal['auto', 'prometheus', 'openmetrics'] = 'auto'
    _authorization: Optional[SecretStr] = PrivateAttr(default=None)

    def runtime_headers(self) -> Dict[str, str]:
        """Expose runtime-only authentication without serializing credentials."""
        return {'Authorization': self._authorization.get_secret_value()} if self._authorization else {}

    @field_validator('url')
    @classmethod
    def validate_url(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return value
        if any(ord(character) <= 32 or ord(character) == 127 for character in value):
            raise ValueError('Metrics URLs must not contain whitespace or control characters')
        parsed = urlsplit(value)
        try:
            parsed.port
        except ValueError as exc:
            raise ValueError('Metrics URL port must be between 0 and 65535') from exc
        if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError('Expected an HTTP(S) URL without embedded credentials')
        if parsed.query or parsed.fragment:
            raise ValueError('Metrics URLs must not contain query parameters or fragments; use header authentication')
        return value

    @model_validator(mode='after')
    def validate_filters(self) -> 'MonitorSourceConfig':
        if isinstance(self.metrics, list) and (not self.metrics or any(not item.strip() for item in self.metrics)):
            raise ValueError('metrics must not be empty')
        if any(not key or not values for key, values in self.match_labels.items()):
            raise ValueError('Label selectors must contain a name and candidate values')
        return self


class VLLMMonitorSourceConfig(MonitorSourceConfig):
    """Use the inference origin and authentication unless explicitly overridden."""

    inherit_api_key: bool = True


class SGLangMonitorSourceConfig(VLLMMonitorSourceConfig):
    """Reuse inference-origin discovery and private authentication for SGLang."""

    exposition_format: Literal['auto', 'prometheus', 'openmetrics'] = 'prometheus'


def same_origin(first: str, second: str) -> bool:
    """Compare HTTP origins including effective ports."""

    def origin(url: str) -> tuple:
        parsed = urlsplit(url)
        return parsed.scheme.lower(), parsed.hostname, parsed.port or (443 if parsed.scheme == 'https' else 80)

    return origin(first) == origin(second)


class MonitorNodeConfig(BaseModel):
    """One named machine and its optional metrics endpoints."""

    model_config = ConfigDict(extra='forbid', hide_input_in_errors=True)
    name: str = Field(min_length=1, max_length=128)
    dcgm: Optional[str] = None
    npu: Optional[str] = None
    node: Optional[str] = None
    vllm: Optional[Union[str, List[str]]] = None
    sglang: Optional[Union[str, List[str]]] = None

    @field_validator('name')
    @classmethod
    def validate_name(cls, value: str) -> str:
        if value != value.strip() or any(ord(c) < 32 or ord(c) == 127 for c in value):
            raise ValueError('Node names must not contain surrounding whitespace or control characters')
        return value

    @field_validator('dcgm', 'npu', 'node', mode='before')
    @classmethod
    def validate_endpoint(cls, value: Optional[str]) -> Optional[str]:
        if value == '':
            return None
        if value is not None and not isinstance(value, str):
            raise ValueError('Metrics endpoints must be URLs, null, or empty strings')
        return MonitorSourceConfig.validate_url(value)

    @field_validator('vllm', 'sglang', mode='before')
    @classmethod
    def validate_engine_endpoint(cls, value: Any) -> Any:
        if isinstance(value, list):
            if not value:
                return None
            if any(not isinstance(url, str) or not url for url in value):
                raise ValueError('Engine endpoint lists require nonempty URLs')
            return [cls.validate_endpoint(url) for url in value]
        return cls.validate_endpoint(value)

    @model_validator(mode='after')
    def require_endpoint(self) -> 'MonitorNodeConfig':
        if not any(getattr(self, name) for name in ('dcgm', 'npu', 'node', 'vllm', 'sglang')):
            raise ValueError('Each node requires at least one metrics endpoint')
        return self


class MonitorTarget(BaseModel):
    """Resolved runtime identity; raw exporter labels remain independent."""

    target_id: str
    source_type: Literal['dcgm', 'npu', 'node', 'vllm', 'sglang']
    node_name: Optional[str] = None
    config: SerializeAsAny[MonitorSourceConfig]


class MonitorConfig(BaseModel):
    """Per-stage collection settings; omission disables collection."""

    model_config = ConfigDict(extra='forbid', hide_input_in_errors=True)
    interval_s: float = Field(default=1, gt=0, le=3600, allow_inf_nan=False)
    timeout_s: float = Field(default=2, gt=0, le=30, allow_inf_nan=False)
    on_error: Literal['warn', 'fail'] = 'warn'
    missing_metric: Literal['warn', 'fail'] = 'warn'
    dcgm: Optional[MonitorSourceConfig] = None
    npu: Optional[MonitorSourceConfig] = None
    node: Optional[MonitorSourceConfig] = None
    vllm: Optional[VLLMMonitorSourceConfig] = None
    sglang: Optional[SGLangMonitorSourceConfig] = None
    nodes: List[MonitorNodeConfig] = Field(default_factory=list)
    _inference_url: Optional[str] = PrivateAttr(default=None)
    _authorization: Optional[SecretStr] = PrivateAttr(default=None)

    def resolve(self, inference_url: str, authorization: Optional[Union[str, SecretStr]] = None) -> 'MonitorConfig':
        """Resolve inference metrics and inherit credentials only for the same origin."""
        result = self.model_copy(deep=True)
        result._inference_url = inference_url
        result._authorization = (
            authorization
            if isinstance(authorization, SecretStr)
            else SecretStr(authorization)
            if authorization
            else None
        )
        for name in ('vllm', 'sglang'):
            source = getattr(result, name)
            if source is None:
                continue
            source._authorization = None
            if source.url is None and not any(getattr(node, name) for node in self.nodes):
                parsed = urlsplit(inference_url)
                source.url = urlunsplit((parsed.scheme, parsed.netloc, '/metrics', '', ''))
                source = type(source).model_validate(source.model_dump())
                setattr(result, name, source)
            if source.url and source.inherit_api_key and authorization and same_origin(inference_url, source.url):
                source._authorization = (
                    authorization if isinstance(authorization, SecretStr) else SecretStr(authorization)
                )
        return result

    def sources(self) -> Dict[str, MonitorSourceConfig]:
        """Return enabled endpoints in a stable order."""
        return {
            name: source
            for name in ('dcgm', 'npu', 'node', 'vllm', 'sglang')
            if (source := getattr(self, name)) is not None
        }

    def targets(self) -> Dict[str, MonitorTarget]:
        """Expand machine endpoints and collect a default engine only once."""
        result = {}
        for name, template in self.sources().items():
            explicit = []
            for node in self.nodes:
                value = getattr(node, name)
                if value:
                    explicit.extend((node.name, url) for url in (value if isinstance(value, list) else [value]))
            if not explicit:
                if name in ('dcgm', 'node', 'npu') and self.nodes:
                    continue
                explicit = [(None, template.url)]
            for node_name, url in explicit:
                source = template.model_copy(deep=True)
                source.url = url
                source._authorization = None
                if name in ('vllm', 'sglang') and source.url and self._inference_url:
                    if source.inherit_api_key and self._authorization and same_origin(self._inference_url, source.url):
                        source._authorization = self._authorization
                target_id = (
                    name
                    if node_name is None
                    else str(uuid.uuid5(uuid.NAMESPACE_URL, json.dumps([node_name, name, url])))
                )
                result[target_id] = MonitorTarget(
                    target_id=target_id, source_type=name, node_name=node_name, config=source
                )
        return result

    @model_validator(mode='after')
    def require_source(self) -> 'MonitorConfig':
        if not self.sources():
            raise ValueError('monitor requires at least one of dcgm, npu, node, vllm, sglang')
        if len({node.name for node in self.nodes}) != len(self.nodes):
            raise ValueError('Node names must be unique')
        endpoints = set()
        for node in self.nodes:
            for name in ('dcgm', 'npu', 'node', 'vllm', 'sglang'):
                url = getattr(node, name)
                if not url:
                    continue
                template = getattr(self, name)
                if template is None:
                    raise ValueError(f'Node endpoint requires top-level {name} metrics selection')
                for endpoint in url if isinstance(url, list) else [url]:
                    parsed = urlsplit(endpoint)
                    key = (
                        name,
                        parsed.scheme,
                        parsed.hostname,
                        parsed.port or (443 if parsed.scheme == 'https' else 80),
                        parsed.path or '/',
                    )
                    if key in endpoints:
                        raise ValueError(f'Duplicate {name} endpoint')
                    endpoints.add(key)
                if template.url is not None:
                    raise ValueError(f'Use either a top-level {name} URL or nodes endpoints, not both')
        if self.nodes:
            if any(source.url for name, source in self.sources().items() if name in ('dcgm', 'npu', 'node')):
                raise ValueError('Hardware URLs belong inside nodes when nodes are configured')
            if not self.targets():
                raise ValueError('No enabled metrics targets')
        elif any(source.url is None for name, source in self.sources().items() if name not in ('vllm', 'sglang')):
            raise ValueError('dcgm, npu and node require an explicit url')
        return self


def parse_monitor(value: str) -> Dict[str, Any]:
    """Read an inline JSON object or a JSON file (optionally prefixed with @)."""
    try:
        text = value.strip()
        if not text.startswith('{'):
            text = Path(text.removeprefix('@')).read_text(encoding='utf-8-sig')
        parsed = json.loads(text)
        return MonitorConfig.model_validate(parsed).model_dump(mode='json', exclude_none=True)
    except (OSError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f'Invalid --monitor configuration: {exc}') from exc

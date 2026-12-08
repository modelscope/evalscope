"""Validated contract for externally generated business-agent eval sets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

RUNTIME_CHECKS_KEY = 'runtime_checks'
SNAPSHOT_FINGERPRINT_KEY = 'snapshot_fingerprint'
RUN_ID_KEY = 'run_id'
AGENT_CAPABILITY_KEY = 'agent_capability'
AGENT_STATE_KEY = 'agent_state'


class RubricCriterion(BaseModel):
    """One rubric criterion; the Judge returns one verdict for each."""

    model_config = ConfigDict(extra='forbid')

    id: str = Field(min_length=1)
    criterion: str
    weight: float = Field(default=1.0, ge=0)
    must_pass: bool = False
    evidence_requirement: Literal['answer', 'outcome', 'process'] = 'answer'


class CheckSpec(BaseModel):
    """One read-only end-state check and the value it expects."""

    model_config = ConfigDict(extra='forbid')

    id: str = Field(min_length=1)
    type: Literal['file_exists', 'file_content', 'http', 'http_json', 'sqlite', 'json_path']
    path: str = ''
    contains: str | None = None
    method: Literal['GET', 'HEAD'] = 'GET'
    url: str = ''
    expect_status: int = 200
    dsn: str = ''
    query: str = ''
    json_path: str = ''
    expect: Any = None

    @model_validator(mode='after')
    def _validate_fields(self) -> 'CheckSpec':
        if self.type in {'file_exists', 'file_content', 'json_path'} and not self.path:
            raise ValueError(f'{self.type} check requires path')
        if self.type == 'file_content' and self.contains is None:
            raise ValueError('file_content check requires contains')
        if self.type == 'json_path' and not self.json_path:
            raise ValueError('json_path check requires json_path')
        if self.type == 'http' and not self.url:
            raise ValueError('http check requires url')
        if self.type == 'http_json' and (not self.url or not self.json_path):
            raise ValueError('http_json check requires url and json_path')
        if self.type in {'http', 'http_json'}:
            parsed = urlsplit(self.url)
            if parsed.scheme not in {'http', 'https'} or not parsed.hostname:
                raise ValueError(f'{self.type} check requires an http(s) url')
            try:
                parsed.port
            except ValueError as exc:
                raise ValueError(f'{self.type} check has an invalid port') from exc
        if self.type == 'http_json' and self.method != 'GET':
            raise ValueError('http_json check must use GET')
        if self.type == 'sqlite' and (not self.dsn or not self.query):
            raise ValueError('sqlite check requires dsn and query')
        return self


class MessageSpec(BaseModel):
    """One user turn of an optional multi-turn script."""

    model_config = ConfigDict(extra='forbid')

    role: Literal['user'] = 'user'
    content: str


class TraceConfig(BaseModel):
    """Trace delivery contract.

    `auto` uses inline steps when the Agent returns them, `inline` requires them,
    and `none` disables trace evidence.
    """

    model_config = ConfigDict(extra='forbid')

    mode: Literal['auto', 'inline', 'none'] = 'auto'


class ExecSpec(BaseModel):
    """How EvalScope calls the business Agent for one task."""

    model_config = ConfigDict(extra='forbid')

    agent_url_env: str = 'EVAL_AGENT_URL'
    reset_url: str = ''
    trace: TraceConfig = Field(default_factory=TraceConfig)


class ProjectEvalRunConfig(BaseModel):
    """Adapter view of `dataset_args.project_eval`.

    Only the adapter-owned keys are read. Framework loader keys such as
    `local_path` and `filters` are handled by the standard dataset loader and
    are intentionally ignored here.
    """

    model_config = ConfigDict(extra='ignore')

    agent_url: str = ''


class Material(BaseModel):
    """One source material supplied by the external generator."""

    model_config = ConfigDict(extra='forbid')

    path: str = Field(min_length=1)


class EvalTask(BaseModel):
    """One externally generated business-agent eval task.

    `question` is required; `messages` are an optional multi-turn supplement.
    `version`, `source_refs`, `origin` and `materials` are provenance fields
    validated for the external generator; execution does not read them.
    """

    model_config = ConfigDict(extra='forbid')

    id: str = Field(min_length=1)
    version: int = Field(default=1, ge=1)
    question: str = Field(min_length=1)
    system: str = ''
    messages: list[MessageSpec] = Field(default_factory=list)
    reference_answer: str = ''
    expected_facts: list[str] = Field(default_factory=list)
    forbidden_facts: list[str] = Field(default_factory=list)
    rubric: list[RubricCriterion] = Field(min_length=1)
    checks: list[CheckSpec] = Field(default_factory=list)
    exec: ExecSpec = Field(default_factory=ExecSpec)
    pass_threshold: float = Field(default=0.6, ge=0, le=1)
    source_refs: list[str] = Field(default_factory=list)
    origin: Literal['fact', 'inference'] = 'fact'
    materials: list[Material] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode='after')
    def _validate_unique_ids(self) -> 'EvalTask':
        rubric_ids = [criterion.id for criterion in self.rubric]
        if len(set(rubric_ids)) != len(rubric_ids):
            raise ValueError('rubric ids must be unique')
        check_ids = [check.id for check in self.checks]
        if len(set(check_ids)) != len(check_ids):
            raise ValueError('check ids must be unique')
        return self


__all__ = [
    'AGENT_CAPABILITY_KEY',
    'AGENT_STATE_KEY',
    'SNAPSHOT_FINGERPRINT_KEY',
    'CheckSpec',
    'EvalTask',
    'ExecSpec',
    'Material',
    'MessageSpec',
    'ProjectEvalRunConfig',
    'RUNTIME_CHECKS_KEY',
    'RUN_ID_KEY',
    'RubricCriterion',
    'TraceConfig',
]

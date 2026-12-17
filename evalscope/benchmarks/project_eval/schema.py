"""Read-only contract for externally generated business-agent eval sets.

The harness owns the business state and the checks that read it; EvalScope defines the JSONL
task contract, the result the harness reports back, and the digest binding the two.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

RUNTIME_CHECKS_KEY = 'runtime_checks'
SNAPSHOT_FINGERPRINT_KEY = 'snapshot_fingerprint'
RUN_ID_KEY = 'run_id'


class CheckSpec(BaseModel):
    """One end-state check, forwarded verbatim; only ``id`` is read, to match the results."""

    model_config = ConfigDict(extra='allow')

    id: str = Field(min_length=1)


class MessageSpec(BaseModel):
    model_config = ConfigDict(extra='forbid')

    role: Literal['user'] = 'user'
    content: str


class EvalTask(BaseModel):
    """One JSONL row: what to ask the Agent and what end state to verify."""

    model_config = ConfigDict(extra='forbid')

    id: str = Field(min_length=1)
    version: int = Field(default=1, ge=1)
    question: str = Field(min_length=1)
    system: str = ''
    messages: list[MessageSpec] = Field(default_factory=list)
    reference_answer: str = ''
    checks: list[CheckSpec] = Field(default_factory=list)
    agent_url_env: str = 'EVAL_AGENT_URL'
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode='after')
    def _unique_check_ids(self) -> 'EvalTask':
        ids = [check.id for check in self.checks]
        if len(set(ids)) != len(ids):
            raise ValueError('check ids must be unique')
        return self


class CheckResult(BaseModel):
    """One check result. ``unavailable`` (not collected) is not ``failed`` (confirmed)."""

    model_config = ConfigDict(extra='forbid')

    check_id: str
    status: Literal['passed', 'failed', 'unavailable']
    evidence: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


def snapshot_fingerprint(task: EvalTask, agent_url: str = '') -> str:
    """Digest of what decides a task's outcome, so a saved result cannot outlive its definition.

    Covers everything execution reads, including the resolved ``agent_url``: pointing a cached
    run at a different Agent must re-execute instead of replaying another Agent's evidence.
    Fields execution never reads (`metadata`, `reference_answer`, and `question` once
    `messages` are sent) are excluded.
    """
    excluded = {'metadata', 'reference_answer'} | ({'question'} if task.messages else set())
    definition = task.model_dump(mode='json', exclude=excluded)
    definition['agent_url'] = agent_url
    canonical = json.dumps(definition, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def saved_checks(metadata: dict[str, Any] | None) -> list[CheckResult] | None:
    """Load the check results saved with a prediction, or None when they are unusable."""
    records = metadata.get(RUNTIME_CHECKS_KEY) if isinstance(metadata, dict) else None
    if not isinstance(records, list):
        return None
    try:
        return [CheckResult.model_validate(record) for record in records]
    except ValidationError:
        return None

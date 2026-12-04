"""Typed end-state evidence for externally generated eval tasks.

The business test harness owns the state and the checks that read it. EvalScope only
defines the result contract, validates what comes back, and binds it to the eval-set
snapshot that produced it.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .schema import RUNTIME_CHECKS_KEY, EvalTask


class CheckResult(BaseModel):
    """One end-state check result reported by the harness.

    ``unavailable`` means the harness could not collect the evidence, which is not the
    same as ``failed``: a failed check is a confirmed negative outcome, while unavailable
    evidence leaves the task unresolved.
    """

    model_config = ConfigDict(extra='forbid')

    check_id: str
    status: Literal['passed', 'failed', 'unavailable']
    evidence: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


def snapshot_fingerprint(task: EvalTask) -> str:
    """Stable digest of one task's definition, as far as execution is concerned.

    Saved predictions and reviews belong to the eval-set snapshot they were produced from.
    Any change to the task — question, version, rubric, checks — invalidates the cached
    result, so a stale answer can never be reported as the current definition's outcome.

    ``metadata`` is excluded: it carries generator provenance that execution never reads,
    so editing a note there must not force an already-recorded run to execute again.
    """
    definition = task.model_dump(mode='json', exclude={'metadata'})
    canonical = json.dumps(definition, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def saved_checks_from_metadata(metadata: dict[str, Any] | None) -> list[CheckResult] | None:
    """Load the checks saved with a prediction, or None when they are unusable."""
    records = metadata.get(RUNTIME_CHECKS_KEY) if isinstance(metadata, dict) else None
    if not isinstance(records, list):
        return None
    try:
        return [CheckResult.model_validate(record) for record in records]
    except ValidationError:
        return None


__all__ = [
    'CheckResult',
    'saved_checks_from_metadata',
    'snapshot_fingerprint',
]

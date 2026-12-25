"""Typed responses for the dashboard. OTLP has its own wire response."""

from typing import Any

from .common import ApiResponseModel
from .reports import AgentTrace, ChatMessage


class TraceSummary(ApiResponseModel):
    """One source record available for review."""

    key: str
    source: str
    trace_id: str
    attempt: str | None
    spans: int
    execution: dict[str, str | None] | None = None


class TraceListResponse(ApiResponseModel):
    """Available records in this service's trace store."""

    records: list[TraceSummary]


class TraceDetailResponse(ApiResponseModel):
    """Selected record with its original parent relationships."""

    version: str
    nodes: list[dict[str, Any]]
    agent_trace: AgentTrace | None = None
    messages: list[ChatMessage] | None = None


class TraceScoreResponse(ApiResponseModel):
    """Frozen evidence ID and independent recorded evaluation results."""

    snapshot: str
    reports: dict[str, Any]

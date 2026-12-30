from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict


class ApiResponseModel(BaseModel):
    """Strict base model for JSON responses consumed by the bundled Web UI."""

    model_config = ConfigDict(extra='forbid', populate_by_name=True)


class ConfigResponse(ApiResponseModel):
    outputs_root: str
    version: str
    allow_result_deletion: bool = False


class DataFrameResponse(ApiResponseModel):
    columns: list[str]
    data: list[Dict[str, Any]]


class LogResponse(ApiResponseModel):
    text: str
    head_line: int
    tail_line: int
    total_lines: int


class TaskStatusResponse(ApiResponseModel):
    status: str
    task_id: str


class TaskConfigSummary(ApiResponseModel):
    model_id: Optional[str] = None
    sandbox_engine: Optional[str] = None
    e2b_provider: Optional[Literal['official', 'aliyun', 'custom']] = None
    agent_mode: Optional[str] = None
    agent_max_steps: Optional[int | Dict[str, int]] = None
    agent_framework: Optional[str] = None
    judge_strategy: Optional[str] = None
    judge_models: Optional[List[str]] = None
    datasets: Optional[List[str]] = None
    limit: Optional[float] = None
    limit_mode: Optional[Literal['count', 'percent', 'all']] = None
    eval_batch_size: Optional[int] = None
    repeats: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    api: Optional[str] = None
    dataset: Optional[str] = None
    parallel: Optional[int | List[int]] = None
    number: Optional[int | List[int]] = None
    rate: Optional[float | List[float]] = None
    max_tokens: Optional[int | List[int]] = None
    min_tokens: Optional[int] = None
    max_prompt_length: Optional[int | List[int]] = None
    min_prompt_length: Optional[int | List[int]] = None


class ActiveTaskInfo(ApiResponseModel):
    """Display identity of a task whose subprocess is currently registered."""

    task_id: str
    kind: str  # 'eval' or 'perf'
    model: str = ''
    endpoint: Optional[str] = None  # sanitized host[:port]
    alias: Optional[str] = None
    started_at: str = ''
    percent: Optional[float] = None
    status: Literal['preparing', 'running', 'finalizing', 'completed', 'stopped', 'error', 'unknown'] = 'running'
    config: Optional[TaskConfigSummary] = None
    report_url: Optional[str] = None
    html_report_url: Optional[str] = None


class ListActiveTasksResponse(ApiResponseModel):
    tasks: List[ActiveTaskInfo]
    total: int


class ListRecentTasksResponse(ApiResponseModel):
    tasks: List[ActiveTaskInfo]


class ProgressResponse(ApiResponseModel):
    """Progress tracker payload with stable fields and tracker-specific metadata."""

    model_config = ConfigDict(extra='allow')

    percent: float
    current_step: Optional[str] = None
    status: Optional[str] = None

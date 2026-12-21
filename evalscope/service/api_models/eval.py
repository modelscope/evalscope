from typing import Any, Dict, List, Literal, Optional

from pydantic import Field

from .common import ApiResponseModel


class BenchmarkOptions(ApiResponseModel):
    inference: str
    modes: List[str]
    strategy: str | None
    steps: int | None
    owns_environment: bool
    scoring: str
    judge_requirements: Dict[str, Literal['required', 'inactive', 'conflict']]
    grader_defaults: Dict[str, str | int] | None = None
    sandbox_template_pattern: str | None = None
    fixed_agent_fields: List[str]
    single_judge: bool
    e2b_official_only: bool = False
    sandbox_default_fields: List[str] | None = None
    position_swap: bool
    swap_default: bool


class BenchmarkSelection(ApiResponseModel):
    environments: Dict[str, List[str]]
    dataset_environments: Dict[str, List[str]]
    benchmarks: Dict[str, BenchmarkOptions] = Field(default_factory=dict)


class EvalOptionsResponse(BenchmarkSelection):
    datasets: List[str]
    group_fields: Dict[str, List[str]]
    generation_fields: Dict[str, List[str]] | None = None
    runners: List[str] | None = None
    strategies: List[str] | None = None
    tools: List[str] | None = None
    agent_environments: List[str] | None = None


class EvalPreviewResponse(ApiResponseModel):
    model: str
    model_id: str
    eval_type: str
    datasets: List[str]
    limit: int | float | None
    repeats: int
    eval_batch_size: int
    environment: str | None
    generation_config: Dict[str, str | int | float | bool]
    settings: Dict[str, int | str | bool | None]
    supplied: List[str] | None = None


class EvalInvokeResponse(ApiResponseModel):
    status: Literal['ok', 'completed', 'error', 'stopped']
    task_id: str
    result: Any = None
    table: Optional[str] = None
    error: Optional[str] = None


class BenchmarkDescriptionLocale(ApiResponseModel):
    full: str
    sections: Dict[str, str]


class BenchmarkDescription(ApiResponseModel):
    en: Optional[BenchmarkDescriptionLocale] = None
    zh: Optional[BenchmarkDescriptionLocale] = None


class BenchmarkEntry(ApiResponseModel):
    name: str
    pretty_name: str
    tags: List[str]
    category: Literal['llm', 'vlm', 'agent', 'aigc']
    subset_list: List[str]
    total_samples: int
    subset_sizes: Optional[List[int]] = None
    few_shot_num: int
    dataset_id: str
    paper_url: Optional[str] = None
    metrics: List[str]
    meta: Dict[str, Any]
    description: BenchmarkDescription


class BenchmarksResponse(ApiResponseModel):
    text: Optional[List[BenchmarkEntry]] = None
    multimodal: Optional[List[BenchmarkEntry]] = None
    agent: Optional[List[BenchmarkEntry]] = None
    aigc: Optional[List[BenchmarkEntry]] = None

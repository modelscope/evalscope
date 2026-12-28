from pydantic import BaseModel

from evalscope.api.metric import JudgeSummary
from evalscope.api.metric.semantics import MetricDisplayKind
from evalscope.report.report import ExecutionSummary

from .analysis import (
    ComparisonRequest,
    ComparisonResponse,
    DiagnosisResponse,
    DiagnosisRunRequest,
    SampleDiagnosesResponse,
)
from .common import (
    ActiveTaskInfo,
    ApiResponseModel,
    ConfigResponse,
    DataFrameResponse,
    ListActiveTasksResponse,
    ListRecentTasksResponse,
    LogResponse,
    ProgressResponse,
    TaskConfigSummary,
    TaskStatusResponse,
)
from .eval import BenchmarkEntry, BenchmarksResponse, EvalInvokeResponse, EvalOptionsResponse, EvalPreviewResponse
from .perf import (
    DeletePerfRunResponse,
    ListPerfRunsResponse,
    PerfDetailResponse,
    PerfOptionsResponse,
    PerfPreviewResponse,
    PerfRequestsResponse,
    PerfRunItem,
    PerfRunsListResponse,
    PerfRunSummary,
)
from .reports import (
    AnalysisResponse,
    ChatMessage,
    ContentBlock,
    DeleteReportResponse,
    JudgeAttempt,
    ListReportsGroupedResponse,
    ListReportsResponse,
    LoadReportResponse,
    MetricIdentity,
    MetricSemantics,
    PercentileStats,
    PerfMetrics,
    PredictionRow,
    PredictionScore,
    PredictionsResponse,
    PredictionToolCall,
    ReportData,
    ReportGroup,
    ReportMetric,
    ReportSummary,
    ValueRange,
)
from .traces import TraceDetailResponse, TraceListResponse, TraceScoreResponse


class WebApiContracts(BaseModel):
    """Schema-only root that keeps every public Web API type reachable for code generation."""

    trace_list_response: TraceListResponse
    trace_detail_response: TraceDetailResponse
    trace_score_response: TraceScoreResponse
    config_response: ConfigResponse
    comparison_request: ComparisonRequest
    comparison_response: ComparisonResponse
    diagnosis_response: DiagnosisResponse
    diagnosis_run_request: DiagnosisRunRequest
    sample_diagnoses_response: SampleDiagnosesResponse
    data_frame_response: DataFrameResponse
    log_response: LogResponse
    task_status_response: TaskStatusResponse
    progress_response: ProgressResponse
    eval_options_response: EvalOptionsResponse
    eval_preview_response: EvalPreviewResponse
    eval_invoke_response: EvalInvokeResponse
    benchmark_entry: BenchmarkEntry
    benchmarks_response: BenchmarksResponse
    report_data: ReportData
    report_summary: ReportSummary
    list_reports_response: ListReportsResponse
    report_group: ReportGroup
    list_reports_grouped_response: ListReportsGroupedResponse
    load_report_response: LoadReportResponse
    percentile_stats: PercentileStats
    perf_metrics: PerfMetrics
    content_block: ContentBlock
    tool_call: PredictionToolCall
    chat_message: ChatMessage
    judge_attempt: JudgeAttempt
    judge_summary: JudgeSummary
    prediction_score: PredictionScore
    prediction_row: PredictionRow
    predictions_response: PredictionsResponse
    delete_report_response: DeleteReportResponse
    analysis_response: AnalysisResponse
    perf_run_summary: PerfRunSummary
    list_perf_runs_response: ListPerfRunsResponse
    perf_options_response: PerfOptionsResponse
    perf_preview_response: PerfPreviewResponse
    perf_detail_response: PerfDetailResponse
    perf_run_item: PerfRunItem
    perf_runs_list_response: PerfRunsListResponse
    perf_requests_response: PerfRequestsResponse
    delete_perf_run_response: DeletePerfRunResponse
    active_task_info: ActiveTaskInfo
    list_active_tasks_response: ListActiveTasksResponse
    list_recent_tasks_response: ListRecentTasksResponse
    metric_identity: MetricIdentity
    metric_display_kind: MetricDisplayKind
    metric_semantics: MetricSemantics
    value_range: ValueRange
    report_metric: ReportMetric
    execution_summary: ExecutionSummary


__all__ = [
    'ActiveTaskInfo',
    'AnalysisResponse',
    'ApiResponseModel',
    'BenchmarkEntry',
    'BenchmarksResponse',
    'ConfigResponse',
    'DataFrameResponse',
    'DeletePerfRunResponse',
    'DeleteReportResponse',
    'EvalInvokeResponse',
    'EvalOptionsResponse',
    'EvalPreviewResponse',
    'ListActiveTasksResponse',
    'ListRecentTasksResponse',
    'ListPerfRunsResponse',
    'ListReportsGroupedResponse',
    'ListReportsResponse',
    'LoadReportResponse',
    'LogResponse',
    'PerfDetailResponse',
    'PerfOptionsResponse',
    'PerfPreviewResponse',
    'PerfRequestsResponse',
    'PerfRunsListResponse',
    'PredictionsResponse',
    'ProgressResponse',
    'TaskStatusResponse',
    'TaskConfigSummary',
    'WebApiContracts',
]

"""Blueprint for report browsing and data access.

Exposes the file-system report data through a REST API so that the
React SPA frontend can load reports, predictions and analyses without
direct filesystem access.
"""

import json
import mimetypes
import os
import shutil
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import plotly.express as px
import plotly.graph_objects as go
from flask import Blueprint, Response, jsonify, request, send_file
from flask.typing import ResponseReturnValue
from pydantic import ValidationError
from yaml import YAMLError

from evalscope.constants import PLOTLY_CDN_URL, PLOTLY_THEME
from evalscope.metrics.semantics import PrimaryMetricRef
from evalscope.report import ReportKey, ReportRef, get_data_frame, get_report_list
from evalscope.report.combinator import format_num_correct_for_display
from evalscope.report.data_frames import (
    get_acc_report_df,
    get_compare_report_df,
    get_comparison_quality_report_df,
    get_model_prediction,
    get_prediction_source_paths,
    get_quality_metric_df,
    get_quality_report_df,
    get_report_analysis,
    get_single_dataset_df,
    load_multi_report_groups,
    load_report_bundle,
    normalize_score,
    report_model_dir,
    scan_report_refs,
)
from evalscope.report.report import Report
from evalscope.report.visualization import (
    plot_multi_report_radar,
    plot_single_dataset_scores,
    plot_single_report_scores,
    plot_single_report_sunburst,
)
from evalscope.service.api_models import (
    AnalysisResponse,
    ComparisonRequest,
    ComparisonResponse,
    DataFrameResponse,
    DeleteReportResponse,
    ListReportsGroupedResponse,
    ListReportsResponse,
    LoadReportResponse,
    PredictionsResponse,
)
from evalscope.service.prediction_cache import prediction_etag
from evalscope.service.report_meta_cache import (
    Fingerprint,
    build_report_meta_cached,
    list_etag,
    prune_report_meta_cache,
    report_ref_fingerprint,
)
from evalscope.utils.io_utils import OutputsStructure
from evalscope.utils.logger import get_logger
from evalscope.utils.uri_utils import sanitize_endpoint, validate_http_endpoint

from ..responses import json_response
from ..utils import OUTPUT_DIR, active_task_ids, read_task_manifest, recorded_start_time, run_in_subprocess

if TYPE_CHECKING:
    from evalscope.analysis.compare import ComparisonDetails
    from evalscope.api.analysis import AnalysisReportConfig, SampleDiagnosis

logger = get_logger()

bp_reports = Blueprint('reports', __name__, url_prefix='/api/v1/reports')

_DEFAULT_ROOT = OUTPUT_DIR

# Allowed extensions for the media proxy (security: do not serve arbitrary files)
_MEDIA_EXTENSIONS = {
    # image
    '.jpg',
    '.jpeg',
    '.png',
    '.gif',
    '.webp',
    '.bmp',
    '.svg',
    '.ico',
    # video
    '.mp4',
    '.webm',
    '.ogg',
    '.ogv',
    '.mov',
    '.avi',
    '.mkv',
    # audio
    '.mp3',
    '.wav',
    '.flac',
    '.aac',
    '.m4a',
    '.opus',
}


@bp_reports.route('/media/file', methods=['GET'])
def serve_media_file() -> ResponseReturnValue:
    """Serve a local media file (image / audio / video) via HTTP.

    This proxy endpoint allows the browser to load server-side local file
    paths that are stored inside prediction records (e.g. video paths from
    MVBench datasets).

    Query params:
        path (str): Absolute path to the media file on the server.

    Security:
        - Only files with known media extensions are served.
        - The file must exist and be a regular file.
    """
    file_path = request.args.get('path', '').strip()
    if not file_path:
        return jsonify({'error': 'path parameter is required'}), 400

    # Normalise to absolute path and reject directory traversal
    file_path = os.path.realpath(file_path)

    ext = os.path.splitext(file_path)[1].lower()
    if ext not in _MEDIA_EXTENSIONS:
        return jsonify({'error': f'File type {ext!r} is not allowed'}), 403

    if not os.path.isfile(file_path):
        return jsonify({'error': 'File not found'}), 404

    mime_type, _ = mimetypes.guess_type(file_path)
    if mime_type is None:
        mime_type = 'application/octet-stream'

    return send_file(file_path, mimetype=mime_type)


def _root_path() -> str:
    # Priority: URL query param > app config (from --outputs CLI arg) > default
    from flask import current_app

    return request.args.get('root_path', current_app.config.get('OUTPUTS_ROOT') or _DEFAULT_ROOT)


def _match_radar_slots(fig: go.Figure, refs: List[ReportRef], theme: str) -> None:
    """Keep the first three comparison colours tied to selection order, even when a model has no plotted score."""
    colors = ('#6c57e8', '#0a8a6e', '#d97706') if theme == 'light' else ('#818cf8', '#34d399', '#fbbf24')
    for rank, (ref, color) in enumerate(zip(refs, colors)):
        for trace in fig.data:
            if trace.name in (ref.model_id, f'{ref.model_id} ({ref.run_id})'):
                trace.update(legendrank=rank, line_color=color, marker_color=color)


def _apply_chart_theme(fig: go.Figure, theme: str) -> None:
    """Apply the Web console theme to a generated Plotly figure."""
    template = 'plotly_white' if theme == 'light' else PLOTLY_THEME
    fig.update_layout(template=template, paper_bgcolor='rgba(0,0,0,0)', font_family='system-ui, sans-serif')
    if any(trace.type == 'scatterpolar' for trace in fig.data):
        # A side legend takes the space needed by the angular labels in narrow frames.
        fig.update_layout(
            polar_bgcolor='rgba(0,0,0,0)',
            polar_radialaxis_angle=45,
            legend=dict(orientation='h', x=0.5, xanchor='center', y=-0.13, yanchor='top'),
            margin=dict(l=88, r=88, t=24, b=54),
        )


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _df_to_records(df) -> list:
    """Convert a pandas DataFrame to a list of dicts, handling NaN."""
    if df is None or df.empty:
        return []
    return json.loads(df.to_json(orient='records', force_ascii=False, double_precision=15))


def _parse_path_ref(run_id: str, model_id: str) -> ReportRef:
    """Build a reference from URL path segments.

    Raises:
        ValidationError: when a segment is not a single, non-escaping name.
    """
    return ReportRef(run_id=run_id, model_id=model_id)


def _query_refs() -> List[ReportRef]:
    """Parse the repeated ``report={run_id}/{model_id}`` query parameter.

    Raises:
        ValueError: when a value is not a valid flat reference.
    """
    return [ReportRef.parse(value.strip()) for value in request.args.getlist('report') if value.strip()]


def _extract_timestamp(ref: ReportRef, root: str) -> str:
    """Return when the run started: its task manifest, its id, its directory name, or finally its mtime.

    The directory mtime changes when outputs are copied, restored or rewritten, so it is only a last resort.
    """
    run_dir = os.path.join(root, ref.run_id)
    recorded = recorded_start_time(ref.run_id, run_dir)
    if recorded:
        return recorded
    # Directory names typically look like "20260423_201338"
    for fmt in ('%Y%m%d_%H%M%S', '%Y%m%d'):
        try:
            return datetime.strptime(ref.run_id, fmt).isoformat()
        except ValueError:
            continue
    # Fall back to directory modification time
    if os.path.isdir(run_dir):
        return datetime.fromtimestamp(os.path.getmtime(run_dir)).isoformat()
    return ''


def _build_report_meta(ref: ReportRef, root: str) -> Optional[dict]:
    """Load a report and return lightweight metadata for the list endpoint.

    Reads only the report JSON files, never the run's YAML config: the list needs
    none of the config, and requiring it dropped config-less report directories.
    The service-written task manifest is the single tolerated sidecar: it carries
    the run's display identity (alias / endpoint) and is optional.
    """
    try:
        report_list = get_report_list([report_model_dir(root, ref)])
    except Exception:
        logger.warning(f'Skipping report {ref.key}: failed to load', exc_info=True)
        return None

    if not report_list:
        return None

    # Aggregate: use the first report's model_name; collect all dataset names
    first = report_list[0]
    total_num = 0
    dataset_names = []
    dataset_pretty_names = []
    primary_metrics = []
    for r in report_list:
        dataset_names.append(r.dataset_name)
        dataset_pretty_names.append(r.dataset_pretty_name or r.dataset_name)
        total_num += r.num or 0
        primary_metric = r.primary_metric
        primary_metrics.append(primary_metric)
    timestamp = _extract_timestamp(ref, root)

    # Every selected primary contributes a reference so it can be shown in its native scale.
    # Multiple datasets are never collapsed into a single cross-benchmark ranking number.
    primary_metric_refs = [
        PrimaryMetricRef(
            dataset_name=r.dataset_name,
            dataset_pretty_name=r.dataset_pretty_name or r.dataset_name,
            identity=metric.identity,
            score=metric.score,
            semantics=metric.semantics,
        )
        for r, metric in zip(report_list, primary_metrics)
        if metric
    ]
    item = {
        'run_id': ref.run_id,
        'model_id': ref.model_id,
        'model_name': first.model_name,
        'dataset_name': ', '.join(dataset_names)
        if len(dataset_names) > 1
        else (dataset_names[0] if dataset_names else ''),
        'dataset_pretty_name': ', '.join(dataset_pretty_names)
        if len(dataset_pretty_names) > 1
        else (dataset_pretty_names[0] if dataset_pretty_names else ''),
        'num_samples': total_num,
        'timestamp': timestamp,
        'primary_metrics': [ref.model_dump(mode='json') for ref in primary_metric_refs],
        # Keep individual dataset names for per-dataset filtering.
        '_datasets': dataset_names,
    }
    _enrich_with_task_identity(item, root, ref)
    return item


def _enrich_with_task_identity(item: dict, root: str, ref: ReportRef) -> None:
    """Attach the run's alias and sanitized endpoint from its task manifest, when present.

    The manifest is written by the service at task launch; CLI runs and older
    outputs have none, in which case the item keeps no identity fields.
    """
    manifest = read_task_manifest(os.path.join(root, ref.run_id))
    if not manifest:
        return
    alias = manifest.get('alias')
    if isinstance(alias, str) and alias.strip():
        item['alias'] = alias.strip()
    endpoint = sanitize_endpoint(manifest.get('endpoint') or manifest.get('api_url'))
    if endpoint:
        item['api_host'] = endpoint


def _group_items_by_model(items: List[dict]) -> List[dict]:
    """Collapse per-report list items into one row per model, for display only.

    This is a pure in-memory rollup over metadata `_build_report_meta` already
    loaded - no report is read, written, moved, or merged, and no group ever
    picks a "winning" source for a dataset that appears in more than one of
    the model's reports. Every constituent report keeps its own identity
    (`run_id`/`model_id`) and its own honestly-attributed `primary_metrics`;
    the group only ever aggregates counts (`report_count`, `dataset_count`,
    `num_samples`) and lists which reports it rolls up (`children`, `refs`).

    Preserves `model_name`/`dataset_name`/`timestamp` keys with the same
    meaning as a flat item so the existing sort machinery works unmodified.
    """
    order: List[str] = []
    buckets: Dict[str, List[dict]] = {}
    for it in items:
        model_name = it['model_name']
        if model_name not in buckets:
            buckets[model_name] = []
            order.append(model_name)
        buckets[model_name].append(it)

    groups: List[dict] = []
    for model_name in order:
        children = sorted(buckets[model_name], key=lambda c: c['timestamp'], reverse=True)
        dataset_names = sorted({ds for child in children for ds in child['_datasets']})
        stripped_children = [{k: v for k, v in child.items() if k != '_datasets'} for child in children]

        groups.append(
            {
                'model_name': model_name,
                'dataset_name': ', '.join(dataset_names),
                'timestamp': children[0]['timestamp'],
                'report_count': len(children),
                'dataset_count': len(dataset_names),
                'num_samples': sum(child['num_samples'] for child in children),
                'refs': [f'{child["run_id"]}/{child["model_id"]}' for child in children],
                'children': stripped_children,
            }
        )
    return groups


def _report_to_service_dict(report: Report) -> dict:
    """Serialize the persisted Report v2 contract without boundary-time reinjection."""
    return report.to_dict()


def _refresh_html_report(reports_dir: str) -> None:
    """Refresh a generated report.html, or remove it if regeneration fails."""
    html_report = os.path.join(reports_dir, 'report.html')
    if not os.path.isfile(html_report):
        return

    try:
        from evalscope.report import gen_html_report_file

        gen_html_report_file(reports_dir)
    except Exception as e:
        logger.warning(f'Failed to refresh report HTML after deletion, removing stale file: {e}')
        try:
            os.remove(html_report)
        except OSError as remove_error:
            logger.warning(f'Failed to remove stale report HTML {html_report}: {remove_error}')


# ------------------------------------------------------------------
# Endpoints
# ------------------------------------------------------------------

_SORT_KEYS = {
    'model': lambda x: x['model_name'].lower(),
    'dataset': lambda x: x['dataset_name'].lower(),
    'time': lambda x: x['timestamp'],
}


def _load_report_metas(root: str) -> Tuple[List[dict], List[Tuple[str, Fingerprint]]]:
    """Load list metadata for every report under ``root``, memoized by fingerprint."""
    fingerprints: List[Tuple[str, Fingerprint]] = []
    items: List[dict] = []
    for ref in scan_report_refs(root):
        fingerprint = report_ref_fingerprint(root, ref)
        fingerprints.append((ref.key, fingerprint))
        meta = build_report_meta_cached(root, ref, fingerprint, _build_report_meta)
        if meta is not None:
            items.append(meta)
    prune_report_meta_cache(root, (ref_key for ref_key, _ in fingerprints))
    return items, fingerprints


def _apply_report_filters(items: List[dict], search: str, models_filter: str, datasets_filter: str) -> List[dict]:
    """Narrow the metadata list by fuzzy search, model set and dataset set."""
    if search:
        items = [
            it
            for it in items
            if search in it['model_name'].lower()
            or search in it['dataset_name'].lower()
            or search in it['dataset_pretty_name'].lower()
            or search in str(it.get('alias') or '').lower()
            or search in str(it.get('api_host') or '').lower()
            or search in it['run_id'].lower()
        ]
    if models_filter:
        model_set = {m.strip().lower() for m in models_filter.split(';') if m.strip()}
        items = [it for it in items if it['model_name'].lower() in model_set]
    if datasets_filter:
        ds_set = {d.strip().lower() for d in datasets_filter.split(';') if d.strip()}
        items = [it for it in items if any(d.lower() in ds_set for d in it['_datasets'])]
    return items


def _list_response(
    page_items: List[dict],
    total: int,
    page: int,
    page_size: int,
    available_models: List[str],
    available_datasets: List[str],
    fingerprints: List[Tuple[str, Fingerprint]],
    query_parts: List[str],
    grouped: bool = False,
) -> ResponseReturnValue:
    """Serialize the page with an ETag so unchanged responses revalidate as 304."""
    # Project internal keys into fresh dicts: meta objects are shared with the
    # cache, so mutating them here would corrupt later requests.
    response_reports = [{k: v for k, v in it.items() if k != '_datasets'} for it in page_items]
    payload = {
        'reports': response_reports,
        'total': total,
        'page': page,
        'page_size': page_size,
        'filters': {
            'available_models': available_models,
            'available_datasets': available_datasets,
        },
    }
    if grouped:
        resp = json_response(ListReportsGroupedResponse, payload)
    else:
        resp = json_response(ListReportsResponse, payload)
    resp.set_etag(list_etag(fingerprints, query_parts))
    resp.headers['Cache-Control'] = 'no-cache'
    return resp.make_conditional(request)


@bp_reports.route('', methods=['GET'])
def list_reports() -> ResponseReturnValue:
    """Return a filterable, paginated list of reports with metadata.

    Query params:
        root_path  (str):   output root directory (required)
        search     (str):   fuzzy search on model/dataset name
        models     (str):   semicolon-separated model filter
        datasets   (str):   semicolon-separated dataset filter
        sort_by    (str):   model / dataset / time (default: time)
        sort_order (str):   asc / desc (default: desc)
        group_by   (str):   'model' to roll same-model reports up into one row each
                             (display only - no report is read, written, or merged);
                             omit for the flat, one-row-per-report listing
        page       (int):   page number (default: 1)
        page_size  (int):   items per page (default: 20)
    """
    root = _root_path()
    if not root or not os.path.isdir(root):
        return jsonify({'error': 'root_path is required and must be an existing directory'}), 400

    removed_score_params = sorted({'score_min', 'score_max'} & set(request.args))
    if removed_score_params:
        return jsonify({'error': f'unsupported query parameters: {", ".join(removed_score_params)}'}), 400
    sort_by = request.args.get('sort_by', 'time')
    sort_order = request.args.get('sort_order', 'desc')
    group_by = request.args.get('group_by', '').strip().lower()
    if sort_by not in _SORT_KEYS:
        return jsonify({'error': f'unsupported sort_by: {sort_by}'}), 400
    if sort_order not in {'asc', 'desc'}:
        return jsonify({'error': f'unsupported sort_order: {sort_order}'}), 400
    if group_by and group_by != 'model':
        return jsonify({'error': f'unsupported group_by: {group_by}'}), 400

    try:
        items, fingerprints = _load_report_metas(root)

        # Filter values are offered from the unfiltered set.
        available_models = sorted({it['model_name'] for it in items})
        available_datasets = sorted({ds for it in items for ds in it['_datasets']})

        search = request.args.get('search', '').strip().lower()
        models_filter = request.args.get('models', '').strip()
        datasets_filter = request.args.get('datasets', '').strip()
        items = _apply_report_filters(items, search, models_filter, datasets_filter)

        if group_by == 'model':
            items = _group_items_by_model(items)

        items.sort(key=_SORT_KEYS[sort_by], reverse=sort_order == 'desc')

        page = max(1, request.args.get('page', 1, type=int))
        page_size = max(1, min(100, request.args.get('page_size', 20, type=int)))
        total = len(items)
        page_items = items[(page - 1) * page_size : (page - 1) * page_size + page_size]

        query_parts = [
            f'search={search}',
            f'models={models_filter}',
            f'datasets={datasets_filter}',
            f'sort_by={sort_by}',
            f'sort_order={sort_order}',
            f'group_by={group_by}',
            f'page={page}',
            f'page_size={page_size}',
        ]
        return _list_response(
            page_items,
            total,
            page,
            page_size,
            available_models,
            available_datasets,
            fingerprints,
            query_parts,
            grouped=group_by == 'model',
        )
    except Exception:
        logger.error('Failed to list reports', exc_info=True)
        return jsonify({'error': 'Failed to list reports'}), 500


@bp_reports.route('/runs/<run_id>/models/<model_id>', methods=['DELETE'])
def delete_report(run_id: str, model_id: str) -> ResponseReturnValue:
    """Delete one evaluation report (its per-model artefacts) from disk.

    Removes ``<run_id>/{reports,predictions,reviews}/<model_id>``. When no other
    model report remains in the run directory afterwards, the whole
    ``<run_id>/`` directory (logs/configs included) is removed as well.

    Query params:
        root_path (str): output root directory (optional; falls back to config)

    Returns 409 when the report belongs to a task that is still executing.
    """
    try:
        ref = _parse_path_ref(run_id, model_id)
    except ValidationError as e:
        return jsonify({'error': f'Invalid report reference: {e}'}), 400

    # Running-task protection: in the service layout the run directory is the
    # task_id itself, so refuse deletion while that task is still active.
    if ref.run_id in active_task_ids():
        return jsonify({'error': f'Task is still running: {ref.run_id}'}), 409

    root_real = os.path.realpath(_root_path())
    run_dir = os.path.realpath(os.path.join(root_real, ref.run_id))
    # Reject path traversal and symlinks escaping the outputs root.
    if run_dir == root_real or not run_dir.startswith(root_real + os.sep):
        return jsonify({'error': 'Invalid report path'}), 400

    model_report_dir = os.path.realpath(os.path.join(run_dir, OutputsStructure.REPORTS_DIR, ref.model_id))
    if not model_report_dir.startswith(run_dir + os.sep) or not os.path.isdir(model_report_dir):
        return jsonify({'error': f'Report not found: {ref.key}'}), 404

    try:
        for sub in (OutputsStructure.REPORTS_DIR, OutputsStructure.PREDICTIONS_DIR, OutputsStructure.REVIEWS_DIR):
            target = os.path.join(run_dir, sub, ref.model_id)
            if os.path.isdir(target):
                shutil.rmtree(target)
        # Drop the whole run directory once its last model report is gone;
        # logs/configs are run-level artefacts with no report left to serve.
        reports_dir = os.path.join(run_dir, OutputsStructure.REPORTS_DIR)
        has_reports = os.path.isdir(reports_dir) and any(
            os.path.isdir(os.path.join(reports_dir, name)) for name in os.listdir(reports_dir)
        )
        if not has_reports:
            shutil.rmtree(run_dir)
        else:
            _refresh_html_report(reports_dir)
        logger.info(f'Deleted eval report {ref.key} under {run_dir}')
        return json_response(
            DeleteReportResponse,
            {
                'success': True,
                'run_id': ref.run_id,
                'model_id': ref.model_id,
            },
        )
    except Exception:
        logger.error(f'Failed to delete report {ref.key}', exc_info=True)
        return jsonify({'error': 'Failed to delete report'}), 500


@bp_reports.route('/runs/<run_id>/models/<model_id>', methods=['GET'])
def load_report(run_id: str, model_id: str) -> ResponseReturnValue:
    """Load one model report of one run.

    Query params:
        root_path (str): output root directory
    """
    try:
        ref = _parse_path_ref(run_id, model_id)
    except ValidationError as e:
        return jsonify({'error': f'Invalid report reference: {e}'}), 400

    try:
        report_list, datasets, task_cfg = load_report_bundle(_root_path(), ref)
        return json_response(
            LoadReportResponse,
            {
                'report_list': [_report_to_service_dict(r) for r in report_list],
                'datasets': datasets,
                'task_config': task_cfg,
            },
        )
    except FileNotFoundError as e:
        logger.warning(f'Report {ref.key} not found: {e}')
        return jsonify({'error': f'Report not found: {ref.key}'}), 404
    except Exception:
        logger.error(f'Failed to load report {ref.key}', exc_info=True)
        return jsonify({'error': 'Failed to load report'}), 500


@bp_reports.route('/runs/<run_id>/models/<model_id>/table', methods=['GET'])
def get_dataframe(run_id: str, model_id: str) -> ResponseReturnValue:
    """Get report data as a flat JSON table.

    Query params:
        root_path    (str): output root directory
        view         (str): 'acc' (accuracy overview) | 'compare' (pivot) | 'dataset' (single dataset)
        dataset_name (str): required when view=dataset
    """
    try:
        ref = _parse_path_ref(run_id, model_id)
    except ValidationError as e:
        return jsonify({'error': f'Invalid report reference: {e}'}), 400

    view = request.args.get('view', 'acc')
    dataset_name = request.args.get('dataset_name', '')

    try:
        report_list, _, _ = load_report_bundle(_root_path(), ref)
        acc_df = get_acc_report_df(report_list)

        if view == 'compare':
            df = get_compare_report_df(acc_df)
        elif view == 'dataset':
            if not dataset_name:
                return jsonify({'error': 'dataset_name is required for view=dataset'}), 400
            report_df = get_data_frame(report_list=report_list, flatten_metrics=True, flatten_categories=True)
            df = get_single_dataset_df(report_df, dataset_name)
        else:
            df = acc_df

        format_num_correct_for_display(df)
        return json_response(
            DataFrameResponse,
            {
                'columns': list(df.columns),
                'data': _df_to_records(df),
            },
        )
    except Exception:
        logger.error('Failed to get report table', exc_info=True)
        return jsonify({'error': 'Failed to get report table'}), 500


@bp_reports.route('/runs/<run_id>/models/<model_id>/predictions', methods=['GET'])
def get_predictions(run_id: str, model_id: str) -> ResponseReturnValue:
    """Get model predictions for a given subset.

    Query params:
        root_path    (str): output root directory
        dataset_name (str): dataset name
        subset_name  (str): subset name
    """
    try:
        ref = _parse_path_ref(run_id, model_id)
    except ValidationError as e:
        return jsonify({'error': f'Invalid report reference: {e}'}), 400

    dataset_name = request.args.get('dataset_name')
    subset_name = request.args.get('subset_name')
    if not dataset_name or not subset_name:
        return jsonify({'error': 'dataset_name and subset_name are required'}), 400

    try:
        root = _root_path()
        work_dir = os.path.join(root, ref.run_id)

        # Fingerprint the source cache files so an unchanged subset revalidates
        # as 304 before any expensive loading or response serialization.
        review_path, prediction_path = get_prediction_source_paths(work_dir, ref.model_id, dataset_name, subset_name)
        cache_key = f'{os.path.realpath(root)}\x00{ref.run_id}\x00{ref.model_id}\x00{dataset_name}\x00{subset_name}'
        index = request.args.get('index')
        etag = prediction_etag(f'{cache_key}\x00{index!r}', review_path, prediction_path)

        if request.if_none_match.contains_weak(etag) and os.path.isfile(review_path):
            resp = Response()
        else:
            df = get_model_prediction(work_dir, ref.model_id, dataset_name, subset_name, index=index)
            resp = json_response(PredictionsResponse, {'predictions': _df_to_records(df)})
        resp.set_etag(etag)
        resp.headers['Cache-Control'] = 'no-cache'
        return resp.make_conditional(request)
    except Exception:
        logger.error('Failed to get predictions', exc_info=True)
        return jsonify({'error': 'Failed to get predictions'}), 500


@bp_reports.route('/runs/<run_id>/models/<model_id>/diagnosis', methods=['GET'])
def get_diagnosis(run_id: str, model_id: str) -> ResponseReturnValue:
    """Read diagnostic facts without starting analysis or a paid request."""
    from evalscope.report.diagnosis import load_diagnosis
    from evalscope.service.api_models import DiagnosisResponse

    dataset = request.args.get('dataset_name', '')
    try:
        ref = _parse_path_ref(run_id, model_id)
        if not dataset or os.path.basename(dataset) != dataset or dataset in ('.', '..'):
            raise ValueError('Invalid dataset_name')
        root = os.path.join(_root_path(), ref.run_id)
        status, report = load_diagnosis(root, ref.model_id, dataset)
        return json_response(
            DiagnosisResponse,
            {
                'status': status,
                'report': report,
            },
        )
    except (ValueError, ValidationError):
        return jsonify({'error': 'Invalid report reference or dataset_name'}), 400
    except OSError:
        return jsonify({'error': 'Diagnostic samples unavailable; rerun evalscope analyze.'}), 409


def _diagnostic_samples(target: Path) -> Iterator['SampleDiagnosis']:
    from evalscope.api.analysis import SampleDiagnosis

    seen = set()
    with (target / 'samples.jsonl').open() as stream:
        for line in stream:
            if not line.strip():
                continue
            sample = SampleDiagnosis.model_validate_json(line)
            key = (sample.key.subset, sample.key.index)
            if key not in seen:
                seen.add(key)
                yield sample


def _compare_reports(options: ComparisonRequest) -> 'ComparisonDetails':
    from evalscope.analysis.compare import compare_outcomes

    baseline, candidate = ReportRef.parse(options.baseline), ReportRef.parse(options.candidate)
    root = Path(_root_path()).resolve()
    active = active_task_ids()
    for ref in (baseline, candidate):
        if ref.run_id in active:
            raise ValueError('Wait for both evaluations to finish')
        run = (root / ref.run_id).resolve()
        report = run / 'reports' / ref.model_id / f'{options.dataset}.json'
        if options.dataset in ('.', '..') or not run.is_relative_to(root) or not report.resolve().is_relative_to(run):
            raise ValueError('Invalid report path')
        if not report.is_file():
            raise ValueError('Dataset report not found')
    return compare_outcomes(
        root / baseline.run_id,
        root / candidate.run_id,
        benchmark=options.dataset,
        baseline_model=baseline.model_id,
        candidate_model=candidate.model_id,
        subset_weights=options.subset_weights,
    )


@bp_reports.route('/compare', methods=['POST'])
def compare_reports() -> ResponseReturnValue:
    """Compare existing reviews without inference or automatically starting diagnosis."""
    from evalscope.report.diagnosis import load_diagnosis_snapshot

    try:
        options = ComparisonRequest.model_validate(request.get_json(silent=True))
        candidate = ReportRef.parse(options.candidate)
        details = _compare_reports(options)
    except ValidationError:
        return jsonify({'error': 'Invalid comparison request or report data'}), 400
    except ValueError as error:
        return jsonify({'error': str(error)}), 409
    except (OSError, YAMLError):
        return jsonify({'error': 'Saved reviews or evaluation settings unavailable'}), 409

    issues: dict[str, list[int]] = {}
    try:
        status, _, target = load_diagnosis_snapshot(
            os.path.join(_root_path(), candidate.run_id), candidate.model_id, options.dataset
        )
        if status == 'ready' and details.comparison.regressed:
            positions = {(m.subset, m.candidate_index): i for i, m in enumerate(details.comparison.regressed)}
            for sample in _diagnostic_samples(target):
                position = positions.get((sample.key.subset, sample.key.index))
                if position is not None:
                    for issue in dict.fromkeys(sample.issue_types):
                        issues.setdefault(issue, []).append(position)
    except (ValueError, OSError):
        status = 'error'
        issues.clear()
    return json_response(
        ComparisonResponse,
        {
            'details': details,
            'diagnosis_status': status,
            'regression_issues': {issue: len(rows) for issue, rows in issues.items()},
            'regression_samples': issues,
        },
    )


def _analyze_saved_report(run_dir: str, model: str, dataset: str, config: 'AnalysisReportConfig') -> Optional[str]:
    from evalscope.analysis.diagnosis import MissingFactsSettingsError, diagnose_benchmark

    try:
        diagnose_benchmark(run_dir, model, dataset, config, inherit_facts=True)
    except MissingFactsSettingsError as error:
        return str(error)
    return None


@bp_reports.route('/runs/<run_id>/models/<model_id>/diagnosis', methods=['POST'])
def run_diagnosis(run_id: str, model_id: str) -> ResponseReturnValue:
    """Analyze one completed dataset without rerunning evaluation."""
    from evalscope.api.analysis import AnalysisModelConfig, AnalysisReportConfig, SampleKey
    from evalscope.report.diagnosis import diagnosis_dir, load_diagnosis
    from evalscope.service.api_models import DiagnosisResponse, DiagnosisRunRequest

    if request.headers.get('Sec-Fetch-Site') in ('same-site', 'cross-site'):
        return jsonify({'error': 'Open the report in EvalScope to start analysis'}), 403

    dataset = request.args.get('dataset_name', '')
    try:
        ref = _parse_path_ref(run_id, model_id)
        if not dataset or os.path.basename(dataset) != dataset or dataset in ('.', '..'):
            raise ValueError('Invalid dataset_name')
        options = DiagnosisRunRequest.model_validate(request.get_json(silent=True))
        model = None
        if options.level == 'diagnose':
            if not options.model_id or not options.model_id.strip():
                raise ValueError('Enter an explicit analysis model')
            validate_http_endpoint(options.api_url)
            key = options.api_key.get_secret_value().strip() if options.api_key else ''
            if key.startswith('env:'):
                raise ValueError('Enter a literal API key in the Web form')
            # An empty form field must not forward the server's evaluation key to a user-selected endpoint.
            model = AnalysisModelConfig(
                model_id=options.model_id.strip(), api_url=options.api_url.strip(), api_key=key or 'EMPTY'
            )
        elif any(value is not None for value in (options.model_id, options.api_url, options.api_key)):
            raise ValueError('Basic analysis does not take a model configuration')
    except ValidationError:
        return jsonify({'error': 'Invalid analysis configuration'}), 400
    except ValueError as error:
        return jsonify({'error': str(error)}), 400

    if ref.run_id in active_task_ids():
        return jsonify({'error': 'Wait for the evaluation to finish before analyzing its results'}), 409
    root = Path(_root_path()).resolve()
    run_dir = (root / ref.run_id).resolve()
    source = (run_dir / 'reports' / ref.model_id / f'{dataset}.json').resolve()
    base = diagnosis_dir(str(run_dir), ref.model_id, dataset)
    if (
        not run_dir.is_relative_to(root)
        or not source.is_relative_to(run_dir)
        or any(not path.resolve().is_relative_to(run_dir) for path in (base, base / 'cache', base / 'diagnose'))
    ):
        return jsonify({'error': 'Invalid report path'}), 400
    if not source.is_file():
        return jsonify({'error': 'Dataset report not found'}), 404

    samples = None
    if options.regression_baseline is not None:
        if options.level != 'diagnose' or options.scope != 'failed':
            return jsonify({'error': 'Regression scope requires model analysis of failed samples'}), 400
        try:
            details = _compare_reports(
                ComparisonRequest(
                    baseline=options.regression_baseline,
                    candidate=ref.key,
                    dataset=dataset,
                )
            )
        except (OSError, ValueError, YAMLError):
            return jsonify({'error': 'Cannot verify regressions. Refresh the comparison.'}), 409
        samples = [SampleKey(subset=m.subset, index=m.candidate_index) for m in details.comparison.regressed]
        if not samples:
            return jsonify({'error': 'No regressions to diagnose'}), 409

    try:
        config = AnalysisReportConfig(
            level=options.level,
            model=model,
            max_diagnosed_samples=options.max_diagnosed_samples,
            scope=options.scope,
            samples=samples,
            include_trace=options.include_trace,
        )
        settings_error = run_in_subprocess(_analyze_saved_report, str(run_dir), ref.model_id, dataset, config)
        if settings_error is not None:
            return jsonify({'error': settings_error}), 409
        _refresh_html_report(str(run_dir / 'reports'))
        status, report = load_diagnosis(str(run_dir), ref.model_id, dataset)
        return json_response(DiagnosisResponse, {'status': status, 'report': report})
    except Exception as error:
        logger.warning(f'Could not analyze report {ref.key}: {type(error).__name__}')
        return jsonify({'error': 'Analysis could not finish. Check the report and model connection, then retry.'}), 500


@bp_reports.route('/runs/<run_id>/models/<model_id>/diagnosis/samples', methods=['GET'])
def get_sample_diagnoses(run_id: str, model_id: str) -> ResponseReturnValue:
    """Filter before paging; stale sample identities are never joined to current predictions."""
    from evalscope.report.diagnosis import load_diagnosis_snapshot
    from evalscope.service.api_models import SampleDiagnosesResponse

    dataset = request.args.get('dataset_name', '')
    try:
        ref = _parse_path_ref(run_id, model_id)
        if not dataset or os.path.basename(dataset) != dataset or dataset in ('.', '..'):
            raise ValueError('Invalid dataset_name')
        outcome = request.args.get('outcome')
        if outcome and outcome not in ('failed', 'unscored', 'risk'):
            raise ValueError('Invalid outcome')
        page, size = int(request.args.get('page', 1)), int(request.args.get('page_size', 50))
        if page < 1 or not 1 <= size <= 200:
            raise ValueError('Invalid page')
        subset = request.args.get('subset_name')
        root = os.path.join(_root_path(), ref.run_id)
        status, _, target = load_diagnosis_snapshot(root, ref.model_id, dataset)
        items, total = [], 0
        if status == 'ready':
            for sample in _diagnostic_samples(target):
                if subset and subset != sample.key.subset:
                    continue
                component = request.args.get('attribution')
                observed_components = {
                    finding.attribution.value
                    for finding in sample.findings
                    if finding.category.value not in ('side_effect', 'tainted_side_effect')
                } or {'unknown'}
                if component and component not in observed_components:
                    continue
                kind = request.args.get('failure_type')
                if kind and kind not in sample.issue_types:
                    continue
                matches_outcome = {
                    'failed': sample.task_success is False,
                    'unscored': sample.is_unscored,
                    'risk': sample.has_risk,
                }
                if outcome and not matches_outcome[outcome]:
                    continue
                category = request.args.get('finding_category')
                if category and not any(f.category.value == category for f in sample.findings):
                    continue
                index = request.args.get('index')
                if index is not None and sample.key.index != int(index):
                    continue
                if (page - 1) * size <= total < page * size:
                    items.append(sample.model_dump(mode='json'))
                total += 1
        return json_response(
            SampleDiagnosesResponse, {'status': status, 'items': items, 'total': total, 'page': page, 'page_size': size}
        )
    except (ValueError, ValidationError):
        return jsonify({'error': 'Invalid diagnosis query or stored sample data'}), 400
    except OSError:
        return jsonify({'error': 'Diagnostic samples unavailable; rerun evalscope analyze.'}), 409


@bp_reports.route('/runs/<run_id>/models/<model_id>/analysis', methods=['GET'])
def get_analysis(run_id: str, model_id: str) -> ResponseReturnValue:
    """Get the AI analysis text for a dataset.

    Query params:
        root_path    (str): output root directory
        dataset_name (str): dataset name
    """
    try:
        ref = _parse_path_ref(run_id, model_id)
    except ValidationError as e:
        return jsonify({'error': f'Invalid report reference: {e}'}), 400

    dataset_name = request.args.get('dataset_name')
    if not dataset_name:
        return jsonify({'error': 'dataset_name is required'}), 400

    try:
        report_list, _, _ = load_report_bundle(_root_path(), ref)
        analysis = get_report_analysis(report_list, dataset_name)
        return json_response(AnalysisResponse, {'analysis': analysis})
    except Exception:
        logger.error('Failed to get analysis', exc_info=True)
        return jsonify({'error': 'Failed to get analysis'}), 500


@bp_reports.route('/runs/<run_id>/html', methods=['GET'])
def get_html_report(run_id: str) -> ResponseReturnValue:
    """Serve the generated HTML report of a run.

    The HTML report covers every model of the run, so it is addressed by run alone.

    Query params:
        root_path (str): output root directory
    """
    try:
        # Reuse the reference validation by pairing the run with a placeholder model segment.
        ReportRef(run_id=run_id, model_id='_')
    except ValidationError as e:
        return jsonify({'error': f'Invalid run id: {e}'}), 400

    try:
        root = os.path.abspath(_root_path())
        report_html = os.path.join(root, run_id, OutputsStructure.REPORTS_DIR, 'report.html')

        if not os.path.exists(report_html):
            return jsonify(
                {
                    'error': 'Report not yet generated',
                    'message': 'The HTML report has not been generated for this evaluation. It may still be in progress.',
                }
            ), 404

        return send_file(report_html, mimetype='text/html')
    except Exception:
        logger.error('Failed to get HTML report', exc_info=True)
        return jsonify({'error': 'Failed to get HTML report'}), 500


def _render_chart_html(fig: Optional[go.Figure]) -> Tuple[str, int, dict]:
    """Turn a figure into standalone Plotly HTML, or an empty-state page when there is nothing to plot."""
    if fig is None:
        return (
            '<html><body style="margin:0;color:#78849a;display:flex;align-items:center;'
            'justify-content:center;height:100vh;font-family:sans-serif;">No data to plot</body></html>',
            200,
            {'Content-Type': 'text/html'},
        )

    _apply_chart_theme(fig, request.args.get('theme', 'dark'))
    html = fig.to_html(full_html=True, include_plotlyjs=False, config={'responsive': True, 'displaylogo': False})
    plotly_script = f'<script src="{PLOTLY_CDN_URL}" charset="utf-8"></script>'
    html = html.replace('</head>', f'<style>body{{margin:0}}</style>{plotly_script}\n</head>')
    return html, 200, {'Content-Type': 'text/html'}


@bp_reports.route('/charts/<chart_type>', methods=['GET'])
def get_compare_chart(chart_type: str) -> ResponseReturnValue:
    """Generate a multi-report comparison chart as standalone HTML.

    Query params:
        root_path (str): output root directory
        report    (str): repeated ``{run_id}/{model_id}`` reference (one per compared report)
        theme     (str): 'light' | 'dark'; defaults to the existing dark report theme
    """
    if chart_type not in ('radar', 'grouped_bar'):
        return jsonify({'error': f'Unknown comparison chart type: {chart_type}'}), 400

    try:
        refs = _query_refs()
    except ValueError as e:
        return jsonify({'error': f'Invalid report reference: {e}'}), 400
    if not refs:
        return jsonify({'error': 'at least one report is required'}), 400

    try:
        quality_df = get_comparison_quality_report_df(load_multi_report_groups(_root_path(), refs))
        fig = None
        if chart_type == 'radar':
            fig = plot_multi_report_radar(quality_df)
            if fig is not None:
                _match_radar_slots(fig, refs, request.args.get('theme', 'dark'))
        elif not quality_df.empty:
            color_seq = ['#816DF8', '#0F9C7E', '#fbbf24', '#a78bfa', '#63b3ed']
            fig = px.bar(
                quality_df,
                x=ReportKey.model_name,
                y=ReportKey.score,
                color=ReportKey.dataset_name,
                barmode='group',
                text=ReportKey.display_score,
                custom_data=[ReportKey.metric_name, ReportKey.raw_score],
                color_discrete_sequence=color_seq,
            )
            fig.update_traces(
                textposition='outside',
                hovertemplate=('%{x}<br>%{customdata[0]}: %{text}<br>Quality: %{y:.3f}<extra>%{fullData.name}</extra>'),
            )
            fig.update_layout(
                template=PLOTLY_THEME,
                uniformtext_minsize=12,
                uniformtext_mode='hide',
                yaxis=dict(range=[0, 1]),
                margin=dict(t=20, l=20, r=20, b=20),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
            )
        return _render_chart_html(fig)
    except Exception:
        logger.error('Failed to generate comparison chart', exc_info=True)
        return jsonify({'error': 'Failed to generate comparison chart'}), 500


@bp_reports.route('/runs/<run_id>/models/<model_id>/charts/<chart_type>', methods=['GET'])
def get_chart(run_id: str, model_id: str, chart_type: str) -> ResponseReturnValue:
    """Generate a single-report chart as standalone HTML.

    Path params:
        chart_type (str): 'scores' | 'sunburst' | 'dataset_scores' | 'histogram'

    Query params:
        root_path    (str): output root directory
        dataset_name (str): required for the 'dataset_scores' and 'histogram' charts
        subset_name  (str): required for the 'histogram' chart
        theme        (str): 'light' | 'dark'; defaults to the existing dark report theme
    """
    try:
        ref = _parse_path_ref(run_id, model_id)
    except ValidationError as e:
        return jsonify({'error': f'Invalid report reference: {e}'}), 400

    root = _root_path()
    try:
        fig = None
        if chart_type == 'histogram':
            # Score distribution histogram from prediction NScore values
            dataset_name = request.args.get('dataset_name', '')
            subset_name = request.args.get('subset_name', '')
            if not dataset_name or not subset_name:
                return jsonify({'error': 'dataset_name and subset_name are required for histogram'}), 400
            work_dir = os.path.join(root, ref.run_id)
            pred_df = get_model_prediction(work_dir, ref.model_id, dataset_name, subset_name)
            if pred_df is not None and not pred_df.empty and 'NScore' in pred_df.columns:
                fig = px.histogram(
                    pred_df,
                    x='NScore',
                    nbins=20,
                    color_discrete_sequence=['#816DF8'],
                )
                fig.update_layout(
                    template=PLOTLY_THEME,
                    xaxis_title='Score',
                    yaxis_title='Count',
                    margin=dict(t=20, l=20, r=20, b=20),
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                )
        else:
            report_list, _, _ = load_report_bundle(root, ref)
            if chart_type == 'sunburst':
                fig = plot_single_report_sunburst(report_list)
            elif chart_type == 'dataset_scores':
                dataset_name = request.args.get('dataset_name', '')
                if not dataset_name:
                    return jsonify({'error': 'dataset_name is required for dataset_scores'}), 400
                report_df = get_data_frame(report_list=report_list, flatten_metrics=True, flatten_categories=True)
                ds_df = get_single_dataset_df(report_df, dataset_name)
                fig = plot_single_dataset_scores(get_quality_metric_df(report_list, ds_df))
            elif chart_type == 'scores':
                fig = plot_single_report_scores(get_quality_report_df(report_list))
            else:
                return jsonify({'error': f'Unknown chart type: {chart_type}'}), 400

        return _render_chart_html(fig)
    except Exception:
        logger.error('Failed to generate chart', exc_info=True)
        return jsonify({'error': 'Failed to generate chart'}), 500

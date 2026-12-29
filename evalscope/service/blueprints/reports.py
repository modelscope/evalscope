"""Blueprint for report browsing and data access.

Exposes the file-system report data through a REST API so that the
React SPA frontend can load reports, predictions and analyses without
direct filesystem access.
"""

import json
import mimetypes
import os
import shutil

from flask import Blueprint, Response, current_app, jsonify, request, send_file
from flask.typing import ResponseReturnValue
from pydantic import ValidationError

from evalscope.report import ReportRef, get_data_frame
from evalscope.report.combinator import format_num_correct_for_display
from evalscope.report.data_frames import (
    get_acc_report_df,
    get_compare_report_df,
    get_model_prediction,
    get_prediction_source_paths,
    get_report_analysis,
    get_single_dataset_df,
    load_report_bundle,
)
from evalscope.report.report import Report
from evalscope.service.api_models import (
    AnalysisResponse,
    DataFrameResponse,
    DeleteReportResponse,
    ListReportsGroupedResponse,
    ListReportsResponse,
    LoadReportResponse,
    PredictionsResponse,
)
from evalscope.service.prediction_cache import prediction_etag
from evalscope.service.report_catalog import SORT_KEYS, ReportListQuery, list_report_page
from evalscope.utils.io_utils import OutputsStructure
from evalscope.utils.logger import get_logger

from ..responses import json_response
from ..utils import OUTPUT_DIR, active_task_ids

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
    return request.args.get('root_path', current_app.config.get('OUTPUTS_ROOT') or _DEFAULT_ROOT)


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
        logger.warning(f'Failed to refresh report HTML, removing stale file: {e}')
        try:
            os.remove(html_report)
        except OSError as remove_error:
            logger.warning(f'Failed to remove stale report HTML {html_report}: {remove_error}')


# ------------------------------------------------------------------
# Endpoints
# ------------------------------------------------------------------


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
    if sort_by not in SORT_KEYS:
        return jsonify({'error': f'unsupported sort_by: {sort_by}'}), 400
    if sort_order not in {'asc', 'desc'}:
        return jsonify({'error': f'unsupported sort_order: {sort_order}'}), 400
    if group_by and group_by != 'model':
        return jsonify({'error': f'unsupported group_by: {group_by}'}), 400

    try:
        query = ReportListQuery(
            search=request.args.get('search', '').strip().lower(),
            models=request.args.get('models', '').strip(),
            datasets=request.args.get('datasets', '').strip(),
            sort_by=sort_by,
            sort_order=sort_order,
            group_by=group_by,
            page=max(1, request.args.get('page', 1, type=int)),
            page_size=max(1, min(100, request.args.get('page_size', 20, type=int))),
        )
        page, etag = list_report_page(root, query)
        if isinstance(page, ListReportsGroupedResponse):
            resp = json_response(ListReportsGroupedResponse, page)
        else:
            resp = json_response(ListReportsResponse, page)
        resp.set_etag(etag)
        resp.headers['Cache-Control'] = 'no-cache'
        return resp.make_conditional(request)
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

    Returns 403 when result deletion is disabled, or 409 for an active run.
    """
    if not current_app.config.get('ALLOW_RESULT_DELETION', False):
        return jsonify({'error': 'Result deletion is disabled'}), 403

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

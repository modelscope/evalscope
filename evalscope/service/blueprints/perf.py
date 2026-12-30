import json
import math
import os
from typing import Literal, get_args, get_origin

from flask import Blueprint, Response, current_app, jsonify, request, send_file
from flask.typing import ResponseReturnValue
from tabulate import tabulate

from evalscope.metrics.semantics import resolve_perf_semantics
from evalscope.perf.arguments import Arguments as PerfArguments
from evalscope.perf.plugin import datasets as dataset_plugins
from evalscope.perf.plugin.api.base import ApiPluginBase
from evalscope.perf.plugin.datasets.custom import CustomMultiTurnDatasetPlugin
from evalscope.perf.plugin.datasets.dataset_args import BaseDatasetArgs, MultiTurnDatasetArgs, TextLengthArgs
from evalscope.perf.plugin.datasets.share_gpt import ShareGPTDatasetPluginBase
from evalscope.perf.plugin.datasets.trie import TrieReplayBase
from evalscope.perf.plugin.registry import ApiRegistry, DatasetRegistry
from evalscope.perf.sla.sla_run import SLAResult, format_sla_tables
from evalscope.perf.utils.benchmark_util import Metrics
from evalscope.perf.utils.rich_display import EmbeddingResultAnalyzer, LLMResultAnalyzer
from evalscope.service.api_models import (
    DeletePerfRunResponse,
    EvalInvokeResponse,
    ListPerfRunsResponse,
    LogResponse,
    PerfDetailResponse,
    PerfOptionsResponse,
    PerfPreviewResponse,
    PerfRequestsResponse,
    PerfRunsListResponse,
    ProgressResponse,
    TaskStatusResponse,
)
from evalscope.utils.logger import get_logger
from evalscope.utils.uri_utils import sanitize_endpoint, validate_http_endpoint

from .. import perf_archive
from ..api_models.perf import PerfDatasetOption
from ..perf_archive import PerfArchiveError
from ..responses import json_response
from ..utils import (
    OUTPUT_DIR,
    TaskStoppedError,
    active_task_ids,
    build_task_info,
    create_log_file,
    finish_task,
    get_log_content,
    run_in_subprocess,
    run_perf_wrapper,
    serialize_result,
    stop_process,
    task_file_path,
    validate_task_id,
)

logger = get_logger()


def _root_path() -> str:
    """Resolve the outputs root: query param > app config > OUTPUT_DIR."""
    return request.args.get('root_path', current_app.config.get('OUTPUTS_ROOT') or OUTPUT_DIR)


def _build_perf_table(result, api_type: str = None) -> str:
    """Build a Markdown pipe-table from perf benchmark results with Chinese headers.

    Returns an empty string when no valid results are found.
    """
    if isinstance(result, SLAResult):
        return format_sla_tables(result)
    try:
        is_emb = Metrics.is_embedding_or_rerank(api_type)
        analyzer = EmbeddingResultAnalyzer() if is_emb else LLMResultAnalyzer()
        analysis = analyzer.analyze(result)
        if not analysis.rows:
            return ''
        if is_emb:
            headers = [
                '并发数',
                '请求速率',
                '每秒请求数',
                '平均延迟(s)',
                'P99延迟(s)',
                '平均输入TPS',
                'P99输入TPS',
                '平均输入Token数',
                '成功率',
            ]
        else:
            headers = [
                '并发数',
                '请求速率',
                '请求数',
                '每秒请求数',
                '平均延迟(s)',
                'P99延迟(s)',
                '平均首字延迟(s)',
                'P99首字延迟(s)',
                '平均每Token延迟(s)',
                'P99每Token延迟(s)',
                '生成速度(toks/s)',
                '成功率',
            ]
        return tabulate([list(r.values()) for r in analysis.rows], headers=headers, tablefmt='pipe')
    except Exception as e:
        logger.warning(f'Failed to build perf table: {e}')
        return ''


def _all_requests_failed(result: dict) -> bool:
    """Return True if requests were sent across all runs and none of them succeeded.

    Expects a serialized result; runs without request counts are ignored.
    """
    metrics = [run.get('metrics') or {} for run in result.values() if isinstance(run, dict)]
    total = sum(m.get(Metrics.TOTAL_REQUESTS, 0) for m in metrics)
    succeeded = sum(m.get(Metrics.SUCCEED_REQUESTS, 0) for m in metrics)
    return total > 0 and succeeded == 0


bp_perf = Blueprint('perf', __name__, url_prefix='/api/v1/perf')


def _send_safe_perf_report(report_file: str):
    from evalscope.perf.utils.report.generate_report import is_current_perf_report

    return send_file(report_file, mimetype='text/html', as_attachment=not is_current_perf_report(report_file))


# These plugins require a different wire format from the four task form protocols.
_OTHER_PROTOCOLS = (
    dataset_plugins.EmbeddingDatasetPlugin,
    dataset_plugins.RandomEmbeddingDatasetPlugin,
    dataset_plugins.RerankDatasetPlugin,
    dataset_plugins.RandomRerankDatasetPlugin,
    dataset_plugins.OpenDecisionsDatasetPlugin,
)
_VISION = (
    dataset_plugins.RandomVLDatasetPlugin,
    dataset_plugins.MMMUMultiImageDatasetPlugin,
    dataset_plugins.FlickrDatasetPlugin,
    dataset_plugins.KontextDatasetPlugin,
)
_WEB_APIS = {'openai', 'openai_responses', 'anthropic', 'local'}
_LOCAL_FILES = (
    dataset_plugins.CustomDatasetPlugin,
    CustomMultiTurnDatasetPlugin,
    dataset_plugins.LineByLineDatasetPlugin,
)


def _dataset_option(name: str, api: str) -> PerfDatasetOption | None:
    plugin = DatasetRegistry.get_class(name)
    if issubclass(plugin, _OTHER_PROTOCOLS) or (api == 'local' and plugin.provides_arrival_schedule):
        return None
    trace = plugin.provides_arrival_schedule
    schema = plugin.args_schema
    trie = issubclass(plugin, TrieReplayBase)
    multi = trie or issubclass(schema, MultiTurnDatasetArgs) or issubclass(plugin, CustomMultiTurnDatasetPlugin)
    synthetic = issubclass(plugin, dataset_plugins.RandomDatasetPlugin)
    local_file = issubclass(plugin, _LOCAL_FILES)
    text = issubclass(schema, TextLengthArgs) or issubclass(plugin, ShareGPTDatasetPluginBase)
    swe = issubclass(plugin, dataset_plugins.SweSmithDatasetPlugin)
    fields = ['number']
    required = []
    if not trace:
        fields.extend(['parallel', 'rate', 'max_tokens', 'tokenizer_path'])
        if api in ('openai', 'local'):
            fields.append('min_tokens')
        if not multi:
            fields.append('open_loop')
        if text or local_file or (synthetic and not trie):
            fields.extend(['min_prompt_length', 'max_prompt_length'])
    if trace or local_file:
        required.append('dataset_path')
    if plugin.dataset_source or 'dataset_path' in required:
        fields.append('dataset_path')
    if plugin.dataset_source:
        fields.append('data_source')
    if synthetic:
        required.append('tokenizer_path')
    if synthetic and not multi:
        fields.extend(['prefix_length', 'dataset_offset'])
        if issubclass(plugin, dataset_plugins.RandomVLDatasetPlugin):
            fields.extend(['image_num', 'image_width', 'image_height', 'image_format'])
        else:
            fields.append('prefix_count')
    if multi and not trie:
        if swe or synthetic:
            fields.extend(['min_turns', 'dataset_offset'])
        fields.append('max_turns')
        if synthetic:
            required.append('max_turns')

    # Only SWE-Smith consumes synthetic turn lengths; other multi-turn loaders use the source turns.
    nested = {} if multi and not swe else schema.model_fields
    if 'num_workers' in nested or plugin is dataset_plugins.RandomDatasetPlugin:
        fields.append('num_workers')
    arguments = [key for key in nested if key != 'num_workers']
    # Length matching injects OpenAI Chat's max_tokens and the ignore_eos extension.
    if 'match_output_length' in arguments and api != 'openai':
        arguments.remove('match_output_length')
    defaults = {}
    choices = {'data_source': ['modelscope', 'huggingface'], 'image_format': ['RGB', 'RGBA']}
    for key in fields + arguments:
        field = PerfArguments.model_fields[key] if key in fields else nested[key]
        if field.is_required():
            required.append(key)
        else:
            defaults[key] = field.default
        if field.annotation is bool:
            choices[key] = ['true', 'false']
        elif get_origin(field.annotation) is Literal:
            choices[key] = list(get_args(field.annotation))
    if 'data_source' in fields:
        defaults['data_source'] = 'modelscope'
    requires = {}
    excluded_by = {'data_source': 'dataset_path'} if 'data_source' in fields else {}
    if 'target_input_len' in arguments:
        requires.update(input_len_mode='target_input_len', prefix_file='target_input_len', prefix_role='prefix_file')
        excluded_by.update(min_prompt_length='target_input_len', max_prompt_length='target_input_len')
    if swe:
        excluded_by.update({key: 'dataset_path' for key in [*arguments, 'num_workers', 'min_turns', 'max_turns']})
    return PerfDatasetOption(
        choices={key: choices[key] for key in fields + arguments if key in choices},
        requires=requires,
        excluded_by=excluded_by,
        fields=fields,
        required=required,
        arguments=arguments,
        defaults=defaults,
        multi_turn=multi,
        trace=trace,
        vision=issubclass(plugin, _VISION),
        tokenizer_without_file=swe,
    )


@bp_perf.get('/options')
def performance_options() -> Response:
    """List registered datasets and their configuration without loading any data."""
    api = request.args.get('api', 'openai')
    datasets = {
        name: option
        for name in sorted(DatasetRegistry.all_classes())
        if (option := _dataset_option(name, api)) is not None
    }
    return json_response(
        PerfOptionsResponse, {'datasets': datasets, 'default_dataset': PerfArguments.model_fields['dataset'].default}
    )


def _validate_performance_config(args: PerfArguments) -> None:
    plugin = ApiRegistry.get_class(args.api)
    if plugin.process_request is ApiPluginBase.process_request:
        raise ValueError('This API protocol does not implement HTTP benchmarking; use a supported protocol')
    DatasetRegistry.get_class(args.dataset)
    if any(not math.isfinite(rate) or (rate != -1 and rate <= 0) for rate in args.rate):
        raise ValueError('Rate must be -1 (unlimited) or positive')
    if any(number <= 0 for number in args.number):
        raise ValueError('Request counts must be positive integers')
    if args.min_tokens is not None and args.min_tokens < 0:
        raise ValueError('Min Tokens cannot be negative')
    if isinstance(args.max_tokens, int):
        if args.max_tokens <= 0:
            raise ValueError('Max Tokens must be positive')
        if args.min_tokens is not None and args.min_tokens > args.max_tokens:
            raise ValueError('Min Tokens cannot exceed Max Tokens')
    if args.dataset == 'random' and not args.tokenizer_path:
        raise ValueError('The random dataset requires tokenizer_path')
    if any(low < 0 for low, _ in args.prompt_length_pairs()):
        raise ValueError('Invalid prompt length range')


def _validate_dataset_fields(args: PerfArguments, option: PerfDatasetOption) -> None:
    for field in option.required:
        if field in option.fields and not getattr(args, field):
            raise ValueError(f'{args.dataset} requires {field}')
    if 'image_format' in option.choices and args.image_format not in option.choices['image_format']:
        raise ValueError('Unsupported image format')
    if option.tokenizer_without_file and not args.dataset_path and not args.tokenizer_path:
        raise ValueError('Live dataset construction requires tokenizer_path')
    if option.trace and not args.open_loop:
        raise ValueError('workload_trace requires open_loop')
    if option.multi_turn and not args.multi_turn:
        raise ValueError(f'{args.dataset} requires multi_turn')
    if args.prefix_length < 0 or args.dataset_offset < 0 or args.prefix_count < 1:
        raise ValueError('Invalid prefix length, count or dataset offset')
    if args.max_turns is not None and args.max_turns < args.min_turns:
        raise ValueError('max_turns must be at least min_turns')
    if args.min_turns < 1 or min(args.image_width, args.image_height, args.image_num) < 1:
        raise ValueError('Turns and image dimensions must be positive')
    if (args.dataset_args or {}).get('target_input_len') is not None and not args.tokenizer_path:
        raise ValueError('target_input_len requires tokenizer_path')


def _performance_config(data: dict) -> PerfArguments:
    if not isinstance(data, dict) or not data:
        raise ValueError('Request body must be a JSON object')
    data.setdefault('api', 'openai')
    if not isinstance(data['api'], str) or not isinstance(data.get('dataset', ''), str):
        raise ValueError('Invalid API or dataset name')
    if data['api'] not in ('local', 'local_vllm') or data.get('url'):
        validate_http_endpoint(data.get('url'))
        data['url'] = data['url'].strip()
    try:
        args = PerfArguments.from_dict(data)
    except (ValueError, TypeError, AttributeError):
        raise ValueError('Invalid performance configuration') from None
    _validate_performance_config(args)
    return args


def _dataset_settings(args: PerfArguments) -> tuple[PerfDatasetOption, BaseDatasetArgs]:
    option = _dataset_option(args.dataset, args.api)
    if option is None:
        raise ValueError('Dataset incompatible with selected API')
    if args.api in _WEB_APIS:
        _validate_dataset_fields(args, option)
    try:
        nested = DatasetRegistry.get_class(args.dataset).args_schema.model_validate(args.dataset_args or {})
    except ValueError:
        raise ValueError('Invalid dataset_args for the selected dataset') from None
    if option.trace and getattr(nested, 'match_output_length', False) and 'match_output_length' not in option.arguments:
        raise ValueError('match_output_length requires an OpenAI Chat endpoint supporting ignore_eos')
    return option, nested


@bp_perf.post('/preview')
def preview_performance() -> Response:
    """Resolve task-form arguments without connecting, loading files or scheduling work."""
    data = request.get_json()
    try:
        args = _performance_config(data)
        option, nested = _dataset_settings(args)
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400
    # Only fields selected by the server are eligible. Paths remain in the local draft.
    values = {
        key: getattr(args, key) for key in option.fields if key not in {'dataset_path', 'tokenizer_path', 'data_source'}
    }
    if 'data_source' in option.fields and not args.dataset_path:
        values['data_source'] = args.data_source or option.defaults['data_source']
    if args.open_loop:
        values.pop('parallel', None)
    if option.trace and 'number' not in data:
        values.pop('number', None)
    for key in option.arguments:
        value = getattr(nested, key)
        if key not in {'prefix_file', 'model_override', 'model_mapping'} and value is not None:
            values[key] = value
    params = {**data, **(data.get('dataset_args') or {})}
    for key, parent in option.requires.items():
        if not params.get(parent):
            values.pop(key, None)
    for key, parent in option.excluded_by.items():
        if params.get(parent):
            values.pop(key, None)
    return json_response(
        PerfPreviewResponse,
        {'dataset': args.dataset, 'values': values, 'supplied': sorted(params.keys() & values.keys())},
    )


@bp_perf.route('/invoke', methods=['POST'])
def run_performance_test():
    """Run a performance benchmark task (blocking).

    Returns the benchmark result when the task completes.
    """
    data = request.get_json()
    if not isinstance(data, dict) or not data:
        return jsonify({'error': 'Request body must be a JSON object'}), 400

    task_id = request.headers.get('EvalScope-Task-Id')
    if not task_id:
        return jsonify({'error': 'EvalScope-Task-Id header is required'}), 400
    try:
        validate_task_id(task_id)
    except ValueError as e:
        return jsonify({'error': str(e)}), 400

    try:
        perf_args = _performance_config(data)
        if perf_args.api in _WEB_APIS:
            _dataset_settings(perf_args)
    except ValueError as error:
        return jsonify({'error': str(error)}), 400

    perf_args.no_timestamp = True
    perf_args.outputs_dir = os.path.join(OUTPUT_DIR, task_id)
    perf_args.name = 'perf'
    perf_args.enable_progress_tracker = True
    # Local servers may still be starting. Trace replay needs the per-request model and headers.
    if perf_args.api.startswith('local') or not DatasetRegistry.get_class(perf_args.dataset).requires_model:
        perf_args.no_test_connection = True

    logger.info(f'[{task_id}] Running performance benchmark for model: {perf_args.model}')
    logger.info(f'[{task_id}] Endpoint: {sanitize_endpoint(perf_args.url)}')

    create_log_file(task_id, os.path.join('perf', 'benchmark.log'))

    task_meta = build_task_info(task_id, 'perf', perf_args, perf_args.alias)
    try:
        result = run_in_subprocess(run_perf_wrapper, perf_args, task_id=task_id, task_meta=task_meta)
        serialized = serialize_result(result)
        if isinstance(serialized, dict) and _all_requests_failed(serialized):
            error_msg = 'All requests failed. Check the task log for details.'
            finish_task(task_id, 'error')
            logger.error(f'[{task_id}] Task failed: {error_msg}')
            body = {'status': 'error', 'task_id': task_id, 'error': error_msg}
            if isinstance(result, SLAResult):
                body['result'] = serialized
                body['table'] = _build_perf_table(result, api_type=perf_args.api)
            return jsonify(body), 500
        table_str = _build_perf_table(result, api_type=perf_args.api)
        finish_task(task_id, 'completed')
        logger.info(f'[{task_id}] Task completed successfully')
        return json_response(
            EvalInvokeResponse,
            {'status': 'completed', 'task_id': task_id, 'result': serialized, 'table': table_str},
        )
    except TaskStoppedError:
        finish_task(task_id, 'stopped')
        logger.info(f'[{task_id}] Task stopped by user.')
        return json_response(EvalInvokeResponse, {'status': 'stopped', 'task_id': task_id})
    except Exception as e:
        finish_task(task_id, 'error')
        logger.error(f'[{task_id}] Task failed: {e}')
        return jsonify({'status': 'error', 'task_id': task_id, 'error': 'Task failed; check the task log'}), 500


@bp_perf.route('/stop', methods=['POST'])
def stop_performance_test():
    """Stop a running performance benchmark task.

    Query params:
        task_id (str): the task identifier
    """
    task_id = request.args.get('task_id')
    if not task_id:
        return jsonify({'error': 'task_id is required'}), 400

    try:
        validate_task_id(task_id)
        stopped = stop_process(task_id)
    except ValueError:
        return jsonify({'error': 'Invalid task_id'}), 400
    if stopped:
        return json_response(TaskStatusResponse, {'status': 'stopped', 'task_id': task_id})
    else:
        return jsonify({'error': f'No running task found for task_id: {task_id}'}), 404


@bp_perf.route('/report', methods=['GET'])
def get_performance_report():
    """Get the HTML performance report for a completed task.

    Query params:
        task_id (str): the task identifier
    """
    task_id = request.args.get('task_id')
    if not task_id:
        return jsonify({'error': 'task_id is required'}), 400

    try:
        validate_task_id(task_id)
    except ValueError as e:
        return jsonify({'error': str(e)}), 400

    try:
        report_file = perf_archive.ensure_history_report(OUTPUT_DIR, os.path.join(task_id, 'perf'))
        return _send_safe_perf_report(report_file)
    except PerfArchiveError as e:
        return jsonify({'error': e.message}), e.status


@bp_perf.route('/log', methods=['GET'])
def get_performance_log():
    """Get performance benchmark log content with pagination.

    Query params:
        task_id    (str): the task identifier
        start_line (int, optional): if not provided, read last `page` lines from end
        page       (int): number of lines to read (default 500)

    Returns:
        dict with text, head_line, tail_line, total_lines
    """
    task_id = request.args.get('task_id')
    if not task_id:
        return jsonify({'error': 'task_id is required'}), 400

    start_line = request.args.get('start_line', type=int)
    page = request.args.get('page', 500, type=int)

    try:
        result = get_log_content(task_id, os.path.join('perf', 'benchmark.log'), start_line, page)
        return json_response(LogResponse, result)
    except Exception as e:
        logger.error(f'Failed to get performance log: {str(e)}')
        return jsonify({'error': str(e)}), 500


@bp_perf.route('/progress', methods=['GET'])
def get_performance_progress():
    """Get the real-time hierarchical progress of a running perf benchmark task.

    Query params:
        task_id (str): the task identifier
    """
    task_id = request.args.get('task_id')
    if not task_id:
        return jsonify({'error': 'task_id is required'}), 400

    try:
        validate_task_id(task_id)
    except ValueError:
        return jsonify({'error': 'Invalid task_id'}), 400
    try:
        progress_file = task_file_path(task_id, os.path.join('perf', 'progress.json'))
        with open(progress_file, 'r', encoding='utf-8') as f:
            progress = json.load(f)
        return json_response(ProgressResponse, progress)
    except ValueError:
        return jsonify({'error': 'Invalid progress data or path'}), 400
    except FileNotFoundError:
        return json_response(ProgressResponse, {'percent': 0.0})
    except Exception as e:
        logger.error(f'Failed to get progress for task {task_id}: {e}')
        return jsonify({'error': str(e)}), 500


# ------------------------------------------------------------------
# Historical perf-run archive
#
# These endpoints stay thin: request parsing + JSON/error translation only.
# All discovery / view-model / chart / paging logic lives in
# :mod:`evalscope.service.perf_archive`.
# ------------------------------------------------------------------


@bp_perf.route('/list', methods=['GET'])
def list_perf_runs():
    """List historical performance-benchmark runs discovered under the output root.

    Query params:
        root_path (str): output root directory (optional; falls back to config)
    """
    try:
        root = _root_path()
        if not root or not os.path.isdir(root):
            return jsonify({'error': 'root_path is required and must be an existing directory'}), 400

        runs = perf_archive.list_run_summaries(root)
        # The run list exposes its numbers under stable API paths, so the semantics map is keyed
        # by those paths. The run objects themselves are unchanged.
        semantics = resolve_perf_semantics(('best_rps', 'best_latency', 'success_rate'))
        return json_response(
            ListPerfRunsResponse,
            {
                'runs': runs,
                'total': len(runs),
                'metric_semantics': semantics,
            },
        )
    except Exception as e:
        logger.error(f'Failed to list perf runs: {e}')
        return jsonify({'error': str(e)}), 500


@bp_perf.route('/detail', methods=['GET'])
def get_perf_detail():
    """Return native-render metadata for a single perf-run directory.

    Query params:
        root_path (str): output root directory
        path      (str): run directory path relative to root
    """
    rel_path = request.args.get('path')
    if not rel_path:
        return jsonify({'error': 'path is required'}), 400
    try:
        return json_response(PerfDetailResponse, perf_archive.build_run_detail(_root_path(), rel_path))
    except PerfArchiveError as e:
        return jsonify({'error': e.message}), e.status
    except Exception as e:
        logger.error(f'Failed to load perf detail for {rel_path}: {e}')
        return jsonify({'error': str(e)}), 500


@bp_perf.route('/chart', methods=['GET'])
def get_perf_chart():
    """Render a single chart as standalone Plotly HTML for a perf run.

    Query params:
        root_path  (str): output root directory
        path       (str): run directory path relative to root
        chart_type (str): sweep (latency|ttft|tpot|rps|throughput|success) or
                          per-run (percentile_latency|percentile_token|
                          req_latency|req_ttft_tpot|req_tokens|req_success)
        run        (str): required for per-run chart types; the run sub-dir name
        theme      (str): 'dark' (default) or 'light'
    """
    rel_path = request.args.get('path')
    chart_type = request.args.get('chart_type', 'latency')
    run_name = request.args.get('run')
    theme = 'light' if request.args.get('theme') == 'light' else 'dark'
    if not rel_path:
        return jsonify({'error': 'path is required'}), 400
    try:
        html = perf_archive.render_chart(_root_path(), rel_path, chart_type, run_name, theme)
        return html, 200, {'Content-Type': 'text/html'}
    except PerfArchiveError as e:
        return jsonify({'error': e.message}), e.status
    except Exception as e:
        logger.error(f'Failed to render perf chart {chart_type} for {rel_path}: {e}')
        return jsonify({'error': str(e)}), 500


@bp_perf.route('/compare/chart', methods=['GET'])
def get_perf_compare_chart():
    """Overlay a single sweep metric across multiple perf-run directories.

    Query params:
        root_path  (str): output root directory
        paths      (str): ';'-separated run directory paths (relative to root)
        chart_type (str): sweep metric (latency|ttft|tpot|rps|throughput|success)
        theme      (str): 'dark' (default) or 'light'
        x_axis     (str): 'workload' (default) or 'input_length'
    """
    paths_raw = request.args.get('paths', '')
    chart_type = request.args.get('chart_type', 'rps')
    theme = 'light' if request.args.get('theme') == 'light' else 'dark'
    x_axis = request.args.get('x_axis', 'workload')
    if x_axis not in ('workload', 'input_length'):
        return jsonify({'error': f'Unknown x_axis: {x_axis}'}), 400
    rel_paths = [p for p in paths_raw.split(';') if p.strip()]
    if not rel_paths:
        return jsonify({'error': 'paths is required'}), 400
    try:
        html = perf_archive.render_compare_chart(_root_path(), rel_paths, chart_type, theme, x_axis=x_axis)
        return html, 200, {'Content-Type': 'text/html'}
    except PerfArchiveError as e:
        return jsonify({'error': e.message}), e.status
    except Exception as e:
        logger.error(f'Failed to render perf compare chart {chart_type}: {e}')
        return jsonify({'error': str(e)}), 500


@bp_perf.route('/runs', methods=['GET'])
def list_perf_run_details():
    """List individual runs (parallel_*/rate_*) within a perf-run directory.

    Query params:
        root_path (str): output root directory
        path      (str): run directory path relative to root
    """
    rel_path = request.args.get('path')
    if not rel_path:
        return jsonify({'error': 'path is required'}), 400
    try:
        items = perf_archive.list_run_items(_root_path(), rel_path)
        return json_response(PerfRunsListResponse, {'runs': items, 'total': len(items)})
    except PerfArchiveError as e:
        return jsonify({'error': e.message}), e.status
    except Exception as e:
        logger.error(f'Failed to list perf run details for {rel_path}: {e}')
        return jsonify({'error': str(e)}), 500


@bp_perf.route('/requests', methods=['GET'])
def get_perf_requests():
    """Return paginated per-request records (from benchmark_data.db) for one run.

    Query params:
        root_path (str): output root directory
        path      (str): run directory path relative to root
        run       (str): the run sub-dir name (parallel_*/rate_*)
        status    (str): optional 'success' | 'failed' filter
        page      (int): 1-based page (default 1)
        page_size (int): rows per page (default 50, max 500)
    """
    rel_path = request.args.get('path')
    run_name = request.args.get('run')
    if not rel_path or not run_name:
        return jsonify({'error': 'path and run are required'}), 400
    try:
        result = perf_archive.query_request_page(
            _root_path(),
            rel_path,
            run_name,
            request.args.get('status'),
            request.args.get('page', 1, type=int),
            request.args.get('page_size', 50, type=int),
        )
        return json_response(PerfRequestsResponse, result)
    except PerfArchiveError as e:
        return jsonify({'error': e.message}), e.status
    except Exception as e:
        logger.error(f'Failed to load perf requests for {rel_path}/{run_name}: {e}')
        return jsonify({'error': str(e)}), 500


@bp_perf.route('/history/report', methods=['GET'])
def get_perf_history_report():
    """Serve (or lazily generate) the full HTML report for a historical perf run.

    Query params:
        root_path (str): output root directory
        path      (str): run directory path relative to root
    """
    rel_path = request.args.get('path')
    if not rel_path:
        return jsonify({'error': 'path is required'}), 400
    try:
        report_file = perf_archive.ensure_history_report(_root_path(), rel_path)
        return _send_safe_perf_report(report_file)
    except PerfArchiveError as e:
        return jsonify({'error': e.message}), e.status
    except Exception as e:
        logger.error(f'Failed to serve perf history report for {rel_path}: {e}')
        return jsonify({'error': str(e)}), 500


@bp_perf.route('/run', methods=['DELETE'])
def delete_perf_run() -> ResponseReturnValue:
    """Delete a historical perf-run directory under the output root.

    Query params:
        root_path (str): output root directory (optional; falls back to config)
        path      (str): run directory path relative to root

    Returns 403 when result deletion is disabled, or 409 for an active run.
    """
    if not current_app.config.get('ALLOW_RESULT_DELETION', False):
        return jsonify({'error': 'Result deletion is disabled'}), 403

    rel_path = request.args.get('path')
    if not rel_path:
        return jsonify({'error': 'path is required'}), 400

    # Running-task protection: in the service layout the run path is
    # ``<task_id>/perf``, so refuse deletion while that task is still active.
    segments = set(rel_path.replace('\\', '/').strip('/').split('/'))
    running = segments & active_task_ids()
    if running:
        return jsonify({'error': f'Task is still running: {sorted(running)[0]}'}), 409

    try:
        perf_archive.delete_run(_root_path(), rel_path)
        return json_response(DeletePerfRunResponse, {'success': True, 'path': rel_path})
    except PerfArchiveError as e:
        return jsonify({'error': e.message}), e.status
    except Exception as e:
        logger.error(f'Failed to delete perf run {rel_path}: {e}')
        return jsonify({'error': str(e)}), 500

import json
import math
import os
import re
from typing import Any, Dict, List
from urllib.parse import urlsplit

from flask import Blueprint, Response, current_app, jsonify, request, send_file
from pydantic import ValidationError
from tabulate import tabulate

from evalscope.agent.external.config import ExternalAgentConfig
from evalscope.api.agent import NativeAgentConfig
from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.benchmark.adapters.agent_adapter import AgentLoopAdapter
from evalscope.api.model.generate_config import GenerateConfig
from evalscope.api.registry import (
    BENCHMARK_REGISTRY,
    list_agent_tools,
    list_environments,
    list_runners,
    list_strategies,
)
from evalscope.api.sandbox.e2b import validate_grader_settings
from evalscope.config import JudgeConfig, SandboxTaskConfig, TaskConfig
from evalscope.constants import EvalType, ScoringPolicy
from evalscope.report import Report
from evalscope.report.combinator import get_display_data_frame, get_report_list
from evalscope.service.api_models import (
    ActiveTaskInfo,
    BenchmarksResponse,
    EvalInvokeResponse,
    EvalOptionsResponse,
    EvalPreviewResponse,
    LogResponse,
    ProgressResponse,
    TaskStatusResponse,
)
from evalscope.utils.argument_utils import get_secret_value
from evalscope.utils.logger import get_logger
from evalscope.utils.uri_utils import validate_http_endpoint

from ..api_models.eval import BenchmarkOptions, BenchmarkSelection
from ..responses import json_response
from ..utils import (
    DEFAULT_MULTIMODAL_BENCHMARKS,
    DEFAULT_TEXT_BENCHMARKS,
    OUTPUT_DIR,
    TaskStoppedError,
    build_benchmark_entry,
    build_task_info,
    create_log_file,
    discover_all_benchmarks,
    finish_task,
    get_log_content,
    read_task_manifest,
    run_eval_wrapper,
    run_in_subprocess,
    serialize_result,
    stop_process,
    task_file_path,
    validate_task_id,
)

logger = get_logger()

bp_eval = Blueprint('eval', __name__, url_prefix='/api/v1/eval')

_COLUMN_ZH = {
    'Model': '模型',
    'Dataset': '数据集',
    'Metric': '指标',
    'Subset': '子集',
    'Num': '数量',
    'Correct': '正确数',
    'Score': '得分',
}


def _build_result_table(work_dir: str) -> str:
    """Build a Markdown pipe-table from the JSON report files in *work_dir*/reports.

    Returns an empty string when no reports are found or on any error.
    """
    try:
        reports_dir = os.path.join(work_dir, 'reports')
        report_list = get_report_list([reports_dir])
        if not report_list:
            return ''
        df = get_display_data_frame(report_list, flatten_metrics=True, flatten_categories=True)
        _CAT_LEVEL_NAMES = ['类别', '子类别', '细分类别']
        new_cols = {}
        for col in df.columns:
            if col in _COLUMN_ZH:
                new_cols[col] = _COLUMN_ZH[col]
            elif col.startswith('Cat.'):
                try:
                    level = int(col[4:])
                    new_cols[col] = _CAT_LEVEL_NAMES[level] if level < len(_CAT_LEVEL_NAMES) else f'类别{level}'
                except ValueError:
                    new_cols[col] = col.replace('Cat.', '类别')
        df = df.rename(columns=new_cols)
        return tabulate(df, headers=df.columns, tablefmt='pipe', showindex=False, disable_numparse=True)
    except Exception as e:
        logger.warning(f'Failed to build result table: {e}')
        return ''


_REQUIRED_FIELDS = ['model', 'datasets', 'api_url']


class RequestValidationError(Exception):
    """Raised by _parse_request when the incoming request is invalid."""

    def __init__(self, message: str, status_code: int = 400, *, field: str | None = None) -> None:
        self.field = field
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@bp_eval.errorhandler(RequestValidationError)
def _handle_validation_error(exc: RequestValidationError):
    return jsonify({'error': exc.message, **({'field': exc.field} if exc.field else {})}), exc.status_code


def _request_body() -> dict:
    data = request.get_json()
    if not isinstance(data, dict) or not data:
        raise RequestValidationError('Request body must be a JSON object')

    for field in _REQUIRED_FIELDS:
        if field not in data:
            raise RequestValidationError(f'{field} is required')

    if not isinstance(data['model'], str) or not data['model'].strip():
        raise RequestValidationError('Model is required', field='model')
    names = data['datasets']
    if not isinstance(names, list) or not names or any(not isinstance(n, str) or not n.strip() for n in names):
        raise RequestValidationError('Select one or more datasets', field='datasets')
    data['datasets'] = [name.strip() for name in names]
    try:
        validate_http_endpoint(data.get('api_url'))
    except ValueError as e:
        raise RequestValidationError(str(e)) from e
    data['api_url'] = data['api_url'].strip()
    return data


def _parse_request() -> tuple[dict, str]:
    data = _request_body()
    task_id = request.headers.get('EvalScope-Task-Id')
    if not task_id:
        raise RequestValidationError('EvalScope-Task-Id header is required')

    try:
        validate_task_id(task_id)
    except ValueError as e:
        raise RequestValidationError(str(e)) from e

    return data, task_id


def _validate_e2b_connection(manager: dict) -> None:
    from evalscope.api.sandbox.e2b import matches_service_connection

    api_url = manager.get('api_url')
    domain = manager.get('domain')
    if api_url:
        try:
            validate_http_endpoint(api_url)
            if urlsplit(api_url).query or urlsplit(api_url).fragment:
                raise ValueError('Unexpected query or fragment')
        except ValueError:
            raise RequestValidationError(
                'E2B service API URL must be HTTP(S) without credentials, query or fragment'
            ) from None
    if domain:
        try:
            parsed = urlsplit(f'//{domain}')
            if (
                not parsed.hostname
                or domain != parsed.netloc
                or parsed.username is not None
                or any(character.isspace() for character in domain)
            ):
                raise ValueError('Invalid hostname')
            parsed.port
        except ValueError:
            raise RequestValidationError('E2B sandbox domain must be a hostname, with an optional port') from None

    if get_secret_value(manager.get('api_key')):
        return
    if not matches_service_connection(domain, api_url):
        raise RequestValidationError('An E2B API key is required for a custom E2B connection', field='sandboxE2BKey')


_GENERATION_FIELDS = GenerateConfig.model_fields.keys() - {
    'batch_size',
    'n',
    'height',
    'width',
    'num_inference_steps',
    'guidance_scale',
}


def _resolve_benchmarks(names: list[str]) -> BenchmarkSelection:
    # Unknown custom names must not force eager discovery of every adapter.
    engines = {}
    per_dataset = {}
    benchmarks = {}
    for name in dict.fromkeys(names):
        if not BENCHMARK_REGISTRY.is_registered(name):
            continue
        meta = BENCHMARK_REGISTRY[name]
        benchmarks[name] = _benchmark_options(meta)
        engines[name] = meta.execution_environments or ()
        # Adapter-managed environments use dataset_args independently of TaskConfig.sandbox.
        environment = meta.extra_params.get('environment_type')
        if isinstance(environment, dict) and environment.get('choices'):
            per_dataset[name] = environment['choices']
    return BenchmarkSelection(environments=engines, dataset_environments=per_dataset, benchmarks=benchmarks)


def _benchmark_options(meta: BenchmarkMeta) -> BenchmarkOptions:
    adapter = meta.data_adapter
    from evalscope.api.benchmark.execution import HarnessSupport

    support = HarnessSupport.for_benchmark(meta)
    managed = support.harbor
    loop = issubclass(adapter, AgentLoopAdapter)
    standard = support.standard
    fixed = adapter.fixed_agent_fields if loop else ()
    grader = meta.extra_params.get('grader_template')
    grader_defaults = None
    if isinstance(grader, dict) and grader.get('required'):
        grader_defaults = {
            k: v for k, v in meta.get_extra_params().items() if k in ('agent_template', 'grader_timeout')
        }
    modes = ['native'] if standard or loop else []
    if support.external:
        modes.append('external')
    policy = getattr(adapter, 'scoring_policy', ScoringPolicy.RULE_DEFAULT)
    return BenchmarkOptions(
        inference='loop' if loop else ('single' if standard else 'managed'),
        modes=['external'] if managed else modes,
        strategy=adapter.strategy_name if loop else None,
        steps=adapter.max_steps_default if loop else None,
        owns_environment=support.owns_environment,
        e2b_official_only=loop and adapter.e2b_official_only,
        sandbox_default_fields=adapter.sandbox_default_fields if loop else None,
        scoring=policy.value,
        judge_requirements={
            'auto': 'required' if policy.judge_by_default else 'inactive',
            'rule': 'inactive' if policy.rule_supported else 'conflict',
            'llm': 'required',
            'llm_recall': 'required' if policy.rule_supported else 'conflict',
        },
        grader_defaults=grader_defaults,
        sandbox_template_pattern=adapter.sandbox_template_pattern if loop else None,
        fixed_agent_fields=fixed,
        position_swap=bool(getattr(adapter, 'supports_position_swap', False)),
        swap_default=bool(getattr(adapter, 'official_position_swap', False)),
        single_judge=loop and adapter.single_judge,
    )


def _validate_benchmark_settings(config: TaskConfig, selection: BenchmarkSelection) -> None:
    agent = config.agent_config
    sandbox = config.sandbox
    judge = config.judge
    for name, rules in selection.benchmarks.items():
        if rules.sandbox_default_fields is not None:
            unsupported = sandbox.default_config.keys() - rules.sandbox_default_fields
            if unsupported:
                raise RequestValidationError(
                    f'{name}: unsupported sandbox defaults: {", ".join(sorted(unsupported))}', field='sandbox'
                )
        template = sandbox.default_config.get('template')
        if (
            rules.sandbox_template_pattern
            and template
            and (not isinstance(template, str) or not re.fullmatch(rules.sandbox_template_pattern, template))
        ):
            raise RequestValidationError(f'{name}: expected <template_id>:<build_id>', field='sandboxE2BTemplate')
        if rules.e2b_official_only:
            manager = sandbox.manager_config
            if (
                manager.get('domain', 'e2b.app') != 'e2b.app'
                or manager.get('api_url', 'https://api.e2b.app') != 'https://api.e2b.app'
                or manager.keys() - {'domain', 'api_url', 'api_key'}
                or sandbox.pool_size is not None
            ):
                raise RequestValidationError(f'{name}: use the official E2B connection', field='sandbox')
        if agent and agent.mode not in rules.modes:
            raise RequestValidationError(f'{name}: unsupported agent mode {agent.mode}', field='agent_config')
        if isinstance(agent, ExternalAgentConfig):
            try:
                config.execution_route(name)
            except ValueError as exc:
                raise RequestValidationError(f'{name}: {exc}', field='agent_config') from None
        if rules.fixed_agent_fields and not BENCHMARK_REGISTRY[name].data_adapter.accepts_agent_config(agent):
            raise RequestValidationError(f'{name}: use the benchmark strategy and tools', field='agent_config')
        if rules.grader_defaults is not None:
            extra = config.dataset_args.get(name, {}).get('extra_params', {})
            if not isinstance(extra, dict):
                raise RequestValidationError(f'{name}: expected extra_params object', field='dataset_args')
            values = {**rules.grader_defaults, **extra}
            try:
                validate_grader_settings(
                    values.get('grader_template'), values['grader_timeout'], values.get('agent_template')
                )
            except ValueError as exc:
                raise RequestValidationError(f'{name}: {exc}', field='dataset_args') from None
        requirement = rules.judge_requirements[judge.strategy]
        if requirement == 'conflict':
            raise RequestValidationError(f'{name}: rule scoring is unavailable', field='judge')
        if requirement == 'required':
            try:
                judge = config.resolve_judge()
            except ValueError as exc:
                raise RequestValidationError(f'{name}: {exc}', field='judge') from None
        if rules.single_judge and (
            len(judge.models) != 1 or judge.repeats != 1 or judge.min_valid_judges != 1 or judge.position_swap == 'on'
        ):
            raise RequestValidationError(f'{name}: use one judge, one verdict and no position swap', field='judge')


@bp_eval.get('/options')
def evaluation_options() -> Response:
    """Return lightweight suggestions and constraints for the current selection."""
    selection = _resolve_benchmarks(request.args.get('datasets', '').split(','))
    rules = selection.benchmarks
    runners = (
        [name for name in list_runners() if name != 'mock']
        if all('external' in item.modes for item in rules.values())
        else []
    )
    if rules and all(getattr(BENCHMARK_REGISTRY[name].data_adapter, 'manages_trial', False) for name in rules):
        runners.append('terminus-2')
    return json_response(
        EvalOptionsResponse,
        {
            'datasets': discover_all_benchmarks(),
            **selection.model_dump(),
            'runners': runners,
            'strategies': list_strategies(),
            'tools': list_agent_tools(),
            'agent_environments': [name for name in list_environments() if name in ('local', 'docker', 'e2b')],
            'generation_fields': {
                'openai': ['temperature', 'reasoning_effort', 'enable_thinking', 'top_k'],
                'openai_responses': ['temperature', 'reasoning_effort'],
                'anthropic': ['temperature', 'reasoning_tokens', 'top_k'],
            },
            'group_fields': {
                'generation_config': sorted(_GENERATION_FIELDS),
                'judge': list(JudgeConfig.model_fields),
                'sandbox': list(SandboxTaskConfig.model_fields),
                'native': list(NativeAgentConfig.model_fields),
                'external': list(ExternalAgentConfig.model_fields),
            },
        },
    )


def _validate_web_fields(data: dict, selection: BenchmarkSelection) -> None:
    if data.keys() & {
        'work_dir',
        'dataset_dir',
        'enable_progress_tracker',
        'no_timestamp',
        'evalscope_version',
        'use_cache',
        'rerun_review',
        'dry_run',
    }:
        raise RequestValidationError('Output, cache and service settings cannot be supplied here')
    if 'model_id' in data:
        try:
            validate_task_id(data['model_id'])
        except (TypeError, ValueError):
            raise RequestValidationError('Invalid model ID', field='model_id') from None
    if data.keys() & {'use_sandbox', 'sandbox_type', 'sandbox_manager_config', 'stream', 'timeout'}:
        raise RequestValidationError('Use sandbox and generation_config for execution and generation settings')
    if isinstance(data.get('eval_config'), str):
        raise RequestValidationError('Use an inline evaluation configuration')
    generation = data.get('generation_config', {})
    if not isinstance(generation, dict) or generation.keys() - _GENERATION_FIELDS:
        raise RequestValidationError('Unsupported generation parameter', field='generation_config')
    if data.get('eval_type') != EvalType.ANTHROPIC_API and generation.keys() & {
        'anthropic_cache_control',
        'anthropic_cache_strategy',
    }:
        raise RequestValidationError('Prompt caching requires Anthropic Messages', field='generation_config')
    sandbox = data.get('sandbox')
    if sandbox is not None and not isinstance(sandbox, dict):
        raise RequestValidationError('Use a sandbox configuration object', field='sandbox')
    selected = None
    if isinstance(sandbox, dict):
        if sandbox.get('enabled') is False:
            selected = 'host'
        elif sandbox.get('enabled') is True:
            selected = sandbox.get('engine')
    engines, per_dataset = selection.environments, selection.dataset_environments
    shared = bool(data.get('agent_config') and selected and selected != 'host')
    if not shared and per_dataset and not any(engines.values()) and all(name in engines for name in data['datasets']):
        # An inactive sandbox draft must not affect validation or the effective environment.
        data.pop('sandbox', None)
    for name, environments in per_dataset.items():
        args = data.get('dataset_args')
        entry = args.get(name) if isinstance(args, dict) else None
        extra = entry.get('extra_params') if isinstance(entry, dict) else None
        if shared and selected in environments and (extra is None or isinstance(extra, dict)):
            extra = data.setdefault('dataset_args', {}).setdefault(name, {}).setdefault('extra_params', {})
            if extra.setdefault('environment_type', selected) != selected:
                raise RequestValidationError('Conflicting environment selections', field='sandbox')
        if not isinstance(extra, dict) or extra.get('environment_type') not in environments:
            raise RequestValidationError(f'Select an environment for {name}', field='dataset_args')
    for name, choices in engines.items():
        if choices and selected not in choices:
            raise RequestValidationError(
                f'Select an execution environment for {name} ({", ".join(choices)})', field='sandbox'
            )
    agent = data.get('agent_config')
    if selected == 'host' and any(engines.values()) and isinstance(agent, dict) and agent.get('mode') == 'external':
        if agent.get('environment') not in (None, 'local'):
            raise RequestValidationError('Conflicting environment selections', field='sandbox')
        data['agent_config'] = {**agent, 'environment': 'local'}
    # TaskConfig wraps missing manager credentials in a model-level validation error.
    if selected == 'e2b' and 'sandbox' in data and not os.getenv('E2B_API_KEY'):
        manager = sandbox.get('manager_config', {})
        if isinstance(manager, dict) and not manager.get('api_key'):
            raise RequestValidationError('E2B API key required', field='sandboxE2BKey')


def _build_task_config(data: dict, selection: BenchmarkSelection | None = None) -> TaskConfig:
    """Build a TaskConfig from request data with common defaults applied."""
    selection = selection or _resolve_benchmarks(data.get('datasets', []))
    data = TaskConfig.normalize_execution_input(data)
    _validate_web_fields(data, selection)
    if not data.get('eval_type') and not (data.get('agent_config') and data.get('api_url')):
        data['eval_type'] = EvalType.OPENAI_API

    from evalscope.api.sandbox.engine import SandboxConfigError, SandboxEngine, resolve_engine

    try:
        task_config = TaskConfig.from_dict(data)
    except ImportError:
        raise RequestValidationError(
            'Required evaluation dependencies are missing; install the selected feature extras'
        ) from None
    except SandboxConfigError:
        raise RequestValidationError(
            'Invalid sandbox configuration. Check the engine, connection credentials and benchmark compatibility.',
            field='sandbox',
        ) from None
    except (ValueError, TypeError) as exc:
        error = exc.__cause__ or exc
        field = None
        if isinstance(error, ValidationError):
            issue = error.errors(include_input=False)[0]
            if issue['type'] == 'agent_api_key':
                raise RequestValidationError(issue['msg'], field='apiKey') from None
            if issue['type'] == 'agent_protocol':
                raise RequestValidationError(issue['msg'], field='eval_type') from None
            if issue['type'] == 'e2b_bridge_batch_size':
                raise RequestValidationError(issue['msg'], field='batchSize') from None
            location = issue['loc']
            if location and location[0] in TaskConfig.model_fields:
                field = location[0]
        raise RequestValidationError(
            'Invalid evaluation configuration; check field names and types', field=field
        ) from None
    if task_config.eval_batch_size < 1 or task_config.repeats < 1:
        raise RequestValidationError('Batch size and repeats must be positive integers')
    generation = task_config.generation_config
    if generation.timeout is not None and (not math.isfinite(generation.timeout) or generation.timeout <= 0):
        raise RequestValidationError('Timeout must be positive')
    if generation.max_tokens is not None and generation.max_tokens < 1:
        raise RequestValidationError('Max Tokens must be a positive integer')
    if generation.temperature is not None and not 0 <= generation.temperature <= 2:
        raise RequestValidationError('Temperature must be between 0 and 2')
    if generation.top_p is not None and not 0 <= generation.top_p <= 1:
        raise RequestValidationError('Top P must be between 0 and 1')
    if task_config.sandbox and task_config.sandbox.enabled:
        try:
            sandbox_engine = resolve_engine(task_config.sandbox.engine)
            if task_config.sandbox.pool_size is not None and task_config.sandbox.pool_size < 1:
                raise ValueError('Invalid pool size')
            if task_config.sandbox.engine == 'docker' and task_config.sandbox.manager_config.get('base_url'):
                validate_http_endpoint(task_config.sandbox.manager_config['base_url'])
        except ValueError:
            raise RequestValidationError('Invalid sandbox engine, pool size or manager URL') from None
        if sandbox_engine is SandboxEngine.E2B:
            _validate_e2b_connection(task_config.sandbox.manager_config)
    if task_config.dataset_args:
        if any(
            not isinstance(value, dict) or 'execution_environments' in value
            for value in task_config.dataset_args.values()
        ):
            raise RequestValidationError(
                'Check dataset options. Execution requirements are set by the benchmark.', field='dataset_args'
            )
    _validate_benchmark_settings(task_config, selection)
    task_config.no_timestamp = True
    task_config.enable_progress_tracker = True
    if 'analysis_report' not in data:
        task_config.analysis_report = True
    analysis = task_config.resolved_analysis_config()
    if analysis is not None and analysis.level == 'diagnose':
        raise RequestValidationError('Start model analysis from the completed evaluation report.', field='settings')
    return task_config


def _all_results_empty(result) -> bool:
    """Return True when every dataset in the evaluation result produced no scores.

    This happens when ``ignore_errors=True`` and every sample failed. Native
    evaluation returns a mapping of benchmark names to :class:`Report` objects.

    Emptiness is the absence of metrics, not the absence of ``Report.score``: a report that scored
    metrics but could not name a primary one among them is a result, not an empty run.
    """
    if not result:
        return True
    if isinstance(result, Report):
        return not result.metrics
    if isinstance(result, dict):
        return all(_all_results_empty(v) for v in result.values())
    if isinstance(result, list):
        return all(_all_results_empty(r) for r in result)
    return False


def _extract_alias(data: dict) -> Any:
    """Pop the optional display alias out of the request payload.

    ``alias`` is a service-layer display label; TaskConfig forbids unknown
    fields, so it must be removed before ``TaskConfig.from_dict``.
    """
    alias = data.pop('alias', None)
    if isinstance(alias, str) and alias.strip():
        return alias.strip()
    return None


def _execute_task(task_id: str, task_config: TaskConfig, label: str = 'Task', task_meta: ActiveTaskInfo | None = None):
    """Run the evaluation subprocess and return a Flask response."""
    create_log_file(task_id, os.path.join('logs', 'eval_log.log'))
    try:
        result = run_in_subprocess(run_eval_wrapper, task_config, task_id=task_id, task_meta=task_meta)
        table_str = _build_result_table(task_config.work_dir)
        if _all_results_empty(result):
            error_msg = (
                'Evaluation completed but no results were produced. '
                'All samples may have failed. '
                'Check the evaluation log for details.'
            )
            finish_task(task_id, 'error')
            logger.error(f'[{task_id}] {label} produced empty results: {error_msg}')
            return jsonify({'status': 'error', 'task_id': task_id, 'error': error_msg}), 500
        finish_task(task_id, 'completed')
        logger.info(f'[{task_id}] {label} completed successfully')
        return json_response(
            EvalInvokeResponse,
            {'status': 'completed', 'task_id': task_id, 'result': serialize_result(result), 'table': table_str},
        )
    except TaskStoppedError:
        finish_task(task_id, 'stopped')
        logger.info(f'[{task_id}] {label} stopped by user.')
        return json_response(EvalInvokeResponse, {'status': 'stopped', 'task_id': task_id})
    except Exception as e:
        finish_task(task_id, 'error')
        logger.error(f'[{task_id}] {label} failed: {e}')
        return jsonify({'status': 'error', 'task_id': task_id, 'error': 'Task failed; check the task log'}), 500


def _inference_settings(config: TaskConfig, selection: BenchmarkSelection) -> dict[str, dict]:
    result = {}
    for name, rules in selection.benchmarks.items():
        agent = config.agent_config
        settings = result[name] = {'inference': agent.mode if agent else rules.inference}
        if isinstance(agent, NativeAgentConfig) and not rules.owns_environment:
            from evalscope.agent.runner import native_environment_name

            if rules.inference != 'loop' or agent.environment or agent.tools:
                if environment := native_environment_name(config):
                    settings['agent_environment'] = environment
        if isinstance(agent, NativeAgentConfig) or (not agent and rules.inference == 'loop'):
            settings['max_steps'] = (
                agent.max_steps if agent and ('max_steps' in agent.model_fields_set or not rules.steps) else rules.steps
            )
            settings['strategy'] = (
                agent.strategy
                if agent and ('strategy' in agent.model_fields_set or not rules.strategy)
                else rules.strategy
            )
    return result


def _eval_task_info(
    task_id: str, config: TaskConfig, alias: str | None, selection: BenchmarkSelection
) -> ActiveTaskInfo:
    steps = {
        name: values['max_steps']
        for name, values in _inference_settings(config, selection).items()
        if values.get('max_steps') is not None
    }
    return build_task_info(task_id, 'eval', config, alias, agent_steps=steps)


@bp_eval.post('/preview')
def preview_evaluation() -> Response:
    """Resolve the same defaults as invoke without scheduling a run or returning arbitrary extensions."""
    data = _request_body()
    _extract_alias(data)
    selection = _resolve_benchmarks(data['datasets'])
    config = _build_task_config(data, selection)
    sandbox = config.sandbox
    environment = sandbox.engine if sandbox.enabled else None
    if not sandbox.enabled and any('host' in choices for choices in selection.environments.values()):
        environment = 'host'
    generation = config.generation_config.model_dump(
        include={
            'timeout',
            'stream',
            'max_tokens',
            'temperature',
            'top_p',
            'top_k',
            'seed',
            'retries',
            'retry_interval',
            'reasoning_tokens',
            'frequency_penalty',
            'presence_penalty',
            'do_sample',
            'logprobs',
        },
        exclude_none=True,
    )
    settings = {
        'judge.repeats': config.judge.repeats,
        'judge.position_swap': config.judge.position_swap,
        'judge.min_valid_judges': config.judge.min_valid_judges,
        'dataset_hub': config.dataset_hub,
        'seed': config.seed,
        'ignore_errors': config.ignore_errors,
        'collect_perf': config.collect_perf,
        'analysis_report': bool(config.analysis_report),
        'debug': config.debug,
        'judge.strategy': config.judge.strategy,
        'judge.aggregation': config.judge.aggregation,
        'judge.models': len(config.judge.models)
        or int(
            any(rule.judge_requirements[config.judge.strategy] == 'required' for rule in selection.benchmarks.values())
        ),
    }
    if config.eval_type in (EvalType.OPENAI_API, EvalType.OPENAI_RESPONSES_API):
        from evalscope.models.utils.openai import is_openai_official_endpoint, is_openai_reasoning_model

        if is_openai_official_endpoint(config.api_url) and is_openai_reasoning_model(config.model):
            settings['request.omit_sampling'] = True
    if config.eval_type == EvalType.ANTHROPIC_API:
        settings['request.max_tokens'] = generation.get('max_tokens', 4096)
    thinking = (config.generation_config.extra_body or {}).get('enable_thinking')
    if isinstance(thinking, bool):
        generation['extra_body.enable_thinking'] = thinking
    if config.agent_config:
        if isinstance(config.agent_config, ExternalAgentConfig):
            settings['agent_config.framework'] = config.agent_config.framework
            for name in config.datasets:
                route = config.execution_route(name)
                settings[f'{name}.agent_environment'] = route.engine
                settings['agent_config.route'] = route.route
                if route.route != 'harbor':
                    settings['agent_config.timeout'] = config.agent_config.timeout
                if route.cli_controls_generation:
                    generation.clear()
                    settings.pop('request.max_tokens', None)
                    settings.pop('request.omit_sampling', None)
                    settings['agent_config.cli_generation'] = True
            settings['agent_config.protocol'] = config.eval_type
        if isinstance(config.agent_config, NativeAgentConfig) and 'max_steps' in config.agent_config.model_fields_set:
            settings['agent.max_steps'] = config.agent_config.max_steps
        settings['agent.mode'] = config.agent_config.mode
    for name, inference in _inference_settings(config, selection).items():
        settings.update({f'{name}.{key}': value for key, value in inference.items()})
    for name in selection.dataset_environments:
        settings[f'{name}.environment_type'] = config.dataset_args[name]['extra_params']['environment_type']
    for name, rules in selection.benchmarks.items():
        if rules.grader_defaults is not None:
            settings[f'{name}.grader_template'] = config.dataset_args[name]['extra_params']['grader_template']
    if sandbox.enabled:
        settings['sandbox.pool_size'] = sandbox.pool_size
    return json_response(
        EvalPreviewResponse,
        {
            'model': config.model,
            'model_id': config.model_id,
            'eval_type': config.eval_type,
            'datasets': config.datasets,
            'limit': config.limit,
            'eval_batch_size': config.eval_batch_size,
            'repeats': config.repeats,
            'environment': environment,
            'generation_config': generation,
            'settings': settings,
            'supplied': sorted(
                (
                    data.keys()
                    & {
                        'model_id',
                        'limit',
                        'eval_batch_size',
                        'repeats',
                        'seed',
                        'dataset_hub',
                        'analysis_report',
                        'ignore_errors',
                        'collect_perf',
                        'debug',
                    }
                )
                | {
                    f'generation_config.{k}'
                    for k in generation
                    if k in data.get('generation_config', {}) or k == 'extra_body.enable_thinking'
                }
                | {
                    f'judge.{k}'
                    for k in ('strategy', 'aggregation', 'repeats', 'position_swap', 'min_valid_judges')
                    if k in data.get('judge', {})
                }
            ),
        },
    )


@bp_eval.route('/invoke', methods=['POST'])
def run_evaluation():
    """Run a model evaluation task (blocking).

    Returns the evaluation result when the task completes.
    """
    data, task_id = _parse_request()
    alias = _extract_alias(data)

    selection = _resolve_benchmarks(data['datasets'])
    task_config = _build_task_config(data, selection)
    task_config.work_dir = os.path.join(OUTPUT_DIR, task_id)

    task_meta = _eval_task_info(task_id, task_config, alias, selection)

    logger.info(f'[{task_id}] Running evaluation task for model: {task_config.model}')
    logger.info(f'[{task_id}] Datasets: {task_config.datasets}')

    return _execute_task(task_id, task_config, label='Task', task_meta=task_meta)


@bp_eval.route('/stop', methods=['POST'])
def stop_evaluation():
    """Stop a running evaluation task.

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


@bp_eval.route('/resume/invoke', methods=['POST'])
def resume_evaluation():
    """Resume a previously interrupted evaluation task (blocking).

    Returns the evaluation result when the task completes.
    """
    data, task_id = _parse_request()
    alias = _extract_alias(data)

    work_dir = os.path.join(OUTPUT_DIR, task_id)
    if not os.path.isdir(work_dir):
        return jsonify({'error': f'Output directory not found for task_id: {task_id}'}), 404

    selection = _resolve_benchmarks(data['datasets'])
    task_config = _build_task_config(data, selection)
    task_config.work_dir = work_dir
    task_config.use_cache = work_dir
    task_config.rerun_review = True

    existing_manifest = read_task_manifest(work_dir)
    if alias is None and existing_manifest:
        alias = existing_manifest.get('alias')
    task_meta = _eval_task_info(task_id, task_config, alias, selection)

    logger.info(f'[{task_id}] Running resume task, work_dir: {work_dir}')
    logger.info(f'[{task_id}] Model: {task_config.model}, Datasets: {task_config.datasets}')

    return _execute_task(task_id, task_config, label='Resume task', task_meta=task_meta)


@bp_eval.route('/progress', methods=['GET'])
def get_evaluation_progress():
    """Get the real-time hierarchical progress of a running evaluation task.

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
        progress_file = task_file_path(task_id, 'progress.json')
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


@bp_eval.route('/report', methods=['GET'])
def get_evaluation_report():
    """Get the HTML evaluation report for a completed task.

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

    report_file = os.path.join(OUTPUT_DIR, task_id, 'reports', 'report.html')
    if not os.path.exists(report_file):
        return jsonify({'error': f'Report not found for task_id: {task_id}'}), 404

    return send_file(report_file, mimetype='text/html')


@bp_eval.route('/log', methods=['GET'])
def get_evaluation_log():
    """Get evaluation log content with pagination.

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
        result = get_log_content(task_id, os.path.join('logs', 'eval_log.log'), start_line, page)
        return json_response(LogResponse, result)
    except Exception as e:
        logger.error(f'Failed to get evaluation log: {str(e)}')
        return jsonify({'error': str(e)}), 500


@bp_eval.route('/benchmarks', methods=['GET'])
def list_benchmarks():
    """Return the catalogue of supported benchmarks with descriptions.

    The list is split into two categories: ``text`` (LLM-only) and
    ``multimodal`` (VLM).  Descriptions are loaded from the ``_meta`` JSON
    files and post-processed: the H1 title and the last H2 section are
    stripped, then the remainder is split into per-section blocks.

    The default catalogue can be overridden at application startup by setting
    ``app.config['SUPPORTED_BENCHMARKS']`` to a dict with keys ``'text'`` and
    ``'multimodal'``, each containing a list of benchmark names.

    Query params:
        type (str, optional): Filter to ``'text'`` or ``'multimodal'`` only.
        all (str, optional): When ``'true'``, return *all* benchmarks discovered
            from the ``_meta`` directory instead of the curated default lists.
    """
    try:
        filter_type = request.args.get('type', '').lower()
        return_all = request.args.get('all', '').lower() == 'true'

        if return_all:
            # Discover every benchmark from _meta directory
            all_names = discover_all_benchmarks()
            all_entries = [build_benchmark_entry(name) for name in all_names]

            if filter_type == 'text':
                result = {'text': [e for e in all_entries if e.get('category') == 'llm']}
            elif filter_type == 'multimodal':
                result = {'multimodal': [e for e in all_entries if e.get('category') == 'vlm']}
            else:
                # Bucket by category. Besides text (llm) and multimodal (vlm),
                # the registry also has agent and aigc benchmarks which must not
                # be dropped from the catalogue.
                result = {
                    'text': [e for e in all_entries if e.get('category') == 'llm'],
                    'multimodal': [e for e in all_entries if e.get('category') == 'vlm'],
                    'agent': [e for e in all_entries if e.get('category') == 'agent'],
                    'aigc': [e for e in all_entries if e.get('category') == 'aigc'],
                }
        else:
            # Use the curated default lists (backward-compatible)
            cfg = current_app.config.get('SUPPORTED_BENCHMARKS', {})
            text_names: List[str] = cfg.get('text', DEFAULT_TEXT_BENCHMARKS)
            multimodal_names: List[str] = cfg.get('multimodal', DEFAULT_MULTIMODAL_BENCHMARKS)

            result: Dict[str, Any] = {}
            if filter_type in ('', 'text'):
                result['text'] = [build_benchmark_entry(name) for name in text_names]
            if filter_type in ('', 'multimodal'):
                result['multimodal'] = [build_benchmark_entry(name) for name in multimodal_names]

        if filter_type and filter_type not in ('text', 'multimodal'):
            return jsonify({'error': f"Unknown type '{filter_type}'. Use 'text' or 'multimodal'."}), 400

        return json_response(BenchmarksResponse, result)
    except Exception as e:
        logger.error(f'Failed to list benchmarks: {e}')
        return jsonify({'error': str(e)}), 500

"""Runtime benchmark specifications and cache identities for native evaluations."""

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Self, Set, Union

from pydantic import BaseModel, Field

from evalscope.api.model.generate_config import GenerateConfig
from evalscope.plugins import PluginInfo, plugin_identities_used_by
from evalscope.utils.io_utils import yaml_to_dict

if TYPE_CHECKING:
    from evalscope.api.benchmark import BenchmarkMeta, DataAdapter
    from evalscope.config import TaskConfig

EVALUATION_IDENTITY_SCHEMA_VERSION = 1
SHARED_SCORING_VERSION = 'v1.4'
"""Version of shared judge rendering, rule fallback, metric failure and answer parsing used in cache identities."""
_VERSION_RE = re.compile(r'^v\d+\.\d+$')
_SECRET_KEYS = {
    'api-key',
    'authorization',
    'password',
    'proxy-authorization',
    'secret',
    'token',
    'x-api-key',
    'x-auth-token',
}


class ResolvedBenchmarkDependency(BaseModel):
    """Published version and effective settings of a composite benchmark's member."""

    evaluation_version: str
    benchmark: 'ResolvedBenchmarkSpec'


class ResolvedBenchmarkSpec(BaseModel):
    """The resolved benchmark settings that affect an evaluation run."""

    name: str
    dataset_id: str
    dataset_hub: Optional[str] = None
    dataset_revision: Optional[str] = None
    eval_split: Optional[str] = None
    train_split: Optional[str] = None
    subset_list: list[str] = Field(default_factory=list)
    default_subset: str = 'default'
    prompt_template: Optional[str] = None
    few_shot_prompt_template: Optional[str] = None
    system_prompt: Optional[str] = None
    query_template: Optional[str] = None
    few_shot_num: int = 0
    few_shot_random: bool = False
    metric_list: list[Any] = Field(default_factory=list)
    answer_parser_version: Optional[str] = None
    aggregation: str = 'mean'
    primary_metric: Optional[Any] = None
    filters: Optional[Dict[str, Any]] = None
    shuffle: bool = False
    shuffle_choices: bool = False
    max_image_bytes: Optional[Union[int, str]] = None
    extra_params: Dict[str, Any] = Field(default_factory=dict)
    sandbox_config: Optional[Dict[str, Any]] = None
    resolved_route: Optional[str] = None
    dependencies: Dict[str, ResolvedBenchmarkDependency] = Field(default_factory=dict)

    @classmethod
    def from_adapter(cls, adapter: 'DataAdapter', task_config: 'TaskConfig') -> 'ResolvedBenchmarkSpec':
        """Resolve an adapter and its actual member benchmarks before validating cached reviews."""
        members = adapter.evaluation_dependencies()
        spec = cls.from_meta(adapter.benchmark_meta, task_config)
        spec.answer_parser_version = adapter.answer_parser_version
        spec.dependencies = {
            name: ResolvedBenchmarkDependency(
                evaluation_version=member.benchmark_meta.evaluation_version,
                benchmark=cls.from_adapter(member, task_config),
            )
            for name, member in sorted(members.items())
        }
        return spec

    @classmethod
    def from_meta(cls, meta: 'BenchmarkMeta', task_config: 'TaskConfig') -> 'ResolvedBenchmarkSpec':
        primary_metric = meta.primary_metric
        if primary_metric is not None and hasattr(primary_metric, 'model_dump'):
            primary_metric = primary_metric.model_dump(mode='json')
        dataset_source = meta.dataset_source
        return cls(
            name=meta.name,
            resolved_route=(
                task_config.execution_route(meta.name).route
                if getattr(task_config.agent_config, 'route', None) == 'auto'
                else None
            ),
            dataset_id=dataset_source.resolve_dataset_id(task_config.dataset_hub),
            dataset_hub=task_config.dataset_hub,
            dataset_revision=dataset_source.resolve_revision(task_config.dataset_hub),
            eval_split=meta.eval_split,
            train_split=meta.train_split,
            subset_list=list(meta.subset_list),
            default_subset=meta.default_subset,
            prompt_template=meta.prompt_template,
            few_shot_prompt_template=meta.few_shot_prompt_template,
            system_prompt=meta.system_prompt,
            query_template=meta.query_template,
            few_shot_num=meta.few_shot_num,
            few_shot_random=meta.few_shot_random,
            metric_list=meta.metric_list,
            aggregation=meta.aggregation,
            primary_metric=primary_metric,
            filters=dict(meta.filters) if meta.filters is not None else None,
            shuffle=meta.shuffle,
            shuffle_choices=meta.shuffle_choices,
            max_image_bytes=meta.max_image_bytes,
            extra_params=meta.get_extra_params(),
            sandbox_config=meta.sandbox_config,
        )


class CacheSource(BaseModel):
    """The direct cache identity force-reused by ``rerun_review``."""

    evaluation_version: str
    fingerprint: str
    inferred_legacy: bool = False
    prediction_reused: bool = True
    reuse_mode: str = 'rerun_review_override'


class BenchmarkEvaluationIdentity(BaseModel):
    """Published version and exact runtime fingerprint of one benchmark."""

    evaluation_version: str
    fingerprint: str
    shared_scoring_version: Optional[str] = None
    cache_source: Optional[CacheSource] = None
    review_pending: bool = False
    """A review rerun was started but has not completed successfully."""


class EvaluationIdentity(BaseModel):
    """All generated benchmark identities persisted in ``task_config.yaml``."""

    schema_version: int = EVALUATION_IDENTITY_SCHEMA_VERSION
    benchmarks: Dict[str, BenchmarkEvaluationIdentity] = Field(default_factory=dict)


def cache_source_for_identity(
    current: BenchmarkEvaluationIdentity,
    previous: Optional[BenchmarkEvaluationIdentity],
    inferred_legacy: bool,
    rerun_review: bool,
) -> Optional[CacheSource]:
    """Validate cache reuse and return its direct source when review is rerun.

    Normal cache reuse requires a complete identity match. ``rerun_review`` is
    the sole explicit override: it keeps old predictions and recomputes review
    results under the current evaluation version.
    """
    if previous is not None and previous.review_pending:
        if not rerun_review:
            raise ValueError(
                'Cached review rerun is incomplete. Use rerun_review=True to reuse predictions and '
                'finish rescoring before reusing reviews.'
            )
        return previous.cache_source or CacheSource(
            evaluation_version='unknown', fingerprint='unknown', inferred_legacy=True
        )
    if previous is not None and previous.fingerprint == current.fingerprint:
        if not rerun_review:
            return previous.cache_source
        return CacheSource(
            evaluation_version=previous.evaluation_version,
            fingerprint=previous.fingerprint,
            inferred_legacy=inferred_legacy,
        )
    if not rerun_review:
        previous_label = previous.fingerprint if previous is not None else 'unknown'
        raise ValueError(
            'Cached evaluation identity does not match the current run '
            f'(previous={previous_label}, current={current.fingerprint}). '
            'Use rerun_review=True to explicitly reuse predictions and recompute reviews.'
        )
    if previous is None:
        return CacheSource(
            evaluation_version='unknown',
            fingerprint='unknown',
            inferred_legacy=True,
        )
    return CacheSource(
        evaluation_version=previous.evaluation_version,
        fingerprint=previous.fingerprint,
        inferred_legacy=inferred_legacy,
    )


def validate_evaluation_version(value: str) -> str:
    """Validate the public benchmark evaluation version."""
    if not _VERSION_RE.fullmatch(value):
        raise ValueError("evaluation_version must use the format 'v<major>.<minor>'")
    return value


def build_benchmark_identity(
    spec: ResolvedBenchmarkSpec,
    evaluation_version: str,
    task_config: 'TaskConfig',
) -> BenchmarkEvaluationIdentity:
    """Build a stable cache identity from effective evaluation semantics."""
    validate_evaluation_version(evaluation_version)
    task = _fingerprint_task_mapping(task_config.to_dict())
    plugins = plugin_identities_used_by(_registry_references(spec, task_config))
    return BenchmarkEvaluationIdentity(
        evaluation_version=evaluation_version,
        shared_scoring_version=SHARED_SCORING_VERSION,
        fingerprint=_benchmark_fingerprint(spec, evaluation_version, task, plugins),
    )


def _benchmark_fingerprint(
    spec: ResolvedBenchmarkSpec,
    evaluation_version: str,
    task: Dict[str, Any],
    plugins: list[dict[str, Optional[str]]],
) -> str:
    """Use the same cache key for new runs and verification of older snapshots."""
    payload = {
        'shared_scoring_version': SHARED_SCORING_VERSION,
        'evaluation_version': evaluation_version,
        'benchmark': _fingerprint_benchmark_spec(spec),
        'task': task,
    }
    if plugins:
        payload['plugins'] = plugins
    encoded = _canonical_json(_scrub_secrets(payload)).encode('utf-8')
    return f'sha256:{hashlib.sha256(encoded).hexdigest()}'


def build_evaluation_identity(
    specs: Dict[str, ResolvedBenchmarkSpec],
    versions: Dict[str, str],
    task_config: 'TaskConfig',
) -> EvaluationIdentity:
    """Build the generated identity block written to a native task config."""
    return EvaluationIdentity(
        benchmarks={name: build_benchmark_identity(spec, versions[name], task_config) for name, spec in specs.items()},
    )


def build_generated_evaluation_metadata(
    specs: Dict[str, ResolvedBenchmarkSpec],
    identity: EvaluationIdentity,
    previous_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build output metadata, preserving unselected benchmarks in the same model namespace."""
    resolved = {name: spec.model_dump(mode='json') for name, spec in specs.items()}
    previous_identity = _identity_from_config(previous_config)
    if previous_identity is not None:
        previous_specs = previous_config.get('resolved_benchmarks', {})
        if isinstance(previous_specs, dict):
            resolved = {
                **{name: spec for name, spec in previous_specs.items() if name in previous_identity.benchmarks},
                **resolved,
            }
        identity = identity.model_copy(update={'benchmarks': {**previous_identity.benchmarks, **identity.benchmarks}})
    return {
        'resolved_benchmarks': resolved,
        'evaluation_identity': identity.model_dump(mode='json'),
    }


def validate_prediction_agent(snapshot: dict, spec: ResolvedBenchmarkSpec, task: 'TaskConfig') -> None:
    """Keep review-only overrides from relabeling predictions or mixing agents on resume."""
    saved = (snapshot.get('resolved_benchmarks') or {}).get(spec.name)
    if saved is None and spec.name not in (snapshot.get('datasets') or []):
        return
    previous = snapshot.get('agent_config') or {}
    saved = saved or (snapshot.get('dataset_args') or {}).get(spec.name) or {}
    extra = saved.get('extra_params') or {}
    framework = previous.get('framework')
    current = getattr(task.agent_config, 'framework', None)
    # Legacy trial configurations select the agent and environment through benchmark options.
    if not framework and extra.get('agent_name'):
        framework = f'harbor:{extra["agent_name"]}'
    if not framework and not current and not spec.extra_params.get('agent_name'):
        return
    if current:
        route = task.execution_route(spec.name)
        access, engine = route.route, route.engine
    else:
        current = f'harbor:{spec.extra_params["agent_name"]}' if spec.extra_params.get('agent_name') else None
        access = 'harbor'
        engine = task.sandbox.engine if task.sandbox.enabled else spec.extra_params.get('environment_type')
    if framework != current:
        raise ValueError(f'{spec.name}: Agent framework changed. Start a new run without use_cache.')

    prior_access = (
        'harbor' if framework.startswith('harbor:') else saved.get('resolved_route') or previous.get('route', 'bridge')
    )
    sandbox = snapshot.get('sandbox') or {}
    prior_engine = previous.get('environment')
    if prior_engine in (None, 'enclave'):
        prior_engine = (
            (sandbox.get('engine') if sandbox.get('enabled') else None)
            or (previous.get('environment_extra') or {}).get('engine')
            or extra.get('environment_type')
        )
    # Older auto snapshots did not persist their resolved route.
    if prior_access not in ('auto', access) or prior_engine not in (None, engine):
        raise ValueError(f'{spec.name}: Agent route or environment changed. Start a new run without use_cache.')


def validate_cached_evaluation_identity(
    previous_config: Optional[Dict[str, Any]],
    current_identity: EvaluationIdentity,
    rerun_review: bool,
) -> Dict[str, CacheSource]:
    """Validate native cache reuse and return review-rerun prediction sources.

    ``previous_config`` is deliberately the raw output snapshot: generated
    identity is audit data, not input that alters the current adapter defaults.
    """
    previous_identity = _identity_from_config(previous_config)
    sources: Dict[str, CacheSource] = {}
    for benchmark_name, current in current_identity.benchmarks.items():
        previous = None
        inferred_legacy = False
        if previous_identity is not None:
            previous = previous_identity.benchmarks.get(benchmark_name)
        elif previous_config is not None:
            previous = legacy_identity_from_config(previous_config, benchmark_name)
            inferred_legacy = previous is not None

        try:
            source = cache_source_for_identity(current, previous, inferred_legacy, rerun_review)
        except ValueError as exc:
            raise ValueError(f'Cannot reuse cache for {benchmark_name}: {exc}') from exc
        if source is not None:
            sources[benchmark_name] = source
    return sources


def legacy_identity_from_config(
    task_config: Dict[str, Any], benchmark_name: str
) -> Optional[BenchmarkEvaluationIdentity]:
    """Infer a v1.0 identity from an older full-meta task config snapshot."""
    spec = _legacy_benchmark_spec(task_config, benchmark_name)
    if spec is None:
        return None
    payload = {
        'evaluation_version': 'v1.0',
        'benchmark': _fingerprint_benchmark_spec(spec),
        'task': _fingerprint_task_mapping(task_config),
    }
    encoded = _canonical_json(_scrub_secrets(payload)).encode('utf-8')
    return BenchmarkEvaluationIdentity(
        evaluation_version='v1.0',
        fingerprint=f'sha256:{hashlib.sha256(encoded).hexdigest()}',
    )


def _legacy_benchmark_spec(task_config: Dict[str, Any], benchmark_name: str) -> Optional[ResolvedBenchmarkSpec]:
    raw_spec = task_config.get('dataset_args', {}).get(benchmark_name)
    if not isinstance(raw_spec, dict) or 'dataset_id' not in raw_spec:
        return None
    try:
        return ResolvedBenchmarkSpec.model_validate(
            {
                **raw_spec,
                'name': raw_spec.get('name', benchmark_name),
                'dataset_hub': task_config.get('dataset_hub'),
                'dataset_revision': raw_spec.get('dataset_revision'),
            }
        )
    except Exception:
        return None


def _identity_from_config(config: Optional[Dict[str, Any]]) -> Optional[EvaluationIdentity]:
    """Parse a generated identity block, treating malformed data as unknown provenance."""
    if not config or 'evaluation_identity' not in config:
        return None
    try:
        return EvaluationIdentity.model_validate(config['evaluation_identity'])
    except Exception:
        return None


_GENERATION_TRANSPORT_KEYS = frozenset({'batch_size', 'timeout', 'stream', 'retries', 'retry_interval'})
"""Generation-config keys that steer transport/concurrency only and never alter model outputs.

``batch_size`` mirrors ``TaskConfig.eval_batch_size`` (see
``TaskConfig._init_default_generation_config``); the rest are request-level knobs.
"""


def _canonicalize_generation_config(config: Any) -> Any:
    """Reduce a fingerprinted ``generation_config`` to the values that carry semantic information.

    Configs that produce identical model requests must hash identically, so this drops
    transport/concurrency keys, values restating the declared field default, explicit
    ``None`` and empty mappings/lists (same as unset), and the ``n=1`` residue left by the
    deprecated ``n`` -> ``repeats`` migration (``repeats`` holds the multiplicity). Nested
    payloads such as ``extra_body`` are provider-specific and are kept verbatim.
    """
    if config is None:
        return {}
    if not isinstance(config, dict):
        return config
    fields = GenerateConfig.model_fields
    result = {}
    for key, value in config.items():
        if key in _GENERATION_TRANSPORT_KEYS:
            continue
        if value is None or value == {} or value == []:
            continue
        field = fields.get(key)
        if field is not None and not field.is_required() and value == field.default:
            continue
        if key == 'n' and value == 1:
            continue
        result[key] = value
    return result


def _fingerprint_benchmark_spec(spec: ResolvedBenchmarkSpec) -> Dict[str, Any]:
    """Include composite semantics while preserving existing fingerprints for ordinary benchmarks."""
    payload = spec.model_dump(mode='json', exclude={'dependencies'})
    if spec.filters and len(spec.filters) > 1:
        # Filter pipelines run in insertion order, which canonical JSON would discard for mappings.
        payload['filters'] = [[name, args] for name, args in payload['filters'].items()]
    for field in ('answer_parser_version', 'resolved_route'):
        if payload[field] is None:
            del payload[field]
    if spec.dependencies:
        payload['dependencies'] = {
            name: {
                'evaluation_version': dependency.evaluation_version,
                'benchmark': _fingerprint_benchmark_spec(dependency.benchmark),
            }
            for name, dependency in spec.dependencies.items()
        }
    return payload


def _registry_references(
    spec: ResolvedBenchmarkSpec, task_config: Union['TaskConfig', Dict[str, Any]]
) -> Dict[str, Set[str]]:
    """Return the registry names a benchmark run looks up, keyed by registry kind.

    Only components that affect predictions or reviews are listed. Names come from the resolved
    benchmark, so defaults declared by the benchmark count as well as ``dataset_args`` overrides.
    Trace signal providers are left out: they only feed the analysis report.
    """
    references: Dict[str, Set[str]] = defaultdict(set)

    def add(kind: str, *names: Optional[str]) -> None:
        references[kind].update(name for name in names if name)

    config = (
        task_config
        if isinstance(task_config, dict)
        else task_config.model_dump(include={'eval_type', 'judge', 'agent_config'})
    )
    judges = (config.get('judge') or {}).get('models', ())
    add('model_api', config.get('eval_type'), *(judge.get('eval_type') for judge in judges))

    agent = config.get('agent_config')
    if agent is not None:
        # ``strategy`` and ``tools`` exist on native agents, ``framework`` on external ones.
        add('agent_strategy', agent.get('strategy'))
        add('agent_tool', *agent.get('tools', ()))
        add('agent_runner', agent.get('framework'))
        add('agent_environment', agent.get('environment'))

    pending = [spec]
    while pending:
        benchmark = pending.pop()
        pending.extend(dependency.benchmark for dependency in benchmark.dependencies.values())
        add('benchmark', benchmark.name)
        add('evaluator', benchmark.name)
        # A metric entry is a name, or a ``{name: args}`` mapping.
        add(
            'metric',
            *(metric if isinstance(metric, str) else next(iter(metric), None) for metric in benchmark.metric_list),
        )
        add('filter', *(benchmark.filters or ()))
        add('aggregation_function', benchmark.aggregation)

    return dict(references)


def _fingerprint_task_mapping(task_config: Dict[str, Any]) -> Dict[str, Any]:
    keys = (
        'model',
        'model_id',
        'model_args',
        'model_task',
        'chat_template',
        'generation_config',
        'eval_type',
        'api_url',
        'limit',
        'repeats',
        'seed',
        'judge',
        'sandbox',
        'agent_config',
    )
    result = {key: task_config.get(key) for key in keys}
    result['generation_config'] = _canonicalize_generation_config(result.get('generation_config'))
    return result


class ComparisonIdentity(BaseModel):
    """Evaluation conditions that must agree across models and data splits."""

    benchmark: str
    checkpoint: str
    settings: dict[str, str]

    @classmethod
    def from_snapshot(cls, path: Path, benchmark: str, *, task_mode: bool = False) -> Self:
        """Read a native snapshot without instantiating a model or applying current adapter defaults."""
        config = yaml_to_dict(str(path)) if path.is_file() else None
        if not isinstance(config, dict):
            raise ValueError(f'Missing or invalid evaluation configuration: {path}')
        entry = None
        if 'evaluation_identity' not in config and 'resolved_benchmarks' not in config:
            resolved = _legacy_benchmark_spec(config, benchmark)
            # Never match a legacy snapshot against a versioned benchmark.
            release = config.get('evalscope_version')
            version = f'legacy:{release}' if release else None
        else:
            identity = _identity_from_config(config)
            entry = identity.benchmarks.get(benchmark) if identity else None
            if entry and entry.review_pending:
                raise ValueError(f'Finish rescoring {benchmark} before comparing runs')
            raw = (config.get('resolved_benchmarks') or {}).get(benchmark)
            resolved = ResolvedBenchmarkSpec.model_validate(raw) if raw else None
            version = entry.evaluation_version if entry else None
        if not resolved or resolved.name != benchmark or not version:
            raise ValueError(f'Cannot verify evaluation settings for {benchmark} in {path}')
        task = _fingerprint_task_mapping(config)
        plugins = []
        if records := config.get('plugin_packages'):
            plugins = plugin_identities_used_by(
                _registry_references(resolved, config), plugins=(PluginInfo.model_validate(r) for r in records)
            )
        if entry:
            # Older runs recorded the shared scorer only inside the full cache fingerprint.
            # Verify each run independently before removing model and split differences.
            if not entry.shared_scoring_version and entry.fingerprint != _benchmark_fingerprint(
                resolved, version, task, plugins
            ):
                raise ValueError(
                    f'Cannot verify shared_scoring_version for {benchmark} in {path}. Rescore before comparing.'
                )
            task['shared_scoring_version'] = entry.shared_scoring_version or SHARED_SCORING_VERSION
        if plugins:
            task['plugin_packages'] = plugins
        # Model loading may differ between candidates. Keep request options such as enable_thinking.
        model_args = dict(task['model_args'] or {})
        checkpoint = {key: task.pop(key) for key in ('model', 'model_id')}
        for key in ('revision', 'model_path', 'precision', 'torch_dtype', 'device_map'):
            checkpoint[key] = model_args.pop(key, None)
        task['model_args'] = model_args
        for key in ('api_url', 'limit', 'seed'):
            task.pop(key)
        spec = _fingerprint_benchmark_spec(resolved)
        # The recording is the input data. Task feedback independently verifies each selected task.
        if task_mode and benchmark == 'recorded_agent' and spec.get('extra_params'):
            spec['extra_params'].pop('snapshot', None)
        for key in ('dataset_id', 'eval_split', 'subset_list'):
            spec.pop(key)
        spec['evaluation_version'] = version
        return cls(
            benchmark=benchmark,
            checkpoint=hashlib.sha256(_canonical_json(_scrub_secrets(checkpoint)).encode()).hexdigest(),
            settings={
                key: hashlib.sha256(_canonical_json(value).encode()).hexdigest()
                for key, value in _scrub_secrets({**task, **spec}).items()
            },
        )

    def check_compatible(self, other: Self) -> None:
        """Report only changed field names, never model requests, credentials or prompts."""
        if self.benchmark != other.benchmark:
            raise ValueError(f'Cannot compare different benchmarks: {self.benchmark}, {other.benchmark}')
        a, b = self.settings, other.settings
        changed = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
        if 'judge_models' in changed:
            raise ValueError(
                'The runs used different judges. Rescore both runs with the same judge.models before comparing.'
            )
        if changed:
            raise ValueError(f'Evaluation settings differ: {", ".join(changed)}')


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), default=str)


def _scrub_secrets(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _scrub_secrets(item) for key, item in value.items() if not _is_secret_key(key)}
    if isinstance(value, list):
        return [_scrub_secrets(item) for item in value]
    return value


def _is_secret_key(key: Any) -> bool:
    """Return whether a mapping key contains transport credentials."""
    normalized = str(key).lower().replace('_', '-')
    return normalized in _SECRET_KEYS or normalized.endswith('-api-key')

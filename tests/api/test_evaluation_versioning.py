"""Tests for native evaluation snapshots, identities, and analysis context."""

import json
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import pytest

from evalscope.api.benchmark import BenchmarkMeta, DefaultDataAdapter, MultiChoiceAdapter
from evalscope.api.filter import build_filter_ensemble
from evalscope.api.messages import ChatMessage
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig, load_task_config_snapshot, parse_task_config
from evalscope.constants import HubType
from evalscope.evaluation_versioning import (
    BenchmarkEvaluationIdentity,
    EvaluationIdentity,
    ResolvedBenchmarkSpec,
    build_benchmark_identity,
    build_evaluation_identity,
    cache_source_for_identity,
    legacy_identity_from_config,
    validate_cached_evaluation_identity,
)
from evalscope.models.mockllm import MockLLM
from evalscope.report import Report, build_analysis_context
from evalscope.run import run_task
from evalscope.utils.io_utils import dict_to_yaml, yaml_to_dict
from evalscope.utils.multi_choices import MULTI_CHOICE_ANSWER_PARSER_VERSION


def _task_config(**kwargs) -> TaskConfig:
    return TaskConfig(
        model='test-model',
        eval_type='mock_llm',
        datasets=['demo'],
        dataset_args={'demo': {'local_path': 'custom/demo'}},
        **kwargs,
    )


def _meta(**kwargs) -> BenchmarkMeta:
    return BenchmarkMeta(
        name='demo',
        dataset_id='demo/data',
        eval_split='validation',
        metric_list=['accuracy'],
        description=(
            '## Overview\nA concise benchmark overview.\n\n'
            '## Task Description\n- Task Type: Multiple choice\n\n'
            '## Key Features\nThis must not be sent to analysis.\n\n'
            '## Evaluation Notes\nThis must not be sent to analysis either.'
        ),
        **kwargs,
    )


def test_benchmark_evaluation_version_has_valid_default_and_is_not_doc_metadata() -> None:
    meta = _meta()

    assert meta.evaluation_version == 'v1.0'
    assert 'evaluation_version' not in meta.to_dict()
    assert 'evaluation_version' not in meta.to_string_dict()

    with pytest.raises(ValueError, match='v<major>.<minor>'):
        _meta(evaluation_version='1.0')

    with pytest.raises(ValueError, match='declared by BenchmarkMeta'):
        meta._update({'evaluation_version': 'v1.1'})


def test_snapshot_dump_preserves_raw_dataset_args_and_reparses(tmp_path) -> None:
    config = _task_config()
    spec = ResolvedBenchmarkSpec.from_meta(_meta(), config)
    identity = build_benchmark_identity(spec, 'v1.0', config)

    config.dump_yaml(
        str(tmp_path),
        generated_metadata={
            'resolved_benchmarks': {'demo': spec.model_dump(mode='json')},
            'evaluation_identity': {
                'schema_version': 1,
                'benchmarks': {'demo': identity.model_dump(mode='json')},
            },
        },
    )

    snapshot = (tmp_path / 'task_config.yaml').read_text()
    reparsed = parse_task_config(str(tmp_path / 'task_config.yaml'))

    assert 'resolved_benchmarks:' in snapshot
    assert 'evaluation_identity:' in snapshot
    assert reparsed.dataset_args == {'demo': {'local_path': 'custom/demo'}}


def test_identity_changes_only_for_evaluation_semantics() -> None:
    config = _task_config(
        api_key='secret',
        model_args={'api_key': 'nested-secret', 'headers': {'X-API-Key': 'header-secret'}},
    )
    spec = ResolvedBenchmarkSpec.from_meta(_meta(), config)
    first = build_benchmark_identity(spec, 'v1.0', config)

    same_without_secret = _task_config(
        api_key='different-secret',
        model_args={'api_key': 'other-secret', 'headers': {'X-API-Key': 'other-header-secret'}},
    )
    assert first.fingerprint == build_benchmark_identity(spec, 'v1.0', same_without_secret).fingerprint

    assert first.fingerprint != build_benchmark_identity(spec, 'v1.1', config).fingerprint
    assert first.fingerprint != build_benchmark_identity(spec, 'v1.0', _task_config(seed=7)).fingerprint
    assert first.fingerprint != build_benchmark_identity(spec, 'v1.0', _task_config(limit=5)).fingerprint
    changed_prompt = spec.model_copy(update={'prompt_template': 'Changed prompt'})
    assert first.fingerprint != build_benchmark_identity(changed_prompt, 'v1.0', config).fingerprint
    changed_revision = spec.model_copy(update={'dataset_revision': '2026-08-21'})
    assert first.fingerprint != build_benchmark_identity(changed_revision, 'v1.0', config).fingerprint
    changed_image_limit = spec.model_copy(update={'max_image_bytes': '500kb'})
    assert first.fingerprint != build_benchmark_identity(changed_image_limit, 'v1.0', config).fingerprint
    agent_config = _task_config(agent_config={'mode': 'native', 'max_steps': 3})
    assert first.fingerprint != build_benchmark_identity(spec, 'v1.0', agent_config).fingerprint


def test_cache_identity_rejects_reordered_filters() -> None:
    config = _task_config()
    filters = OrderedDict([('remove_until', ['Final: ']), ('regex', [r'^yes$'])])
    reversed_filters = OrderedDict(reversed(filters.items()))
    response = 'rationale\nFinal: yes'
    assert build_filter_ensemble(filters=filters)(response) == 'yes'
    assert build_filter_ensemble(filters=reversed_filters)(response) == '[invalid]'

    previous_spec = ResolvedBenchmarkSpec.from_meta(_meta(filters=filters), config)
    current_spec = ResolvedBenchmarkSpec.from_meta(_meta(filters=reversed_filters), config)
    previous = build_evaluation_identity({'demo': previous_spec}, {'demo': 'v1.0'}, config)
    current = build_evaluation_identity({'demo': current_spec}, {'demo': 'v1.0'}, config)
    snapshot = {'evaluation_identity': previous.model_dump(mode='json')}

    with pytest.raises(ValueError, match='Cached evaluation identity does not match'):
        validate_cached_evaluation_identity(snapshot, current, rerun_review=False)


def test_multi_choice_answer_parser_version_is_scoped_to_consumers() -> None:
    config = _task_config()
    meta = _meta()
    plain_spec = ResolvedBenchmarkSpec.from_adapter(
        DefaultDataAdapter(benchmark_meta=meta, task_config=config), config
    )
    multi_choice_spec = ResolvedBenchmarkSpec.from_adapter(
        MultiChoiceAdapter(benchmark_meta=meta, task_config=config), config
    )

    assert plain_spec.answer_parser_version is None
    assert multi_choice_spec.answer_parser_version == MULTI_CHOICE_ANSWER_PARSER_VERSION
    assert build_benchmark_identity(plain_spec, 'v1.0', config).fingerprint == build_benchmark_identity(
        ResolvedBenchmarkSpec.from_meta(meta, config), 'v1.0', config
    ).fingerprint

    previous_multi_choice_spec = multi_choice_spec.model_copy(update={'answer_parser_version': None})
    assert build_benchmark_identity(
        previous_multi_choice_spec, 'v1.0', config
    ).fingerprint != build_benchmark_identity(multi_choice_spec, 'v1.0', config).fingerprint


def test_identity_ignores_eval_batch_size() -> None:
    config = _task_config(eval_batch_size=1)
    spec = ResolvedBenchmarkSpec.from_meta(_meta(), config)
    first = build_benchmark_identity(spec, 'v1.0', config)

    # eval_batch_size is concurrency; TaskConfig mirrors it into generation_config.batch_size.
    more_concurrent = _task_config(eval_batch_size=8)
    assert more_concurrent.generation_config.batch_size == 8
    assert first.fingerprint == build_benchmark_identity(spec, 'v1.0', more_concurrent).fingerprint

    hotter = _task_config(eval_batch_size=1, generation_config={'temperature': 0.7})
    assert first.fingerprint != build_benchmark_identity(spec, 'v1.0', hotter).fingerprint


def test_identity_ignores_transport_only_generation_settings() -> None:
    config = _task_config()
    spec = ResolvedBenchmarkSpec.from_meta(_meta(), config)
    first = build_benchmark_identity(spec, 'v1.0', config)

    # Timeout/stream/retries steer the request, not the model outputs; the deprecated
    # top-level `timeout` is mirrored into generation_config just like eval_batch_size.
    assert first.fingerprint == build_benchmark_identity(spec, 'v1.0', _task_config(timeout=30)).fingerprint
    assert first.fingerprint == build_benchmark_identity(spec, 'v1.0', _task_config(generation_config={'timeout': 30})).fingerprint
    assert first.fingerprint == build_benchmark_identity(spec, 'v1.0', _task_config(generation_config={'stream': True})).fingerprint
    assert first.fingerprint == build_benchmark_identity(spec, 'v1.0', _task_config(generation_config={'retries': 3})).fingerprint


def test_identity_ignores_information_free_generation_values() -> None:
    config = _task_config()
    spec = ResolvedBenchmarkSpec.from_meta(_meta(), config)
    first = build_benchmark_identity(spec, 'v1.0', config)

    # Restating a declared default, an explicit None, or an empty mapping/list adds no information.
    assert first.fingerprint == build_benchmark_identity(spec, 'v1.0', _task_config(generation_config={'retries': 5})).fingerprint
    assert first.fingerprint == build_benchmark_identity(
        spec, 'v1.0', _task_config(generation_config={'anthropic_cache_strategy': 'evaluation'})
    ).fingerprint
    assert first.fingerprint == build_benchmark_identity(spec, 'v1.0', _task_config(generation_config={'temperature': None})).fingerprint
    assert first.fingerprint == build_benchmark_identity(spec, 'v1.0', _task_config(generation_config={'extra_body': {}})).fingerprint
    assert first.fingerprint == build_benchmark_identity(spec, 'v1.0', _task_config(generation_config={'stop_seqs': []})).fingerprint


def test_identity_equates_deprecated_n_with_repeats() -> None:
    config = _task_config()
    spec = ResolvedBenchmarkSpec.from_meta(_meta(), config)
    first = build_benchmark_identity(spec, 'v1.0', config)

    via_n = _task_config(generation_config={'n': 4})
    assert via_n.repeats == 4  # deprecated n migrates to repeats, leaving an n=1 residue behind
    via_repeats = _task_config(repeats=4)
    assert (
        build_benchmark_identity(spec, 'v1.0', via_n).fingerprint
        == build_benchmark_identity(spec, 'v1.0', via_repeats).fingerprint
    )
    assert first.fingerprint == build_benchmark_identity(spec, 'v1.0', _task_config(generation_config={'n': 1})).fingerprint


def test_identity_still_tracks_output_shaping_generation_settings() -> None:
    config = _task_config()
    spec = ResolvedBenchmarkSpec.from_meta(_meta(), config)
    first = build_benchmark_identity(spec, 'v1.0', config)

    output_shaping = [
        {'temperature': 0.7},
        {'max_tokens': 16},
        {'seed': 7},
        {'anthropic_cache_strategy': 'recent_messages'},
        {'extra_body': {'top_k': 5}},
    ]
    for override in output_shaping:
        assert first.fingerprint != build_benchmark_identity(spec, 'v1.0', _task_config(generation_config=override)).fingerprint


def test_resolved_spec_and_fingerprint_use_effective_hub_source() -> None:
    meta = _meta(
        dataset_revision='ms-revision',
        hf_dataset_id='hf/demo-data',
        hf_dataset_revision='hf-revision-1',
    )
    hf_config = _task_config(dataset_hub=HubType.HUGGINGFACE)

    hf_spec = ResolvedBenchmarkSpec.from_meta(meta, hf_config)
    first = build_benchmark_identity(hf_spec, 'v1.0', hf_config)

    assert hf_spec.dataset_id == 'hf/demo-data'
    assert hf_spec.dataset_revision == 'hf-revision-1'

    meta.hf_dataset_revision = 'hf-revision-2'
    changed_spec = ResolvedBenchmarkSpec.from_meta(meta, hf_config)
    changed = build_benchmark_identity(changed_spec, 'v1.0', hf_config)

    assert changed_spec.dataset_revision == 'hf-revision-2'
    assert first.fingerprint != changed.fingerprint


def test_modelscope_identity_ignores_alternate_hf_declaration() -> None:
    config = _task_config(dataset_hub=HubType.MODELSCOPE)
    first_meta = _meta(
        dataset_revision='ms-revision',
        hf_dataset_id='hf/first',
        hf_dataset_revision='hf-revision-1',
    )
    second_meta = _meta(
        dataset_revision='ms-revision',
        hf_dataset_id='hf/second',
        hf_dataset_revision='hf-revision-2',
    )

    first_spec = ResolvedBenchmarkSpec.from_meta(first_meta, config)
    second_spec = ResolvedBenchmarkSpec.from_meta(second_meta, config)

    assert first_spec.dataset_id == 'demo/data'
    assert first_spec.dataset_revision == 'ms-revision'
    assert first_spec == second_spec
    assert build_benchmark_identity(first_spec, 'v1.0', config) == build_benchmark_identity(
        second_spec, 'v1.0', config
    )


def test_cache_identity_requires_match_unless_rerun_review_is_explicit() -> None:
    current = BenchmarkEvaluationIdentity(evaluation_version='v1.1', fingerprint='sha256:current')
    previous = BenchmarkEvaluationIdentity(evaluation_version='v1.0', fingerprint='sha256:previous')

    assert cache_source_for_identity(current, current, False, False) is None
    exact_review_source = cache_source_for_identity(current, current, False, True)
    assert exact_review_source is not None
    assert exact_review_source.fingerprint == 'sha256:current'
    with pytest.raises(ValueError, match='rerun_review=True'):
        cache_source_for_identity(current, previous, False, False)

    source = cache_source_for_identity(current, previous, True, True)
    assert source is not None
    assert source.evaluation_version == 'v1.0'
    assert source.fingerprint == 'sha256:previous'
    assert source.inferred_legacy is True
    assert source.reuse_mode == 'rerun_review_override'


def test_unknown_cache_requires_the_same_explicit_review_override() -> None:
    current = BenchmarkEvaluationIdentity(evaluation_version='v1.0', fingerprint='sha256:current')

    with pytest.raises(ValueError, match='previous=unknown'):
        validate_cached_evaluation_identity(None, _identity({'demo': current}), rerun_review=False)

    sources = validate_cached_evaluation_identity(None, _identity({'demo': current}), rerun_review=True)
    assert sources['demo'].evaluation_version == 'unknown'
    assert sources['demo'].fingerprint == 'unknown'


def test_cache_mismatch_is_rejected_before_snapshot_is_overwritten(tmp_path) -> None:
    meta = _meta()
    current_config = _task_config(use_cache=str(tmp_path))
    spec = ResolvedBenchmarkSpec.from_meta(meta, current_config)
    current = build_evaluation_identity({'demo': spec}, {'demo': 'v1.1'}, current_config)
    previous = build_evaluation_identity({'demo': spec}, {'demo': 'v1.0'}, current_config)
    config_dir = tmp_path / 'configs'
    config_dir.mkdir()
    config_path = config_dir / 'task_config.yaml'
    dict_to_yaml({'evaluation_identity': previous.model_dump(mode='json')}, str(config_path))
    original_snapshot = config_path.read_text()

    previous_snapshot = load_task_config_snapshot(str(config_path))
    with pytest.raises(ValueError, match='Cached evaluation identity does not match'):
        validate_cached_evaluation_identity(previous_snapshot, current, rerun_review=False)

    assert config_path.read_text() == original_snapshot

    forced_config = _task_config(use_cache=str(tmp_path), rerun_review=True)
    forced = build_evaluation_identity({'demo': spec}, {'demo': 'v1.1'}, forced_config)
    sources = validate_cached_evaluation_identity(previous_snapshot, forced, rerun_review=True)
    assert sources['demo'].fingerprint == previous.benchmarks['demo'].fingerprint


def test_native_cache_identity_blocks_mismatched_run_before_snapshot_overwrite(tmp_path) -> None:
    base = {
        'model': 'mock-model',
        'eval_type': 'mock_llm',
        'datasets': ['general_mcq'],
        'dataset_args': {'general_mcq': {'local_path': 'custom_eval/text/mcq', 'subset_list': ['example']}},
        'limit': 1,
        'no_timestamp': True,
        'work_dir': str(tmp_path),
    }
    run_task(TaskConfig(**base))
    run_task(TaskConfig(**base, use_cache=str(tmp_path)))

    snapshot_path = tmp_path / 'configs' / 'task_config.yaml'
    snapshot = snapshot_path.read_text()
    assert 'evaluation_identity:' in snapshot
    assert 'local_path: custom_eval/text/mcq' in snapshot

    with pytest.raises(ValueError, match='Cached evaluation identity does not match'):
        run_task(TaskConfig(**base, use_cache=str(tmp_path), generation_config={'temperature': 0.7}))

    assert snapshot_path.read_text() == snapshot


@pytest.mark.parametrize(
    ('source_kind', 'change'),
    [('directory', 'question'), ('directory', 'answer'), ('file', 'answer'), ('directory', 'order')],
)
def test_resume_detects_in_place_local_jsonl_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source_kind: str, change: str
) -> None:
    data = tmp_path / 'data'
    data.mkdir()
    path = data / 'example_val.jsonl'
    fallback = data / 'example.jsonl'
    rows = [
        {'question': 'What is one plus one?', 'A': 'two', 'B': 'four', 'answer': 'A'},
        {'question': 'What is five minus three?', 'A': 'two', 'B': 'four', 'answer': 'A'},
    ]

    def write_rows() -> None:
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')

    calls = []

    def generate(self: MockLLM, input: list[ChatMessage], **kwargs: object) -> ModelOutput:
        calls.append(input[-1].text)
        return ModelOutput.from_content(self.model_name, '答案：A')

    monkeypatch.setattr(MockLLM, 'generate', generate)
    output = tmp_path / 'output'
    args = {
        'model': 'local-jsonl-cache-fixture',
        'eval_type': 'mock_llm',
        'datasets': ['general_mcq'],
        'dataset_args': {
            'general_mcq': {'dataset_id': str(data if source_kind == 'directory' else path), 'subset_list': ['example']}
        },
        'no_timestamp': True,
        'work_dir': str(output),
        'collect_perf': False,
    }
    write_rows()
    original = run_task(TaskConfig(**args))['general_mcq']
    assert (original.score, original.num, len(calls)) == (1.0, 2, 2)

    # An unused fallback and an identical rewrite must leave an ordinary resume usable.
    fallback.write_text(json.dumps({**rows[0], 'answer': 'B'}) + '\n', encoding='utf-8')
    write_rows()
    resumed = run_task(TaskConfig(**args, use_cache=str(output)))['general_mcq']
    assert (resumed.score, resumed.num, len(calls)) == (1.0, 2, 2)

    snapshots = [output / 'configs' / 'task_config.yaml']
    snapshots.extend((output / 'predictions').rglob('*.jsonl'))
    snapshots.extend((output / 'reviews').rglob('*.jsonl'))
    saved = {file: file.read_bytes() for file in snapshots}
    if change == 'question':
        rows[0]['question'] = 'How much is two plus two?'
    elif change == 'order':
        rows.reverse()
    else:
        rows[0]['answer'] = 'B'
    write_rows()
    with pytest.raises(ValueError, match='Cached evaluation identity does not match'):
        run_task(TaskConfig(**args, use_cache=str(output)))
    assert len(calls) == 2
    assert {file: file.read_bytes() for file in saved} == saved

    if change == 'answer':
        # An explicit regrade can reuse the answers to the same questions.
        rescored = run_task(TaskConfig(**args, use_cache=str(output), rerun_review=True))['general_mcq']
        assert (rescored.score, rescored.num, len(calls)) == (0.5, 2, 2)


def test_resolved_identity_tracks_local_jsonl_few_shot_source(tmp_path: Path) -> None:
    data = {'question': 'Which answer?', 'A': 'first', 'B': 'second', 'answer': 'A'}
    row = json.dumps(data) + '\n'
    (tmp_path / 'default_val.jsonl').write_text(row, encoding='utf-8')
    examples = tmp_path / 'default_dev.jsonl'
    examples.write_text(row, encoding='utf-8')
    config = TaskConfig(
        datasets=['general_mcq'],
        dataset_args={'general_mcq': {'local_path': str(tmp_path), 'few_shot_num': 1}},
    )
    adapter = get_benchmark('general_mcq', config)
    before = ResolvedBenchmarkSpec.from_adapter(adapter, config)
    examples.write_text(json.dumps({**data, 'answer': 'B'}) + '\n', encoding='utf-8')
    after = ResolvedBenchmarkSpec.from_adapter(adapter, config)
    version = adapter.benchmark_meta.evaluation_version
    assert build_benchmark_identity(before, version, config) != build_benchmark_identity(after, version, config)


def test_resolved_identity_tracks_local_csv_edits(tmp_path: Path) -> None:
    row = 'question,A,B,answer\nWhich answer?,first,second,A\n'
    source = tmp_path / 'default_val.csv'
    source.write_text(row, encoding='utf-8')
    config = TaskConfig(datasets=['general_mcq'], dataset_args={'general_mcq': {'local_path': str(tmp_path)}})
    adapter = get_benchmark('general_mcq', config)
    before = ResolvedBenchmarkSpec.from_adapter(adapter, config)
    assert list(before.local_file_hashes) == [str(source)]
    source.write_text(row.replace('second', 'third'), encoding='utf-8')
    after = ResolvedBenchmarkSpec.from_adapter(adapter, config)
    version = adapter.benchmark_meta.evaluation_version
    assert build_benchmark_identity(before, version, config) != build_benchmark_identity(after, version, config)


def test_native_rerun_review_records_the_prediction_source(tmp_path) -> None:
    base = {
        'model': 'mock-model',
        'eval_type': 'mock_llm',
        'datasets': ['general_mcq'],
        'dataset_args': {'general_mcq': {'local_path': 'custom_eval/text/mcq', 'subset_list': ['example']}},
        'limit': 1,
        'no_timestamp': True,
        'work_dir': str(tmp_path),
    }
    run_task(TaskConfig(**base))

    snapshot_path = tmp_path / 'configs' / 'task_config.yaml'
    previous_identity = yaml_to_dict(str(snapshot_path))['evaluation_identity']['benchmarks']['general_mcq']
    previous_fingerprint = previous_identity['fingerprint']
    prediction_path = tmp_path / 'predictions' / 'mock-model' / 'general_mcq_example.jsonl'
    previous_prediction = prediction_path.read_text()

    run_task(
        TaskConfig(
            **base,
            use_cache=str(tmp_path),
            rerun_review=True,
            generation_config={'temperature': 0.7},
        )
    )

    identity = yaml_to_dict(str(snapshot_path))['evaluation_identity']['benchmarks']['general_mcq']
    assert identity['fingerprint'] != previous_fingerprint
    assert identity['cache_source'] == {
        'evaluation_version': previous_identity['evaluation_version'],
        'fingerprint': previous_fingerprint,
        'inferred_legacy': False,
        'prediction_reused': True,
        'reuse_mode': 'rerun_review_override',
    }
    assert prediction_path.read_text() == previous_prediction


def test_legacy_full_meta_snapshot_preserves_pre_fix_identity() -> None:
    config = _task_config()
    spec = ResolvedBenchmarkSpec.from_meta(_meta(), config)
    previous_config = config.to_dict()
    previous_config['dataset_args'] = {'demo': spec.model_dump(mode='json')}

    identity = legacy_identity_from_config(previous_config, 'demo')

    assert identity is not None
    assert identity.evaluation_version == 'v1.0'
    assert identity.fingerprint != build_benchmark_identity(spec, 'v1.0', config).fingerprint
    assert validate_cached_evaluation_identity(previous_config, _identity({'demo': identity}), rerun_review=False) == {}


@pytest.mark.parametrize('legacy_snapshot', [False, True])
def test_shared_scoring_fix_requires_review_rerun_for_old_cache(legacy_snapshot: bool) -> None:
    config = _task_config()
    spec = ResolvedBenchmarkSpec.from_meta(_meta(), config)
    previous_config = config.to_dict()
    previous_config['dataset_args'] = {'demo': spec.model_dump(mode='json')}
    previous = legacy_identity_from_config(previous_config, 'demo')
    assert previous is not None
    if not legacy_snapshot:
        previous_config['evaluation_identity'] = _identity({'demo': previous}).model_dump(mode='json')
    current = build_benchmark_identity(spec, 'v1.0', config)

    with pytest.raises(ValueError, match='rerun_review=True'):
        validate_cached_evaluation_identity(previous_config, _identity({'demo': current}), rerun_review=False)

    sources = validate_cached_evaluation_identity(previous_config, _identity({'demo': current}), rerun_review=True)
    assert sources['demo'].fingerprint == previous.fingerprint
    assert sources['demo'].prediction_reused is True
    assert sources['demo'].inferred_legacy is legacy_snapshot


def test_analysis_uses_compact_context_without_full_meta_or_perf(monkeypatch) -> None:
    config = _task_config()
    meta = _meta()
    spec = ResolvedBenchmarkSpec.from_meta(meta, config)
    identity = build_benchmark_identity(spec, meta.evaluation_version, config)
    report = Report.from_dict({
        'dataset_name': 'demo',
        'dataset_description': 'full metadata must not be sent',
        'metrics': [{
            'name': 'mean_accuracy',
            'score': 0.8,
            'num': 10,
            'categories': [],
        }],
    })
    report.perf_metrics = {'latency': {'value': 42}}
    context = build_analysis_context(meta, spec, identity, report)
    captured = {}

    class FakeJudge:

        model_id = 'fake-judge'

        def __init__(self, **kwargs) -> None:
            pass

        def generate(self, messages):
            captured['prompt'] = messages[0].content
            return SimpleNamespace(completion='analysis')

    import evalscope.metrics
    monkeypatch.setattr(evalscope.metrics, 'LLMJudge', FakeJudge)

    report.generate_analysis(config, context)

    prompt = captured['prompt']
    assert 'A concise benchmark overview.' in prompt
    assert 'Task Type: Multiple choice' in prompt
    assert '"resolved_benchmark"' in prompt
    assert '"score": 0.8' in prompt
    assert 'This must not be sent to analysis.' not in prompt
    assert 'full metadata must not be sent' not in prompt
    assert 'latency' not in prompt
    assert report.schema_version == 2


def _identity(benchmarks: dict[str, BenchmarkEvaluationIdentity]) -> EvaluationIdentity:
    return EvaluationIdentity(benchmarks=benchmarks)

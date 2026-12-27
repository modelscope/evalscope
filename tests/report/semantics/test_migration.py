from evalscope.api.metric.semantics import MetricIdentity
from evalscope.metrics.semantics.migration import migrate_legacy_metric_payload
from evalscope.metrics.semantics.resolver import get_semantics_resolver


def test_migrate_legacy_metric_payload_normalizes_explicit_semantics_for_both_paths():
    identity = MetricIdentity(name='accuracy', aggregation='identity')
    semantics = get_semantics_resolver().resolve('', identity).semantics.model_dump()
    semantics.pop('kind')
    semantics['role'] = 'primary'
    semantics['contract_version'] = 1

    legacy = migrate_legacy_metric_payload({'name': 'accuracy', 'semantics': semantics})
    with_identity = migrate_legacy_metric_payload({'identity': identity.model_dump(), 'semantics': semantics})

    assert legacy['semantics'] == with_identity['semantics']
    assert legacy['semantics']['kind'] == 'quality'
    assert with_identity['semantics']['kind'] == 'quality'
    assert 'role' not in legacy['semantics']
    assert 'contract_version' not in legacy['semantics']
    assert 'role' not in with_identity['semantics']
    assert 'contract_version' not in with_identity['semantics']


def test_migrate_legacy_metric_payload_diagnostic_role():
    migrated = migrate_legacy_metric_payload(
        {'name': 'custom_metric', 'semantics': {'role': 'diagnostic', 'contract_version': 1}}
    )
    assert migrated['semantics'] == {'kind': 'diagnostic'}


def test_migrate_legacy_metric_payload_preserves_existing_kind_and_input():
    semantics = {'semantic_id': 'quality.accuracy.ratio', 'kind': 'diagnostic', 'contract_version': 1}
    original = dict(semantics)
    migrated = migrate_legacy_metric_payload({'name': 'custom_metric', 'semantics': semantics})

    assert migrated['semantics'] == {'semantic_id': 'quality.accuracy.ratio', 'kind': 'diagnostic'}
    assert semantics == original

from evalscope.project_eval.checks import CheckResult, saved_checks_from_metadata, snapshot_fingerprint
from evalscope.project_eval.schema import EvalTask


def task(**overrides: object) -> EvalTask:
    row = {
        'id': 't1',
        'version': 1,
        'question': '查余额',
        'rubric': [{'id': 'c1', 'criterion': 'ok', 'must_pass': True, 'evidence_requirement': 'outcome'}],
        'checks': [{'id': 'j-1', 'type': 'file_exists', 'path': 'state.json'}],
    }
    row.update(overrides)
    return EvalTask.model_validate(row)


def test_legacy_ok_check_records_are_rejected_instead_of_mis_scored() -> None:
    """A record from the old boolean contract must not be read as a status."""
    assert saved_checks_from_metadata({'runtime_checks': [{'check_id': 'c1', 'ok': True}]}) is None


def test_saved_checks_round_trip() -> None:
    records = [
        {'check_id': 'j-1', 'status': 'passed', 'evidence': {'rows': [[1]]}},
        {'check_id': 'j-2', 'status': 'unavailable', 'error': 'state locked'},
    ]
    saved = saved_checks_from_metadata({'runtime_checks': records})
    assert saved is not None
    assert [item.status for item in saved] == ['passed', 'unavailable']


def test_saved_checks_absent_or_not_a_list() -> None:
    assert saved_checks_from_metadata({}) is None
    assert saved_checks_from_metadata({'runtime_checks': 'nope'}) is None


def test_unavailable_is_distinct_from_failed() -> None:
    """Unavailable evidence leaves the task unresolved; it is not a confirmed failure."""
    result = CheckResult(check_id='j-1', status='unavailable', error='state locked')
    assert result.status == 'unavailable'
    assert result.status != 'failed'


def test_snapshot_fingerprint_covers_the_whole_task_definition() -> None:
    """Every field a cached result depends on must change the fingerprint."""
    base = snapshot_fingerprint(task())
    assert snapshot_fingerprint(task(question='查一下余额')) != base
    assert snapshot_fingerprint(task(version=2)) != base
    assert snapshot_fingerprint(task(checks=[])) != base
    assert (
        snapshot_fingerprint(
            task(rubric=[{'id': 'c1', 'criterion': 'ok', 'must_pass': False, 'evidence_requirement': 'outcome'}])
        )
        != base
    )


def test_snapshot_fingerprint_is_stable_for_the_same_definition() -> None:
    assert snapshot_fingerprint(task()) == snapshot_fingerprint(task())


def test_snapshot_fingerprint_ignores_generator_metadata() -> None:
    """Provenance notes are not read by execution, so they must not invalidate a run."""
    assert snapshot_fingerprint(task(metadata={'note': 'v1'})) == snapshot_fingerprint(task(metadata={'note': 'v2'}))
    assert snapshot_fingerprint(task(metadata={'note': 'v1'})) == snapshot_fingerprint(task())

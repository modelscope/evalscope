"""Unit tests for cache resume behavior."""

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

import pytest

from evalscope.api.dataset import MemoryDataset, Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.evaluator.cache import CacheManager, ModelResult, ReviewResult
from evalscope.api.metric import SampleScore, Score
from evalscope.api.model import ModelOutput
from evalscope.config import TaskConfig
from evalscope.constants import EvalType
from evalscope.run import setup_work_directory
from evalscope.utils.io_utils import OutputsStructure


def _make_task_state(sample_id: int, group_id: Optional[int] = None) -> TaskState:
    sample = Sample(id=sample_id, group_id=group_id, input=f'question-{sample_id}', target='answer')
    return TaskState(model='mock-model', sample=sample, completed=True)


def _review_row(sample_id: int, value: float) -> Dict[str, Any]:
    return {
        'index': sample_id,
        'target': 'answer',
        'messages': [],
        'sample_score': {
            'sample_id': sample_id,
            'score': {
                'value': {
                    'acc': value
                },
            },
        },
    }


def test_review_result_migrates_legacy_target_to_alternatives() -> None:
    legacy = ReviewResult.from_cache_item(_review_row(0, 1.0))
    current = ReviewResult.from_cache_item({**_review_row(1, 1.0), 'target': ['A', 'B']})

    assert legacy.target == ['answer']
    assert current.target == ['A', 'B']
    with pytest.raises(ValueError, match='must not be an empty list'):
        ReviewResult.from_cache_item({**_review_row(2, 1.0), 'target': []})


def _make_manager(tmp_path: Path) -> CacheManager:
    outputs = OutputsStructure(outputs_dir=str(tmp_path), is_make=True)
    return CacheManager(outputs=outputs, model_name='mock-model', benchmark_name='mock-bench')


def _write_review_cache(manager: CacheManager, subset: str, rows: list[Dict[str, Any]]) -> str:
    review_file = manager.get_review_cache_path(subset)
    with open(review_file, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    return review_file


@pytest.fixture
def caplog_evalscope(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> pytest.LogCaptureFixture:
    """Capture records from EvalScope's non-propagating logger."""
    monkeypatch.setattr(logging.getLogger('evalscope'), 'propagate', True)
    caplog.set_level(logging.WARNING, logger='evalscope')
    return caplog


def test_filter_review_cache_intersects_and_dedupes(
    tmp_path: Path,
    caplog_evalscope: pytest.LogCaptureFixture,
) -> None:
    manager = _make_manager(tmp_path)
    task_states = [_make_task_state(0), _make_task_state(1)]
    _write_review_cache(
        manager,
        'default',
        [
            _review_row(0, 1.0),
            _review_row(1, 0.0),
            _review_row(1, 1.0),
            _review_row(99, 0.5),
        ],
    )

    cached_scores, remaining_states = manager.filter_review_cache('default', task_states)

    assert [score.sample_id for score in cached_scores] == [0, 1]
    assert cached_scores[1].score.main_value == 1.0
    assert remaining_states == []
    assert 'Dropped 1 orphan and 1 duplicate rows' in caplog_evalscope.text


def test_filter_review_cache_does_not_merge_distinct_repeat_samples(tmp_path: Path) -> None:
    manager = _make_manager(tmp_path)
    task_states = [_make_task_state(10, group_id=5), _make_task_state(11, group_id=5)]
    _write_review_cache(manager, 'default', [_review_row(10, 1.0), _review_row(11, 0.0)])

    cached_scores, remaining_states = manager.filter_review_cache('default', task_states)

    assert [score.sample_id for score in cached_scores] == [10, 11]
    assert remaining_states == []


def test_filter_review_cache_returns_all_states_when_no_cache(tmp_path: Path) -> None:
    manager = _make_manager(tmp_path)
    task_states = [_make_task_state(0), _make_task_state(1)]

    cached_scores, remaining_states = manager.filter_review_cache('default', task_states)

    assert cached_scores == []
    assert remaining_states == task_states


def test_filter_review_cache_keeps_uncovered_states(tmp_path: Path) -> None:
    manager = _make_manager(tmp_path)
    task_states = [_make_task_state(0), _make_task_state(1), _make_task_state(2)]
    _write_review_cache(manager, 'default', [_review_row(2, 0.0)])

    cached_scores, remaining_states = manager.filter_review_cache('default', task_states)

    assert [score.sample_id for score in cached_scores] == [2]
    assert [state.sample_id for state in remaining_states] == [0, 1]


def test_filter_review_cache_skips_malformed_and_schema_invalid_rows(
    tmp_path: Path,
    caplog_evalscope: pytest.LogCaptureFixture,
) -> None:
    manager = _make_manager(tmp_path)
    task_states = [_make_task_state(0), _make_task_state(1)]
    review_file = _write_review_cache(
        manager,
        'default',
        [
            _review_row(0, 1.0),
            {'legacy_field': 'not a valid ReviewResult'},
            _review_row(1, 0.0),
        ],
    )
    with open(review_file, 'a', encoding='utf-8') as f:
        f.write('{"sample_score":')

    cached_scores, remaining_states = manager.filter_review_cache('default', task_states)

    assert [score.sample_id for score in cached_scores] == [0, 1]
    assert remaining_states == []
    assert 'Skipping invalid JSONL row' in caplog_evalscope.text
    assert 'Skipping invalid review cache row' in caplog_evalscope.text


def test_filter_prediction_cache_skips_malformed_and_schema_invalid_rows(
    tmp_path: Path,
    caplog_evalscope: pytest.LogCaptureFixture,
) -> None:
    manager = _make_manager(tmp_path)
    dataset = MemoryDataset(
        samples=[
            Sample(id=0, input='question-0', target='answer'),
            Sample(id=1, input='question-1', target='answer'),
        ],
        name='dummy',
    )
    valid_row = ModelResult.from_task_state(_make_task_state(0)).model_dump(mode='json')
    incomplete_row = ModelResult.from_task_state(_make_task_state(1)).model_dump(mode='json')
    incomplete_row['model_output'] = None
    prediction_file = manager.get_prediction_cache_path('default')
    with open(prediction_file, 'w', encoding='utf-8') as f:
        f.write(json.dumps(valid_row) + '\n')
        f.write(json.dumps(incomplete_row) + '\n')
        f.write(json.dumps({'legacy_field': 'not a valid ModelResult'}) + '\n')
        f.write('{"index":')

    cached_task_states, filtered_dataset = manager.filter_prediction_cache('default', dataset)

    assert [state.sample_id for state in cached_task_states] == [0]
    assert [sample.id for sample in filtered_dataset.samples] == [1]
    assert 'Skipping invalid JSONL row' in caplog_evalscope.text
    assert 'Skipping invalid prediction cache row' in caplog_evalscope.text


@pytest.mark.parametrize('invalid_tail', [False, True])
def test_filter_prediction_cache_keeps_last_valid_prediction(tmp_path: Path, invalid_tail: bool) -> None:
    manager = _make_manager(tmp_path)
    dataset = MemoryDataset(samples=[Sample(id=i, input=f'question-{i}', target='answer') for i in range(3)])
    for sample_id, answer in [(0, 'first'), (1, 'other'), (0, 'latest')]:
        state = _make_task_state(sample_id)
        state.output = ModelOutput.from_content(model='mock-model', content=answer)
        manager.save_prediction_cache('default', state)
    manager.close()
    if invalid_tail:
        row = ModelResult.from_task_state(_make_task_state(0)).model_dump(mode='json')
        row['model_output'] = None
        with open(manager.get_prediction_cache_path('default'), 'a', encoding='utf-8') as f:
            f.write(json.dumps(row) + '\n')

    cached_states, remaining_dataset = manager.filter_prediction_cache('default', dataset)

    assert [state.sample_id for state in cached_states] == [0, 1]
    assert [state.output.completion for state in cached_states] == ['latest', 'other']
    assert [sample.id for sample in remaining_dataset] == [2]


@pytest.mark.parametrize('resume', [False, True])
def test_home_relative_work_dir_names_one_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resume: bool
) -> None:
    home = tmp_path / 'home'
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('USERPROFILE', str(home))
    monkeypatch.chdir(tmp_path)
    expected = str(home / 'case')

    def setup(**work_dir_args: Any):
        task_cfg = TaskConfig(model='mock', eval_type=EvalType.MOCK_LLM, datasets=['gsm8k'], **work_dir_args)
        outputs = setup_work_directory(task_cfg)
        # Benchmarks build paths from task_cfg.work_dir, the cache from outputs: both must agree.
        assert task_cfg.work_dir == outputs.outputs_dir == expected
        return CacheManager(outputs, model_name='mock-model', benchmark_name='mock-bench')

    manager = setup(work_dir='~/case', no_timestamp=True)
    state = _make_task_state(0)
    manager.save_prediction_cache('default', state)
    manager.delete_review_cache('default')
    manager.save_review_cache('default', state, SampleScore(sample_id=0, score=Score(value={'acc': 1.0})))
    manager.commit_review_reruns()
    manager.close()

    if resume:
        manager = setup(use_cache='~/case')
    dataset = MemoryDataset(samples=[Sample(id=0, input='question-0', target='answer')])
    cached_states, remaining_dataset = manager.filter_prediction_cache('default', dataset)
    cached_scores, _ = manager.filter_review_cache('default', cached_states)

    assert [state.sample_id for state in cached_states] == [0]
    assert len(remaining_dataset) == 0
    assert [score.sample_id for score in cached_scores] == [0]
    assert not (tmp_path / '~').exists()


def test_close_discards_uncommitted_review_reruns(tmp_path: Path) -> None:
    manager = _make_manager(tmp_path)
    review_file = _write_review_cache(manager, 'default', [_review_row(0, 1.0)])
    original = Path(review_file).read_bytes()

    manager.delete_review_cache('default')
    rerun_files = list(Path(review_file).parent.glob('*.rerun-*'))
    assert len(rerun_files) == 1
    assert rerun_files[0].exists()

    manager.close()

    assert manager._review_reruns == {}
    assert not rerun_files[0].exists()
    assert Path(review_file).read_bytes() == original


@pytest.mark.parametrize('stage', ['create', 'close'])
def test_close_discards_rerun_interrupted_during_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    manager = _make_manager(tmp_path)
    review_file = Path(_write_review_cache(manager, 'default', [_review_row(0, 1.0)]))
    original = review_file.read_bytes()
    created = []
    real_open = open

    class InterruptedClose:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self.handle

        def __exit__(self, *args):
            self.handle.close()
            raise KeyboardInterrupt('interrupted while closing rerun file')

    def interrupting_open(path, mode='r', *args, **kwargs):
        handle = real_open(path, mode, *args, **kwargs)
        if mode == 'x' and '.rerun-' in os.fspath(path):
            created.append(Path(path))
            if stage == 'create':
                handle.close()
                raise KeyboardInterrupt('interrupted while creating rerun file')
            return InterruptedClose(handle)
        return handle

    with monkeypatch.context() as patch:
        patch.setattr('builtins.open', interrupting_open)
        with pytest.raises(KeyboardInterrupt, match='interrupted while'):
            manager.delete_review_cache('default')

    assert len(created) == 1
    assert created[0].exists()
    assert manager._review_reruns == {str(review_file): str(created[0])}

    manager.close()

    assert not created[0].exists()
    assert manager._review_reruns == {}
    assert review_file.read_bytes() == original


def test_close_preserves_existing_file_when_rerun_creation_collides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _make_manager(tmp_path)
    review_file = Path(_write_review_cache(manager, 'default', [_review_row(0, 1.0)]))

    class FixedUUID:
        hex = 'fixed'

    monkeypatch.setattr('evalscope.api.evaluator.cache.uuid.uuid4', lambda: FixedUUID())
    existing = Path(f'{review_file}.rerun-fixed')
    existing.write_text('existing content', encoding='utf-8')

    with pytest.raises(FileExistsError):
        manager.delete_review_cache('default')
    manager.close()

    assert existing.read_text(encoding='utf-8') == 'existing content'


def test_close_preserves_interrupt_when_rerun_unlink_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _make_manager(tmp_path)
    review_file = Path(_write_review_cache(manager, 'blocked', [_review_row(0, 1.0)]))
    original = review_file.read_bytes()
    for subset in ('blocked', 'other'):
        manager.delete_review_cache(subset)
    blocked, other = manager._review_reruns.values()
    writers = [manager._get_writer(path) for path in (blocked, other, manager.get_prediction_cache_path('blocked'))]
    for writer in writers:
        writer.write({'value': 1})

    unlink = os.unlink

    def unlink_blocked(path: str) -> None:
        if path == blocked:
            raise PermissionError(path)
        unlink(path)

    with monkeypatch.context() as patch:
        patch.setattr(os, 'unlink', unlink_blocked)
        with pytest.raises(KeyboardInterrupt, match='evaluation interrupted'):
            try:
                raise KeyboardInterrupt('evaluation interrupted')
            finally:
                manager.close()

    assert not manager._writers
    assert all(writer._file is None for writer in writers)
    assert Path(blocked).exists()
    assert not Path(other).exists()
    manager.commit_review_reruns()
    assert review_file.read_bytes() == original
    assert Path(blocked).exists()
    manager.close()
    assert not Path(blocked).exists()


def test_filter_prediction_cache_keeps_distinct_repeat_samples(tmp_path: Path) -> None:
    manager = _make_manager(tmp_path)
    states = [_make_task_state(i, group_id=0) for i in range(2)]
    dataset = MemoryDataset(samples=[Sample(id=i, group_id=0, input='question', target='answer') for i in range(2)])
    for state in states:
        manager.save_prediction_cache('default', state)
    manager.close()

    cached_states, remaining_dataset = manager.filter_prediction_cache('default', dataset)

    assert [state.sample_id for state in cached_states] == [0, 1]
    assert [state.group_id for state in cached_states] == [0, 0]
    assert len(remaining_dataset) == 0

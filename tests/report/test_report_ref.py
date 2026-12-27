# Copyright (c) Alibaba, Inc. and its affiliates.
"""Unit tests for the ReportRef identity contract."""
from pathlib import Path

import pytest

from evalscope.report import Report, ReportRef
from evalscope.report.data_frames import load_report_bundle, scan_report_refs


def test_key_and_parse_round_trip() -> None:
    ref = ReportRef(run_id='20260811_152001', model_id='qwen-plus')
    assert ref.key == '20260811_152001/qwen-plus'
    assert ReportRef.parse(ref.key) == ref
    assert str(ref) == ref.key


def test_scan_report_refs_treats_brackets_as_literal_names(tmp_path: Path) -> None:
    root = tmp_path / 'outputs[1]'
    ref = ReportRef(run_id='run[2]', model_id='model')
    (root / ref.run_id / 'reports' / ref.model_id).mkdir(parents=True)

    assert scan_report_refs(str(root)) == [ref]


def test_load_report_bundle_does_not_match_a_sibling_run(tmp_path: Path) -> None:
    ref = ReportRef(run_id='run[1]', model_id='model[2]')
    sibling = ReportRef(run_id='run1', model_id='model2')
    for item in (ref, sibling):
        run = tmp_path / item.run_id
        report = Report(dataset_name=item.run_id, model_name=item.model_id, perf_metrics={})
        report.to_json(str(run / 'reports' / item.model_id / 'report.json'))
        (run / 'configs').mkdir()
        (run / 'configs' / 'task.yaml').write_text(f'model: "{item.model_id}"\n', encoding='utf-8')

    reports, datasets, config = load_report_bundle(str(tmp_path), ref)

    assert [report.model_name for report in reports] == [ref.model_id]
    assert datasets == [ref.run_id]
    assert config['model'] == ref.model_id


def test_parse_splits_on_the_first_separator() -> None:
    # Everything after the first separator is the model id; a model id never spans two segments in
    # practice, but the split contract keeps the run id unambiguous.
    ref = ReportRef.parse('run/model')
    assert ref.run_id == 'run'
    assert ref.model_id == 'model'


def test_parse_rejects_a_value_without_a_separator() -> None:
    with pytest.raises(ValueError):
        ReportRef.parse('run-only')


@pytest.mark.parametrize('bad', ['', '.', '..'])
def test_rejects_empty_and_dot_segments(bad: str) -> None:
    with pytest.raises(ValueError):
        ReportRef(run_id=bad, model_id='model')
    with pytest.raises(ValueError):
        ReportRef(run_id='run', model_id=bad)


@pytest.mark.parametrize('bad', ['a/b', 'a\\b'])
def test_rejects_path_separators(bad: str) -> None:
    with pytest.raises(ValueError):
        ReportRef(run_id=bad, model_id='model')
    with pytest.raises(ValueError):
        ReportRef(run_id='run', model_id=bad)

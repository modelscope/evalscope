# Copyright (c) Alibaba, Inc. and its affiliates.
"""Tests for the service's result deletion setting."""

from pathlib import Path

import pytest

from evalscope.service.app import create_app


@pytest.mark.parametrize(
    ('endpoint', 'report_path'),
    [
        ('/api/v1/perf/run?path=perf-run', 'perf-run/perf_report.html'),
        ('/api/v1/reports/runs/eval-run/models/model', 'eval-run/reports/model/report.json'),
    ],
)
@pytest.mark.parametrize('allow_result_deletion', [False, True], ids=['default', 'enabled'])
def test_result_deletion(tmp_path: Path, endpoint: str, report_path: str, allow_result_deletion: bool) -> None:
    report = tmp_path / report_path
    report.parent.mkdir(parents=True)
    report.write_text('{}', encoding='utf-8')

    if allow_result_deletion:
        client = create_app(outputs=str(tmp_path), allow_result_deletion=True).test_client()
    else:
        client = create_app(outputs=str(tmp_path)).test_client()
    response = client.delete(endpoint)
    config = client.get('/api/v1/config')

    assert response.status_code == (200 if allow_result_deletion else 403)
    assert report.exists() is not allow_result_deletion
    assert config.headers.get('X-EvalScope-Allow-Result-Deletion') == ('true' if allow_result_deletion else None)

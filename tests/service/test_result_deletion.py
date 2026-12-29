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

    app = create_app(outputs=str(tmp_path), allow_result_deletion=allow_result_deletion)
    client = app.test_client()
    response = client.delete(endpoint)
    config = client.get('/api/v1/config')

    assert response.status_code == (200 if allow_result_deletion else 403)
    assert report.exists() is not allow_result_deletion
    assert config.get_json()['allow_result_deletion'] is allow_result_deletion


def test_default_app_reports_deletion_disabled(tmp_path: Path) -> None:
    client = create_app(outputs=str(tmp_path)).test_client()
    assert client.get('/api/v1/config').get_json()['allow_result_deletion'] is False


@pytest.mark.parametrize('flag', [[], ['--allow-result-deletion']], ids=['default', 'opt-in'])
def test_service_startup_option(monkeypatch: pytest.MonkeyPatch, flag: list[str]) -> None:
    import argparse

    import evalscope.service
    from evalscope.cli.start_service import ServiceCMD

    started = {}
    monkeypatch.setattr(evalscope.service, 'run_service', lambda **kwargs: started.update(kwargs))
    parser = argparse.ArgumentParser()
    ServiceCMD.define_args(parser.add_subparsers())
    args = parser.parse_args(['service', *flag])
    args.func(args).execute()

    assert started['allow_result_deletion'] is bool(flag)

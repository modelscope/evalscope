# Copyright (c) Alibaba, Inc. and its affiliates.

"""Issue #2238 finding 2: a perf task whose requests all fail must not be
reported as a clean 'completed' success."""

import pytest

pytest.importorskip('flask')

from unittest import mock

from evalscope.perf.utils.perf_constants import Metrics
from evalscope.service.app import create_app


def _invoke_with_result(tmp_path, task_id: str, result: dict) -> tuple:
    app = create_app(outputs=str(tmp_path))
    module = 'evalscope.service.blueprints.perf'
    payload = {
        'model': 'stub',
        'api': 'openai',
        'dataset': 'openqa',
        'url': 'http://example.test/v1/chat/completions',
    }
    with mock.patch(f'{module}.create_log_file'), \
            mock.patch(f'{module}.finish_task') as finish, \
            mock.patch(f'{module}.run_in_subprocess', return_value=result):
        response = app.test_client().post(
            '/api/v1/perf/invoke', headers={'EvalScope-Task-Id': task_id}, json=payload,
        )
    return response, finish


def test_all_failed_requests_mark_task_error(tmp_path) -> None:
    result = {
        'parallel_1_number_10': {
            'metrics': {
                Metrics.TOTAL_REQUESTS: 10,
                Metrics.SUCCEED_REQUESTS: 0,
                Metrics.FAILED_REQUESTS: 10,
            },
        },
    }
    response, finish = _invoke_with_result(tmp_path, 'all-failed', result)

    assert response.status_code == 200
    body = response.get_json()
    assert body['status'] == 'error'
    assert 'All 10 requests failed' in body['error']
    finish.assert_called_once_with('all-failed', 'error')


def test_partial_failures_still_complete(tmp_path) -> None:
    result = {
        'parallel_1_number_10': {
            'metrics': {
                Metrics.TOTAL_REQUESTS: 10,
                Metrics.SUCCEED_REQUESTS: 7,
                Metrics.FAILED_REQUESTS: 3,
            },
        },
    }
    response, finish = _invoke_with_result(tmp_path, 'partial-failed', result)

    assert response.status_code == 200
    assert response.get_json()['status'] == 'completed'
    finish.assert_called_once_with('partial-failed', 'completed')


def test_all_succeed_completes_normally(tmp_path) -> None:
    result = {
        'parallel_1_number_10': {
            'metrics': {
                Metrics.TOTAL_REQUESTS: 10,
                Metrics.SUCCEED_REQUESTS: 10,
                Metrics.FAILED_REQUESTS: 0,
            },
        },
    }
    response, finish = _invoke_with_result(tmp_path, 'all-succeed', result)

    assert response.status_code == 200
    assert response.get_json()['status'] == 'completed'
    finish.assert_called_once_with('all-succeed', 'completed')

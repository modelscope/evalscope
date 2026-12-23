"""Report readers must release the database even when their query fails."""
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import pytest

from evalscope.perf.utils.db_util import create_result_table, get_percentile_results, speed_benchmark_result
from evalscope.perf.utils.report.perf_data import RunLoader


@pytest.mark.parametrize('reader', [get_percentile_results, speed_benchmark_result])
@pytest.mark.parametrize('missing_table', [False, True])
def test_report_reader_closes_connection(reader, missing_table, tmp_path, monkeypatch):
    db = str(tmp_path / 'benchmark.db')
    if not missing_table:
        with closing(sqlite3.connect(db)) as setup:
            create_result_table(setup.cursor())
            setup.commit()

    # Hold a reference so garbage collection cannot hide a missing close.
    connection = sqlite3.connect(db)
    monkeypatch.setattr(sqlite3, 'connect', lambda path: connection)
    try:
        if missing_table:
            with pytest.raises(sqlite3.OperationalError, match='no such table'):
                reader(db)
        else:
            reader(db)
        with pytest.raises(sqlite3.ProgrammingError, match='closed'):
            connection.execute('SELECT 1')
    finally:
        connection.close()


@pytest.mark.parametrize(
    'reader', [RunLoader._load_db, RunLoader.count_requests, RunLoader.count_request_samples, RunLoader.query_requests]
)
@pytest.mark.parametrize('missing_table', [False, True])
def test_run_loader_closes_connection(
    reader: Callable[[str], object], missing_table: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with closing(sqlite3.connect(tmp_path / 'benchmark_data.db')) as connection:
        if not missing_table:
            create_result_table(connection.cursor())
            connection.commit()
        monkeypatch.setattr(sqlite3, 'connect', lambda path: connection)
        reader(str(tmp_path))
        with pytest.raises(sqlite3.ProgrammingError, match='closed'):
            connection.execute('SELECT 1')

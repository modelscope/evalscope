"""Report readers must release the database even when their query fails."""
import sqlite3
from contextlib import closing

import pytest

from evalscope.perf.utils.db_util import create_result_table, get_percentile_results, speed_benchmark_result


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

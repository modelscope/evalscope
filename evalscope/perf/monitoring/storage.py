"""Raw monitoring storage, lossless CSV export, and idempotent result import."""

import csv
import json
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS monitor_config (
    run_id TEXT PRIMARY KEY, config_json TEXT NOT NULL, clock_json TEXT NOT NULL,
    status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS monitor_data (
    id TEXT PRIMARY KEY, run_id TEXT NOT NULL, source_id TEXT NOT NULL, scrape_id TEXT NOT NULL,
    scrape_start_perf_ns INTEGER NOT NULL, scrape_end_perf_ns INTEGER NOT NULL,
    scrape_start_utc_ns INTEGER NOT NULL, scrape_end_utc_ns INTEGER NOT NULL,
    family_name TEXT NOT NULL, family_type TEXT NOT NULL, sample_name TEXT NOT NULL,
    component TEXT NOT NULL, help_text TEXT, exemplar_json TEXT,
    labels_json TEXT NOT NULL, value_raw TEXT NOT NULL, value REAL, validity TEXT NOT NULL,
    measurement_timestamp_s REAL, unit TEXT
);
CREATE INDEX IF NOT EXISTS monitor_data_series_time
    ON monitor_data(run_id, source_id, sample_name, scrape_end_perf_ns);
CREATE TABLE IF NOT EXISTS monitor_events (
    id TEXT PRIMARY KEY, run_id TEXT NOT NULL, source_id TEXT, scrape_id TEXT,
    perf_ns INTEGER NOT NULL, utc_ns INTEGER NOT NULL, event_type TEXT NOT NULL, payload_json TEXT NOT NULL
);
"""
TARGET_SCHEMA = """
CREATE TABLE IF NOT EXISTS monitor_targets (
    run_id TEXT NOT NULL, target_id TEXT NOT NULL, source_id TEXT NOT NULL, node_name TEXT,
    config_json TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
    PRIMARY KEY (run_id, target_id)
);
CREATE TABLE IF NOT EXISTS monitor_identity (
    run_id TEXT NOT NULL, record_type TEXT NOT NULL, record_id TEXT NOT NULL, target_id TEXT NOT NULL,
    PRIMARY KEY (record_type, record_id)
);
CREATE INDEX IF NOT EXISTS monitor_identity_target ON monitor_identity(run_id, target_id);
"""
TABLES = ('monitor_config', 'monitor_data', 'monitor_events', 'monitor_targets', 'monitor_identity')


def ensure_schema(connection: sqlite3.Connection) -> None:
    """Create the raw sample, target identity and event tables."""
    connection.executescript(SCHEMA + TARGET_SCHEMA)
    connection.commit()


def export_csv(database: Path) -> None:
    """Stream raw tables to CSV without loading the run into memory."""
    with sqlite3.connect(database) as connection:
        for table, filename in zip(
            TABLES, ('config.csv', 'raw_samples.csv', 'events.csv', 'targets.csv', 'identity.csv')
        ):
            if not connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                continue
            columns = [row[1] for row in connection.execute(f'PRAGMA table_info({table})')]
            cursor = connection.execute(f'SELECT {",".join(columns)} FROM {table}')
            temporary = database.parent / f'{filename}.tmp'
            with temporary.open('w', encoding='utf-8', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow([column[0] for column in cursor.description])
                writer.writerows(cursor)
            temporary.replace(database.parent / filename)


def merge_database(source: Path, target: Path) -> None:
    """Import once request writers have closed; repeated imports are safe."""
    if not target.exists():
        raise FileNotFoundError(f'Result database does not exist: {target}')
    with sqlite3.connect(source.resolve().as_uri() + '?mode=ro', uri=True) as raw:
        validate_target_identity(raw)
    with sqlite3.connect(target, timeout=2) as connection:
        ensure_schema(connection)
        connection.execute('ATTACH DATABASE ? AS monitoring', (str(source),))
        with connection:
            for table in TABLES:
                if not connection.execute(
                    "SELECT 1 FROM monitoring.sqlite_master WHERE type='table' AND name=?", (table,)
                ).fetchone():
                    continue
                target_columns = [row[1] for row in connection.execute(f'PRAGMA main.table_info({table})')]
                source_columns = {row[1] for row in connection.execute(f'PRAGMA monitoring.table_info({table})')}
                columns = ','.join(name for name in target_columns if name in source_columns)
                connection.execute(
                    f'INSERT OR IGNORE INTO main.{table} ({columns}) SELECT {columns} FROM monitoring.{table}'
                )


def write_manifest(directory: Path, payload: dict) -> None:
    """Atomically publish collection and import status."""
    temporary = directory / 'manifest.json.tmp'
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(directory / 'manifest.json')


def validate_target_identity(connection: sqlite3.Connection) -> None:
    """Reject damaged new-format identities instead of merging unnamed machines."""
    tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if 'monitor_targets' not in tables or not connection.execute('SELECT 1 FROM monitor_targets LIMIT 1').fetchone():
        has_identity = (
            'monitor_identity' in tables and connection.execute('SELECT 1 FROM monitor_identity LIMIT 1').fetchone()
        )
        config_columns = {row[1] for row in connection.execute('PRAGMA table_info(monitor_config)')}
        machine_configured = 'config_json' in config_columns and any(
            json.loads(row[0] or '{}').get('nodes')
            for row in connection.execute('SELECT config_json FROM monitor_config')
        )
        if has_identity or machine_configured:
            raise ValueError('Monitoring target identities are incomplete or inconsistent')
        return
    if 'monitor_identity' not in tables:
        raise ValueError('Monitoring target identities are incomplete or inconsistent')
    for table, kind in (('monitor_data', 'sample'), ('monitor_events', 'event')):
        if table not in tables:
            raise ValueError('Monitoring target identities are incomplete or inconsistent')
        columns = {row[1] for row in connection.execute(f'PRAGMA table_info({table})')}
        if not {'id', 'run_id', 'source_id'} <= columns:
            raise ValueError('Monitoring target identities are incomplete or inconsistent')
        machine_event = 'd.source_id IS NOT NULL AND ' if kind == 'event' else ''
        invalid = connection.execute(
            f"""SELECT 1 FROM {table} AS d
                LEFT JOIN monitor_identity AS i ON i.record_type=? AND i.record_id=d.id AND i.run_id=d.run_id
                LEFT JOIN monitor_targets AS t ON t.target_id=i.target_id AND t.run_id=d.run_id
                WHERE {machine_event}(t.target_id IS NULL OR t.source_id != d.source_id) LIMIT 1""",
            (kind,),
        ).fetchone()
        if invalid:
            raise ValueError('Monitoring target identities are incomplete or inconsistent')

    if 'scrape_id' in {row[1] for row in connection.execute('PRAGMA table_info(monitor_data)')}:
        mismatched = connection.execute("""
            SELECT 1 FROM monitor_data d
            LEFT JOIN monitor_identity si ON si.record_type='sample' AND si.record_id=d.id AND si.run_id=d.run_id
            LEFT JOIN monitor_events e ON e.run_id=d.run_id AND e.scrape_id=d.scrape_id
                AND e.event_type IN ('scrape','scrape_error')
            LEFT JOIN monitor_identity ei ON ei.record_type='event' AND ei.record_id=e.id AND ei.run_id=e.run_id
            WHERE e.id IS NULL OR si.target_id != ei.target_id LIMIT 1
        """).fetchone()
        if mismatched:
            raise ValueError('Monitoring target identities are incomplete or inconsistent')

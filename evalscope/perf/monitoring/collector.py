"""Collect standard metric families in a dedicated child process."""

import asyncio
import errno
import json
import math
import socket
import sqlite3
import time
import uuid
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import BoundedSemaphore, Thread
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
from prometheus_client.openmetrics.parser import text_string_to_metric_families as parse_openmetrics
from prometheus_client.parser import text_string_to_metric_families as parse_prometheus

from .config import MetricSelection, MonitorConfig, MonitorSourceConfig
from .storage import ensure_schema


def parse_samples(text: str, content_type: str, source: MonitorSourceConfig) -> Tuple[List[dict], List[str]]:
    """Preserve scalar samples and complete classic histogram/summary families."""
    media_type = content_type.split(';')[0].strip().lower()
    if media_type not in ('text/plain', 'application/openmetrics-text'):
        raise ValueError(f'Unsupported metrics Content-Type: {content_type}')
    parser = parse_openmetrics if media_type == 'application/openmetrics-text' else parse_prometheus
    selection = source.metrics
    families = selection.families if isinstance(selection, MetricSelection) else []
    names = (
        selection.samples
        if isinstance(selection, MetricSelection)
        else selection
        if isinstance(selection, list)
        else []
    )
    found = set()
    rows = []
    for family in parser(text):
        for sample in family.samples:
            if not all(sample.labels.get(key) in candidates for key, candidates in source.match_labels.items()):
                continue
            if selection != '*' and family.name not in families and sample.name not in names:
                continue
            if getattr(sample, 'native_histogram', None) is not None:
                raise ValueError('Native histogram samples are not supported')
            found.update((family.name, sample.name))
            value = float(sample.value)
            validity = 'valid' if math.isfinite(value) else 'nonfinite'
            timestamp = sample.timestamp
            component = 'value'
            if family.type in ('histogram', 'summary', 'counter', 'gaugehistogram'):
                component = next(
                    (
                        suffix
                        for suffix in ('bucket', 'sum', 'count', 'created', 'gsum', 'gcount')
                        if sample.name.endswith('_' + suffix)
                    ),
                    'quantile' if 'quantile' in sample.labels else 'value',
                )
            exemplar = getattr(sample, 'exemplar', None)
            rows.append(
                {
                    'family_name': family.name,
                    'family_type': family.type,
                    'sample_name': sample.name,
                    'component': component,
                    'help_text': family.documentation,
                    'exemplar_json': json.dumps(exemplar._asdict(), default=str) if exemplar is not None else None,
                    'labels_json': json.dumps(sample.labels, sort_keys=True, separators=(',', ':')),
                    'value_raw': str(sample.value),
                    'value': value if validity == 'valid' else None,
                    'validity': validity,
                    'measurement_timestamp_s': float(timestamp) if timestamp is not None else None,
                    'unit': getattr(family, 'unit', '') or None,
                }
            )
    identities = Counter((row['sample_name'], row['labels_json']) for row in rows)
    for row in rows:
        if identities[(row['sample_name'], row['labels_json'])] > 1:
            row.update(value=None, validity='duplicate')
    missing = sorted(set(families + names) - found)
    if selection == '*' and not rows:
        missing = ['* (no matching samples)']
    return rows, missing


_DNS_SLOTS = BoundedSemaphore(5)


class MetricsResolver(aiohttp.abc.AbstractResolver):
    """Bound DNS workers without making resolver shutdown extend the HTTP deadline."""

    async def resolve(self, host: str, port: int = 0, family: int = socket.AF_INET) -> List[dict]:
        if not _DNS_SLOTS.acquire(blocking=False):
            raise OSError(errno.EAGAIN, 'Metrics DNS worker limit reached')
        loop = asyncio.get_running_loop()
        future = loop.create_future()

        def complete(addresses: List[dict], error: Optional[Exception]) -> None:
            if not future.done():
                if error is not None:
                    future.set_exception(error)
                else:
                    future.set_result(addresses)

        def resolve_blocking() -> None:
            addresses = []
            error = None
            try:
                for af, _, proto, _, address in socket.getaddrinfo(host, port, family, socket.SOCK_STREAM):
                    numeric, service = socket.getnameinfo(address, socket.NI_NUMERICHOST | socket.NI_NUMERICSERV)
                    addresses.append(
                        dict(
                            hostname=host,
                            host=numeric,
                            port=int(service),
                            family=af,
                            proto=proto,
                            flags=socket.AI_NUMERICHOST | socket.AI_NUMERICSERV,
                        )
                    )
            except Exception as exc:
                error = exc
            finally:
                _DNS_SLOTS.release()
            try:
                loop.call_soon_threadsafe(complete, addresses, error)
            except RuntimeError:
                pass  # A timed-out scrape has already closed its event loop.

        try:
            Thread(target=resolve_blocking, name='metrics-dns', daemon=True).start()
        except Exception:
            _DNS_SLOTS.release()
            raise
        return await future

    async def close(self) -> None:
        """Do not wait for OS DNS calls; late results are discarded safely."""


async def _fetch_response(source: MonitorSourceConfig, timeout: float) -> Tuple[bytes, str, int]:
    if source.url is None:
        raise ValueError('Resolve the inference metrics URL before starting the collector')
    headers = {
        'Accept': {
            'prometheus': 'text/plain; version=0.0.4',
            'openmetrics': 'application/openmetrics-text; version=1.0.0',
            'auto': 'application/openmetrics-text; version=1.0.0; q=0.9, text/plain; version=0.0.4; q=1.0',
        }[source.exposition_format],
        **source.runtime_headers(),
    }
    # This client is isolated from inference connections and environment proxies.
    connector = aiohttp.TCPConnector(resolver=MetricsResolver())
    async with aiohttp.ClientSession(
        connector=connector,
        timeout=aiohttp.ClientTimeout(total=timeout, ceil_threshold=float('inf')),
        trust_env=False,
    ) as session:
        async with session.get(source.url, headers=headers, allow_redirects=not source.runtime_headers()) as response:
            if 300 <= response.status < 400:
                raise ValueError('Authenticated metrics redirects are not followed')
            response.raise_for_status()
            body = bytearray()
            async for chunk in response.content.iter_chunked(65536):
                body.extend(chunk)
                if len(body) > 32 * 1024 * 1024:
                    raise ValueError('Metrics response exceeds 32 MiB')
            return bytes(body), response.headers.get('Content-Type', ''), response.status


def fetch(source: MonitorSourceConfig, timeout: float) -> Dict[str, Any]:
    """Fetch an endpoint with a total HTTP deadline, including streaming reads."""
    start_perf, start_utc = time.perf_counter_ns(), time.time_ns()
    result: Dict[str, Any] = {'start_perf': start_perf, 'start_utc': start_utc}
    try:
        text, content_type, status = asyncio.run(_fetch_response(source, timeout))
        rows, missing = parse_samples(text.decode('utf-8'), content_type, source)
        if time.perf_counter_ns() - start_perf > timeout * 1e9:
            raise TimeoutError('Metrics collection exceeded its total deadline')
        result.update(rows=rows, missing=missing, http_status=status)
        if any(row['validity'] == 'duplicate' for row in rows):
            result['error'] = 'Metrics include duplicate sample identities'
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
    result.update(end_perf=time.perf_counter_ns(), end_utc=time.time_ns())
    return result


def collect(config: MonitorConfig, directory: str, run_id: str, stop: Any, ready: Any, messages: Any) -> None:
    """Run endpoint schedules and transactions entirely outside the benchmark loop."""
    database = Path(directory) / 'monitoring.db'
    connection = sqlite3.connect(database)
    ensure_schema(connection)
    before = time.perf_counter_ns()
    utc = time.time_ns()
    after = time.perf_counter_ns()
    clock = {'perf_before_ns': before, 'utc_ns': utc, 'perf_after_ns': after, 'clock': 'client_perf_counter'}
    connection.execute(
        'INSERT INTO monitor_config (run_id,config_json,clock_json,status) VALUES (?,?,?,?)',
        (
            run_id,
            config.model_dump_json(exclude_none=True),
            json.dumps(clock),
            'collecting',
        ),
    )
    connection.commit()
    targets = config.targets()
    sources = {key: target.config for key, target in targets.items()}
    attempted = set()
    pending: Dict[str, Future] = {}
    deadlines = dict.fromkeys(sources, time.perf_counter())
    ready_deadline = time.perf_counter() + max(source.timeout_s or config.timeout_s for source in sources.values()) + 1
    status = 'completed'
    target_errors = {}

    def event(kind: str, payload: dict, source_id: str = None, scrape_id: str = None) -> None:
        record_id = str(uuid.uuid4())
        target = targets.get(source_id)
        connection.execute(
            'INSERT INTO monitor_events VALUES (?,?,?,?,?,?,?,?)',
            (
                record_id,
                run_id,
                target.source_type if target else source_id,
                scrape_id,
                time.perf_counter_ns(),
                time.time_ns(),
                kind,
                json.dumps(payload),
            ),
        )
        if target:
            connection.execute('INSERT INTO monitor_identity VALUES (?,?,?,?)', (run_id, 'event', record_id, source_id))

    try:
        event('clock_anchor', clock)
        for key, target in targets.items():
            connection.execute(
                'INSERT INTO monitor_targets(run_id,target_id,source_id,node_name,config_json) VALUES (?,?,?,?,?)',
                (run_id, key, target.source_type, target.node_name, target.config.model_dump_json(exclude_none=True)),
            )
        connection.commit()
        with ThreadPoolExecutor(max_workers=min(5, len(sources))) as executor:
            while not stop.is_set() or pending:
                now = time.perf_counter()
                for name in sorted(sources, key=deadlines.get):
                    source = sources[name]
                    if len(pending) >= 5:
                        break
                    if not stop.is_set() and name not in pending and now >= deadlines[name]:
                        interval = source.interval_s or config.interval_s
                        pending[name] = executor.submit(fetch, source, source.timeout_s or config.timeout_s)
                        skipped = max(0, int((now - deadlines[name]) / interval))
                        if skipped:
                            event('skipped_ticks', {'count': skipped}, name)
                        deadlines[name] += (skipped + 1) * interval
                for name, future in list(pending.items()):
                    if not future.done():
                        continue
                    del pending[name]
                    result = future.result()
                    scrape_id = str(uuid.uuid4())
                    rows = result.pop('rows', [])
                    missing = result.get('missing', [])
                    error = result.get('error')
                    target = targets[name]
                    connection.execute(
                        'UPDATE monitor_targets SET status=? WHERE run_id=? AND target_id=?',
                        ('degraded' if error or missing else 'collecting', run_id, name),
                    )
                    event('scrape_error' if error else 'scrape', {**result, 'sample_count': len(rows)}, name, scrape_id)
                    for row in rows:
                        record_id = str(uuid.uuid4())
                        connection.execute(
                            'INSERT INTO monitor_data VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                            (
                                record_id,
                                run_id,
                                target.source_type,
                                scrape_id,
                                result['start_perf'],
                                result['end_perf'],
                                result['start_utc'],
                                result['end_utc'],
                                row['family_name'],
                                row['family_type'],
                                row['sample_name'],
                                row['component'],
                                row['help_text'],
                                row['exemplar_json'],
                                row['labels_json'],
                                row['value_raw'],
                                row['value'],
                                row['validity'],
                                row['measurement_timestamp_s'],
                                row['unit'],
                            ),
                        )
                        connection.execute(
                            'INSERT INTO monitor_identity VALUES (?,?,?,?)', (run_id, 'sample', record_id, name)
                        )
                    connection.commit()
                    attempted.add(name)
                    fatal = (error and config.on_error == 'fail') or (missing and config.missing_metric == 'fail')
                    if error or missing:
                        reason = error or ('Missing metrics: ' + str(missing))
                        now_warning = time.perf_counter()
                        previous = target_errors.get(name)
                        if fatal or previous is None or previous[0] != reason or now_warning - previous[1] >= 30:
                            messages.put(
                                (
                                    'fatal' if fatal else 'warning',
                                    f'{target.node_name or name}/{target.source_type}: {reason}',
                                )
                            )
                            target_errors[name] = (reason, now_warning)
                    if fatal:
                        status = 'failed'
                        stop.set()
                    if (len(attempted) == len(sources) or time.perf_counter() >= ready_deadline) and not ready.is_set():
                        messages.put(('ready', ''))
                        ready.set()
                if time.perf_counter() >= ready_deadline and not ready.is_set():
                    messages.put(('ready', ''))
                    ready.set()
                if pending or not stop.is_set():
                    time.sleep(0.02)
    except BaseException as exc:
        status = 'failed'
        messages.put(('error', f'Collector failed: {type(exc).__name__}: {exc}'))
        event('collector_error', {'error': str(exc)})
    finally:
        connection.execute(
            "UPDATE monitor_targets SET status=? WHERE run_id=? AND status='collecting'",
            (status, run_id),
        )
        event('collection_end', {'status': status})
        connection.execute('UPDATE monitor_config SET status=? WHERE run_id=?', (status, run_id))
        connection.commit()
        connection.close()
        ready.set()

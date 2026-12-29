"""Stage lifecycle integration for the process-isolated collector."""

import asyncio
import multiprocessing
import queue
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Optional

from evalscope.utils.logger import get_logger

from .collector import collect
from .config import MonitorConfig, MonitorFailure
from .storage import export_csv, merge_database, write_manifest

logger = get_logger()


class MonitorManager:
    """Own one collector per benchmark output directory."""

    def __init__(self, config: MonitorConfig, output_dir: str) -> None:
        self.config = config
        self.directory = Path(output_dir) / 'monitoring'
        self.directory.mkdir(parents=True, exist_ok=False)
        self.run_id = str(uuid.uuid4())
        context = multiprocessing.get_context('spawn')
        self.stop_event = context.Event()
        self.ready = context.Event()
        self.messages = context.Queue()
        self.process = context.Process(
            target=collect,
            args=(config, str(self.directory), self.run_id, self.stop_event, self.ready, self.messages),
            name='evalscope-monitor',
        )
        self.timeout = (
            max(
                source.timeout_s or config.timeout_s
                for source in (target.config for target in config.targets().values())
            )
            + 5
        )
        self.startup_timeout = self.timeout + 15
        self.started = False
        self.ready_received = False
        self.error: Optional[str] = None
        self.disabled = False
        self.fatal_error: Optional[str] = None

    def _handle_error(self, error: Exception) -> None:
        self.error = f'{type(error).__name__}: {error}'
        self.disabled = True
        self.stop_event.set()
        if self.config.on_error == 'fail':
            raise MonitorFailure(self.error) from error
        logger.warning(f'Monitor disabled; benchmark continues: {self.error}')

    def check_messages(self) -> None:
        """Propagate explicit fail policies; disable collection on internal warn errors."""
        while True:
            try:
                level, message = self.messages.get_nowait()
            except queue.Empty:
                break
            if level == 'ready':
                self.ready_received = True
            elif level == 'fatal':
                self.fatal_error = message
                raise MonitorFailure(message)
            elif level == 'error':
                self._handle_error(RuntimeError(message))
            else:
                logger.warning(f'Monitor: {message}')

    async def start(self) -> None:
        """Attempt the initial scrape before measured request production starts."""
        try:
            self.process.start()
            self.started = True
            deadline = time.perf_counter() + self.startup_timeout
            while not self.ready_received and not self.disabled:
                self.check_messages()
                if self.ready_received or self.disabled:
                    break
                if not self.process.is_alive() or time.perf_counter() > deadline:
                    raise RuntimeError('Monitor collector exited or failed to become ready')
                await asyncio.sleep(0.05)
            self.check_messages()
        except MonitorFailure:
            raise
        except Exception as exc:
            self._handle_error(exc)

    async def watch(self) -> None:
        """Watch until cancellation, including when warn disables the collector."""
        while True:
            if not self.disabled:
                try:
                    self.check_messages()
                    if not self.disabled and not self.process.is_alive():
                        await asyncio.sleep(0.05)
                        self.check_messages()
                        if not self.disabled:
                            raise RuntimeError('Monitor collector exited unexpectedly')
                except MonitorFailure:
                    raise
                except Exception as exc:
                    self._handle_error(exc)
            await asyncio.sleep(0.1)

    def finish(self, result_database: Path, completed: bool) -> None:
        """Stop, export and merge after all request DB writers have closed."""
        manifest = {'run_id': self.run_id, 'status': 'completed' if completed else 'partial'}
        try:
            if self.started:
                self.stop_event.set()
                self.process.join(self.timeout)
                if self.process.is_alive():
                    self.process.terminate()
                    self.process.join(2)
                    manifest['status'] = 'partial'
                    manifest['error'] = 'Collector required forced termination'
            try:
                self.check_messages()
            except MonitorFailure as exc:
                manifest.update(status='failed', error=str(exc))
            if self.error:
                manifest.update(status='failed', error=self.error)
            database = self.directory / 'monitoring.db'
            if database.exists():
                with sqlite3.connect(database) as connection:
                    row = connection.execute(
                        'SELECT status FROM monitor_config WHERE run_id=?', (self.run_id,)
                    ).fetchone()
                    if row and row[0] != 'completed' and manifest['status'] == 'completed':
                        manifest.update(status='failed', error=f'Collector ended with status: {row[0]}')
                    if row and row[0] == 'failed':
                        manifest['status'] = 'failed'
                    connection.execute(
                        'UPDATE monitor_config SET status=? WHERE run_id=?', (manifest['status'], self.run_id)
                    )
                export_csv(database)
                if result_database.exists():
                    merge_database(database, result_database)
                    manifest['import_status'] = 'completed'
                else:
                    manifest['import_status'] = 'pending_result_database'
            else:
                manifest.update(status='failed', import_status='no_monitor_database')
        except Exception as exc:
            manifest.update(status='partial', import_status='failed', error=f'{type(exc).__name__}: {exc}')
            logger.warning(f'Monitor finalization failed; raw database retained: {exc}')
        finally:
            try:
                write_manifest(self.directory, manifest)
            except OSError as exc:
                manifest.update(status='partial', error=f'Manifest write failed: {exc}')
                logger.warning(f'Monitor manifest could not be written; raw database retained: {exc}')
            self.messages.close()
        if completed and (self.fatal_error or (self.config.on_error == 'fail' and manifest['status'] != 'completed')):
            raise MonitorFailure(f'Monitor finalization failed: {manifest.get("error", manifest["status"])}')

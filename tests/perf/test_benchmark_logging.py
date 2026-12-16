import logging
from pathlib import Path

import pytest

from evalscope.perf import main
from evalscope.perf.arguments import Arguments
from evalscope.utils.logger import ReopenFileHandler


@pytest.fixture
def args(tmp_path: Path) -> Arguments:
    return Arguments(
        model='mock', outputs_dir=str(tmp_path), no_timestamp=True, sla_auto_tune=True,
        sla_params=[{'avg_latency': '<=1s'}],
    )


@pytest.mark.parametrize('handler_cls', [logging.FileHandler, ReopenFileHandler])
@pytest.mark.parametrize('fail', [False, True])
def test_benchmark_log_ends_with_run(
    args: Arguments, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, handler_cls, fail: bool
) -> None:
    monkeypatch.setattr(main.logger, 'handlers', [])
    monkeypatch.setattr('evalscope.utils.logger.FILE_HANDLER_CLS', handler_cls)

    def tune(*_):
        main.logger.warning('inside benchmark')
        if fail:
            raise RuntimeError('tuning failed')
        return {}

    monkeypatch.setattr(main, 'run_sla_auto_tune', tune)
    if fail:
        with pytest.raises(RuntimeError, match='tuning failed'):
            main.run_perf_benchmark(args)
    else:
        assert main.run_perf_benchmark(args) == {}

    log = tmp_path / 'mock' / 'benchmark.log'
    main.logger.warning('after benchmark')
    text = log.read_text(encoding='utf-8')
    assert 'inside benchmark' in text
    assert 'after benchmark' not in text
    log.unlink()


def test_reused_log_handler_stays_open(args: Arguments, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = tmp_path / 'mock' / 'benchmark.log'
    log.parent.mkdir()
    handler = logging.FileHandler(log, encoding='utf-8')
    monkeypatch.setattr(main.logger, 'handlers', [handler])
    monkeypatch.setattr(main, 'run_sla_auto_tune', lambda *_: {})
    try:
        main.run_perf_benchmark(args)
        assert handler in main.logger.handlers
        assert handler.stream is not None
    finally:
        handler.close()

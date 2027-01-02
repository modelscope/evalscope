from collections.abc import Callable
from pathlib import Path

import pytest

from evalscope.constants import ScoreStatus
from examples.analysis.compare_thresholds import main
from tests.analysis.helpers import review


def _args(run: Path, *thresholds: str) -> list[str]:
    return [
        str(run), '--model', 'm', '--benchmark', 'demo', '--subset', 'default',
        '--metric', 'accuracy', '--thresholds', *thresholds,
    ]


def test_compare_saved_thresholds(make_run: Callable, capsys: pytest.CaptureFixture[str]) -> None:
    rows = [review(i, value) for i, value in enumerate([0.49, 0.50, 0.64, 0.80, 1, 1])]
    rows[1].sample_score.score.status = ScoreStatus.FALLBACK
    rows[2].sample_score.score.status = ScoreStatus.DEGRADED
    rows[4].sample_score.score.status = ScoreStatus.PARSE_ERROR
    rows[5].sample_score.score.value = {'other': 1}
    run = make_run(rows=rows)
    path = run / 'reviews/m/demo_default.jsonl'
    with path.open('a', encoding='utf-8') as stream:
        stream.write('bad json\n')
    original = path.read_bytes()
    (path.parent / 'demo_other.jsonl').write_bytes(original)

    main(_args(run, '0.50', '0.65', '0.49'))

    output = capsys.readouterr().out
    assert 'valid=4 unavailable=1 missing=1 invalid=0 unreadable=1' in output
    assert '0.5\t3/4\t75.00%\t-' in output
    assert '0.65\t1/4\t25.00%\t2' in output
    assert '0.49\t4/4\t100.00%\t3' in output
    assert path.read_bytes() == original


def test_boolean_accuracy(make_run: Callable, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(rows=[review(0, True), review(1, False)])

    main(_args(run, '0', '0.5', '1'))

    output = capsys.readouterr().out
    assert 'valid=2 unavailable=0 missing=0 invalid=0 unreadable=0' in output
    assert '0.0\t2/2\t100.00%\t-' in output
    assert '0.5\t1/2\t50.00%\t1' in output
    assert '1.0\t1/2\t50.00%\t0' in output


def test_no_finite_scores(make_run: Callable, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(rows=[])
    path = run / 'reviews/m/demo_default.jsonl'
    path.write_text(
        '{"index":0,"sample_score":{"score":{"value":{"accuracy":NaN}}}}\n'
        '{"index":1,"sample_score":{"score":{"value":{"accuracy":Infinity}}}}\n',
        encoding='utf-8',
    )

    main(_args(run, '0'))

    output = capsys.readouterr().out
    assert 'valid=0 unavailable=0 missing=0 invalid=2 unreadable=0' in output
    assert '0.0\t0/0\tN/A\t-' in output


@pytest.mark.parametrize('threshold', ['nan', 'inf'])
def test_nonfinite_threshold(make_run: Callable, threshold: str) -> None:
    with pytest.raises(SystemExit, match='2'):
        main(_args(make_run(), threshold))


def test_unknown_subset(make_run: Callable, capsys: pytest.CaptureFixture[str]) -> None:
    args = _args(make_run(), '0.5')
    args[args.index('default')] = 'unknown'
    with pytest.raises(SystemExit, match='2'):
        main(args)
    assert 'Expected one matching review file, found 0' in capsys.readouterr().err


def test_duplicate_review_index(make_run: Callable, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit, match='2'):
        main(_args(make_run(rows=[review(0), review(0)]), '0.5'))
    assert 'Duplicate review index' in capsys.readouterr().err


def test_repeated_samples(make_run: Callable, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(rows=[review(i, group='same', generation=i) for i in range(2)], repeats=2)
    with pytest.raises(SystemExit, match='2'):
        main(_args(run, '0.5'))
    assert 'repeats=1' in capsys.readouterr().err


def test_zero_and_tied_scores(make_run: Callable, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(rows=[review(0, 0), review(1, 0.5), review(2, 0.5)])
    main(_args(run, '0', '0.5'))
    output = capsys.readouterr().out
    assert '0.0\t3/3\t100.00%\t-' in output
    assert '0.5\t2/3\t66.67%\t1' in output

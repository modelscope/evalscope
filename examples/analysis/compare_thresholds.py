"""Compare pass rates for a higher-is-better metric in one saved review subset."""

import argparse
import math
from bisect import bisect_left

from evalscope.analysis.trace.reader import load_review_rows
from evalscope.report.diagnosis import iter_review_files


def main(argv: list[str] | None = None) -> None:
    """Read one score per sample and print changes between consecutive thresholds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir')
    parser.add_argument('--model', required=True)
    parser.add_argument('--benchmark', required=True)
    parser.add_argument('--subset', required=True)
    parser.add_argument('--metric', required=True, help='Key in sample_score.score.value')
    parser.add_argument('--thresholds', type=float, nargs='+', required=True, help='Pass when score >= threshold')
    args = parser.parse_args(argv)
    if not all(math.isfinite(t) for t in args.thresholds):
        parser.error('Thresholds must be finite')

    files = [
        f
        for f in iter_review_files(args.run_dir)
        if (f.model, f.benchmark, f.subset) == (args.model, args.benchmark, args.subset)
    ]
    if len(files) != 1:
        parser.error(f'Expected one matching review file, found {len(files)}')

    rows, unreadable = load_review_rows(files[0])
    seen = set()
    groups = set()
    values = []
    unavailable = missing = invalid = 0
    for row in rows:
        if row.index in seen:
            parser.error(f'Duplicate review index: {row.index}')
        seen.add(row.index)
        group = row.sample_score.group_id
        if group is not None:
            if group in groups:
                parser.error('Found multiple reviews for one group. Use a run with repeats=1.')
            groups.add(group)
        score = row.sample_score.score
        value = score.value.get(args.metric)
        if not score.status.is_usable:
            unavailable += 1
        elif value is None:
            missing += 1
        elif not math.isfinite(value):
            invalid += 1
        else:
            values.append(float(value) if isinstance(value, bool) else value)

    values.sort()
    valid = len(values)
    print(f'{valid=} {unavailable=} {missing=} {invalid=} {unreadable=}')
    print('threshold\tpassed\trate\tchanged')
    previous = None
    for threshold in args.thresholds:
        passed = valid - bisect_left(values, threshold)
        rate = f'{passed / valid:.2%}' if valid else 'N/A'
        changed = abs(passed - previous) if previous is not None else '-'
        print(f'{threshold}\t{passed}/{valid}\t{rate}\t{changed}')
        previous = passed


if __name__ == '__main__':
    main()

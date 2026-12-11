"""Export the released evaluation versions for the website catalog."""

import json
from pathlib import Path

from evalscope.api.registry import BENCHMARK_REGISTRY
from evalscope.benchmarks import load_all


def main() -> None:
    """Write one registry version per benchmark metadata record."""
    website = Path(__file__).resolve().parents[1]
    meta_dir = website.parent / 'evalscope' / 'benchmarks' / '_meta'
    load_all()
    versions = {file.stem: BENCHMARK_REGISTRY[file.stem].evaluation_version for file in sorted(meta_dir.glob('*.json'))}
    output = website / 'src' / 'data' / 'benchmark-versions.json'
    output.write_text(json.dumps(versions, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

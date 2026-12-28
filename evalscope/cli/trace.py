"""Command-line access to independent trace storage and recorded evaluations."""

import json
import os
from argparse import Namespace
from pathlib import Path

from evalscope.cli.base import ArgumentParserWithSubParsers, CLICommand


class TraceCMD(CLICommand):
    """Ingest files, inspect nested agents or explicitly evaluate a selection."""

    name = 'trace'

    def __init__(self, args: Namespace) -> None:
        self.args = args

    @staticmethod
    def define_args(parsers: ArgumentParserWithSubParsers) -> None:
        """Register the trace subcommands."""
        parser = parsers.add_parser('trace', help='Import, inspect and evaluate recorded agent executions.')
        parser.add_argument('--store', type=Path, default=Path(os.getenv('EVALSCOPE_TRACE_DIR') or 'outputs/traces'))
        parser.set_defaults(func=TraceCMD)
        commands = parser.add_subparsers(dest='action', required=True)
        load = commands.add_parser('import')
        load.add_argument('files', type=Path, nargs='+')
        load.add_argument('--attempt')
        commands.add_parser('list')
        commands.add_parser('show').add_argument('key')
        score = commands.add_parser('score')
        score.add_argument('keys', nargs='+')
        score.add_argument('--root', help='Agent span ID for a single selected record')
        score.add_argument('--reference')
        score.add_argument('--usage-key')
        rescore = commands.add_parser('rescore')
        rescore.add_argument('snapshot', type=Path)
        for command in (score, rescore):
            command.add_argument('--judge-config', type=Path, help='Optional JudgeConfig JSON file')

    def execute(self) -> None:
        """Use the same ingestion and evaluation functions as the HTTP service."""
        from evalscope.trace import TraceStore
        from evalscope.trace.convert import read_file
        from evalscope.trace.evaluation import Evidence, evaluate_snapshot, snapshot

        args = self.args
        store = TraceStore(args.store)
        if args.action == 'import':
            print(json.dumps(store.put(r for path in args.files for r in read_file(path, args.attempt))))
        elif args.action == 'list':
            print(json.dumps(store.records(), ensure_ascii=False, indent=2))
        elif args.action == 'show':
            print(store.read(args.key).model_dump_json(indent=2))
        else:
            if args.action == 'score':
                if len(args.keys) > 1 and (args.root or args.reference or args.usage_key):
                    raise ValueError('Use a single record with --root, --reference or --usage-key.')
                rows = []
                for key in args.keys:
                    record = store.read(key)
                    rows.append(
                        Evidence(
                            record=record,
                            version=record.version,
                            root=args.root,
                            reference=args.reference,
                            usage_record=store.read(args.usage_key) if args.usage_key else None,
                        )
                    )
                path = snapshot(rows, args.store / 'snapshots')
            else:
                path = args.snapshot
            print(f'Snapshot: {path}')
            options = {'judge': json.loads(args.judge_config.read_text())} if args.judge_config else {}
            evaluate_snapshot(path, args.store / 'reviews', **options)

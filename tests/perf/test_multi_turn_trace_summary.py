# Copyright (c) Alibaba, Inc. and its affiliates.
"""Check trace-level reporting against a real multi-turn HTTP workload."""

import asyncio
import json
import sqlite3
from contextlib import closing

import pytest
from aiohttp import web

from evalscope.perf.arguments import Arguments
from evalscope.perf.multi_turn_benchmark import run_multi_turn_benchmark


@pytest.mark.parametrize('max_turns', [None, 2])
def test_trace_summary_excludes_conversations_that_fail_before_the_final_answer(tmp_path, max_turns):
    async def run():
        sent = []

        async def complete(request):
            messages = (await request.json())['messages']
            turn = messages[-1]['content']
            sent.append(turn)
            if turn in ('error-2', 'error-first'):
                return web.json_response({'error': {'message': 'failed turn'}}, status=503)
            return web.json_response({
                'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': turn}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 10, 'completion_tokens': 1, 'total_tokens': 11},
            })

        def conversation(*turns):
            messages = []
            for turn in turns:
                messages.extend([{'role': 'user', 'content': turn}, {'role': 'assistant', 'content': 'reference'}])
            return json.dumps(messages)

        healthy = ['ok-1', 'ok-2']
        if max_turns is not None:
            healthy.append('capped')
        dataset = tmp_path / 'conversations.jsonl'
        dataset.write_text(
            '\n'.join([
                conversation('warmup'),
                conversation(*healthy),
                conversation('error-1', 'error-2', 'abandoned'),
                conversation('error-first'),
            ]),
            encoding='utf-8',
        )
        app = web.Application()
        app.router.add_post('/v1/chat/completions', complete)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            site = web.TCPSite(runner, '127.0.0.1', 0)
            await site.start()
            port = runner.addresses[0][1]
            args = Arguments(
                url=f'http://127.0.0.1:{port}/v1/chat/completions',
                model='fixture',
                dataset='custom_multi_turn',
                dataset_path=str(dataset),
                outputs_dir=str(tmp_path),
                no_test_connection=True,
                multi_turn=True,
                stream=False,
                max_turns=max_turns,
                warmup_num=1,
                number=3,
                parallel=2,
            )
            args.number, args.parallel, args.rate = 3, 2, -1.0
            summary, _, trace_summary, _ = await run_multi_turn_benchmark(args)
        finally:
            await runner.cleanup()

        assert sorted(sent) == sorted(['warmup', 'ok-1', 'ok-2', 'error-1', 'error-2', 'error-first'])
        assert (summary.total_requests, summary.succeed_requests, summary.failed_requests) == (5, 3, 2)
        with closing(sqlite3.connect(tmp_path / 'benchmark_data.db')) as db:
            assert db.execute('SELECT COUNT(*), SUM(success) FROM result').fetchone() == (5, 3)

        assert trace_summary.n_traces == 1
        saved = json.loads((tmp_path / 'trace_summary.json').read_text(encoding='utf-8'))
        assert saved == trace_summary.to_dict()
        assert 'TTFAT (s)' in {row.metric for row in trace_summary.rows}

    asyncio.run(run())

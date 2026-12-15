import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';

import { startReplayApi } from './dsh_review_replay.mjs';

test('serves frozen responses and denies unrecorded reads and writes', async (context) => {
  const directory = await mkdtemp(join(tmpdir(), 'dsh-replay-test-'));
  context.after(() => rm(directory, { recursive: true, force: true }));
  const fixture = join(directory, 'github-fixture.json');
  const route = '/repos/modelscope/evalscope/pulls/42';
  await writeFile(fixture, JSON.stringify({ [route]: { number: 42 } }));
  const api = await startReplayApi(fixture);
  context.after(api.close);

  const response = await fetch(api.url + route + '?page=1');
  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), { number: 42 });
  for (const method of ['POST', 'PATCH', 'PUT', 'DELETE']) {
    assert.equal((await fetch(api.url + route, { method })).status, 405);
  }
  assert.equal((await fetch(api.url + '/repos/other/repo/pulls/42')).status, 404);
});

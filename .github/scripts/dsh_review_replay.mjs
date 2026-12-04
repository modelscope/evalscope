import { createServer } from 'node:http';
import { readFileSync } from 'node:fs';

// Run the launcher with --replay and the usual staged review files. Add a
// github-fixture.json mapping GitHub API pathnames (without query strings) to
// frozen JSON responses. The launcher writes replay-result.json beside it.
export async function startReplayApi(fixturePath) {
  const responses = JSON.parse(readFileSync(fixturePath, 'utf8'));
  const server = createServer((request, response) => {
    const { pathname } = new URL(request.url, 'http://127.0.0.1');
    const immutable = request.method === 'GET' && Object.hasOwn(responses, pathname);
    const status = request.method !== 'GET' ? 405 : immutable ? 200 : 404;
    response.writeHead(status, { 'Content-Type': 'application/json' });
    response.end(JSON.stringify(immutable ? responses[pathname] : { message: 'Not in the replay fixture' }));
  });
  await new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', resolve);
  });
  return {
    url: `http://127.0.0.1:${server.address().port}`,
    close: () => server.close(),
  };
}

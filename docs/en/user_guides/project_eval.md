# Project Eval

`project_eval` runs an externally generated business-agent eval set. Generation and execution
are separate: the eval set is authored outside EvalScope, which never reads the project source.

## Input

Each JSONL line is one task. `question` is required; `messages` adds multi-turn user turns;
`checks` declares the end state to verify and is forwarded to the harness verbatim.

```json
{"id":"refund-001","question":"把充值款退 45 元，先预览。","messages":[{"role":"user","content":"把充值款退 45 元，先预览。"},{"role":"user","content":"确认"}],"checks":[{"id":"audit-1","type":"sqlite","dsn":"agent.db","query":"select count(*) from agent_audit_log where session_id='refund-001' and confirmed=1","expect":1}]}
```

```python
from evalscope import TaskConfig, run_task

run_task(TaskConfig(
    model='business-agent',
    eval_type='mock_llm',
    datasets=['project_eval'],
    dataset_args={'project_eval': {
        'local_path': '/path/eval_set.v1.jsonl',
        'agent_url': 'http://127.0.0.1:8080',
    }},
    # project_eval scores from the harness checks, but the framework's JUDGE_ONLY
    # scoring policy still requires a judge entry.
    judge={'strategy': 'llm', 'models': [{'model_id': 'unused', 'api_url': '...', 'api_key': '...',
                                          'eval_type': 'openai_api'}]},
))
```

## The Agent contract

EvalScope POSTs one JSON envelope per user turn to `{agent_url}/v1/eval/chat`, with the
task's `checks` and a `run_id` generated once per task and reused across its turns:

```json
{"session_id":"refund-001","run_id":"8f14e45f...","message":"把充值款退 45 元，先预览。","checks":[{"id":"audit-1","type":"sqlite"}]}
```

The harness sets up the state, runs the turn, then verifies the state **that run** produced and
echoes the same `run_id`:

```json
{"reply":"已退款 45 元","run_id":"8f14e45f...","checks":[{"check_id":"audit-1","status":"passed","evidence":{"rows":[[1]]}}]}
```

- `status` is `passed`, `failed` or `unavailable`; `unavailable` means the evidence could not be
  collected, not that the check failed.
- Results whose `run_id` or check ids do not match the call are rejected, never scored.
- For a multi-turn task only the **final** turn's checks count.
- A reply with no `checks` records them as `unavailable`. EvalScope never reads live business
  state to fill the gap, because that would let one run credit an earlier run's state.

Isolate or reset harness state by `run_id`, not only `session_id`. All user turns of one task
share its `run_id`, so key state by `run_id` without resetting on each message. EvalScope
verifies the echoed `run_id` but cannot inspect the harness's store.

## Worked task: create a new order in this run

What matters is not "did the Agent reply" but "did **this run** create an order". The harness
records the order under the `run_id` it was given and returns the check result for that state.
The three replies below are identical — only the evidence differs.

| Harness evidence | Report |
|---|---|
| `{"status":"passed","evidence":{"rows":[[1]]}}` — a new order exists | `task_pass=1.0`, counted |
| `{"status":"failed","evidence":{"rows":[[0]]}}` — no new order despite "已创建订单" | `task_pass=0.0` |
| `{"status":"unavailable","error":"state database locked"}` — cannot verify | excluded, `needs_review` |

Re-reviewing the saved run reproduces the result even after the database changes, because
`judge_definition()` reads `metadata.runtime_checks`, never live state.

## Caching

A task with no declared checks has nothing to verify, so it is excluded and marked
`needs_review`. Per-sample evidence lands in `reviews/*.jsonl`.

A saved prediction or review is reused only while `metadata.snapshot_fingerprint` — a digest of
everything execution reads (`question`, `messages`, `system`, `checks`, and the **resolved**
`agent_url`) — still matches, and a review is bound to the `run_id` that produced it. Editing a
check, a question or a version, or pointing the run at a different Agent, re-executes the task
instead of replaying stale evidence. Provenance `metadata` and `reference_answer` are excluded
from the digest, so editing them costs no run.

## Limits

- Duplicate task ids are rejected at load. `repeats` must stay at `1`: each task drives one
  stateful session keyed by its id, so repeated attempts would share state.
- Generation, task editing and rubric grading stay outside EvalScope; this release scores from
  the declared end-state checks only.
- The [evalscope-evalgen](https://github.com/frostloom/evalgen-skill) skill generates and
  validates the JSONL and can dry-run it against the Agent.

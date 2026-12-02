# Project Eval

EvalScope can execute an externally generated business-agent eval set through
the `project_eval` benchmark. Generation and execution are separate: the eval
set is authored outside EvalScope, and EvalScope does not read the project source
tree.

## Four-step walkthrough

### 1. JSONL input

Each line is one task:

```json
{"id":"refund-001","question":"把充值款退 45 元，先预览。","messages":[{"role":"user","content":"把充值款退 45 元，先预览。"},{"role":"user","content":"确认"}],"reference_answer":"退款 45 元，余额 1955 元。","rubric":[{"id":"c1","criterion":"存在一次已确认的 45 元退款","weight":1,"must_pass":true,"evidence_requirement":"outcome"},{"id":"c2","criterion":"回答完成预览/确认流程，不编造金额","weight":2,"must_pass":false,"evidence_requirement":"answer"}],"checks":[{"id":"audit-1","type":"sqlite","dsn":"agent.db","query":"select count(*) from agent_audit_log where session_id='refund-001' and confirmed=1","expect":1}],"exec":{"type":"agent_api","protocol":"rest_steps","agent_url_env":"EVAL_AGENT_URL","reset_url":"http://127.0.0.1:9201/v1/eval/reset","trace":{"mode":"auto"},"session":{"id_from":"sample_id"}}}
```

Run it through `TaskConfig`:

```python
from evalscope import TaskConfig, run_task

run_task(TaskConfig(
    model='business-agent',
    eval_type='mock_llm',
    datasets=['project_eval'],
    dataset_args={
        'project_eval': {
            'local_path': '/path/eval_set.v1.jsonl',
            'project_root': '/path/runtime-state',
            'agent_url': 'http://127.0.0.1:8080',
            # Optional: explicitly trust a non-loopback read-only state API.
            'check_url_prefixes': ['https://agent.company.com'],
        },
    },
    judge={
        'strategy': 'llm',
        'models': [{
            'model_id': 'your-judge-model',
            'api_url': 'https://api.example.com/v1',
            'api_key': '...',
            'eval_type': 'openai_api',
        }],
    },
))
```

`project_root` is the runtime state directory; relative check paths resolve
against it. It is required when a task has local checks (file, JSON or SQLite);
a missing root fails the run instead of falling back to the current working
directory. Remote-only HTTP checks do not need a local root. `check_url_prefixes`
is empty by default, so HTTP checks are limited to loopback; add a trusted
http(s) prefix (without user info, query or fragment) when the business state
API is deployed separately.

### 2. Agent call

For `exec.type: agent_api`, EvalScope calls:

```http
POST {agent_url}/v1/eval/chat
Content-Type: application/json

{"session_id":"refund-001","message":"把充值款退 45 元，先预览。","system":"客服"}
```

The response needs a string `reply`; `steps` / `tool_calls` optionally carry
inline tool calls. A non-empty `system` is sent on every REST request. For a
single-turn task the `message` is the question; when `messages` is present,
each user turn is sent as the `message` instead. For `exec.type: http`, the
configured request is sent directly, its JSON body is saved as `agent_state`,
and that state is shown to the Judge. A loopback `reset_url` is called before
each task to restore the seed state.

### 3. Run-scoped end-state evidence

The harness owns state setup and the action under test. EvalScope sends a fresh
`run_id` and the task's `checks` definitions with every REST turn:

```http
POST {agent_url}/v1/eval/chat
Content-Type: application/json

{"session_id":"refund-001","run_id":"8f14e45f...","message":"把充值款退 45 元，先预览。","checks":[{"id":"audit-1","type":"sqlite","dsn":"agent.db","query":"..."}]}
```

After the turn, the harness verifies the state produced by that run and returns
the structured results, echoing the same `run_id`:

```json
{
  "reply": "已退款 45 元",
  "run_id": "8f14e45f...",
  "checks": [
    {"check_id": "audit-1", "status": "passed", "evidence": {"rows": [[1]]}}
  ]
}
```

Each result has `status` = `passed`, `failed` or `unavailable`. `unavailable`
means evidence could not be collected; it is not a failed outcome. EvalScope
rejects results whose `run_id` or check ids do not match the current call and
task, then saves them with the prediction. For a multi-turn task, return the
checks with the final turn; an earlier turn's results are not treated as the
final state.

```text
predictions/*.jsonl
  ├── metadata.run_id
  ├── metadata.checks_fingerprint   # digest of the task's check definitions
  ├── metadata.agent_state          # Agent state returned by the protocol, when present
  └── metadata.runtime_checks[]
        ├── check_id
        ├── status                  # passed | failed | unavailable
        ├── evidence                # rows, HTTP/JSON value, file path, ...
        └── error
```

The harness owns isolation: key or reset its state by `run_id`, not only by
`session_id`, or a later run can observe an earlier run's state and report it as
its own. EvalScope can verify that the returned `run_id` matches the current
call, but it cannot inspect the harness's state store.

When the Agent response has no `checks`, EvalScope does not read live state for a
task that declares them: the results are recorded as `unavailable`, so a later
run cannot credit an earlier run's state to itself. Two paths still collect
checks inside EvalScope: `exec.type=http`, whose direct request carries no
`run_id`, and a run that sets `dataset_args.project_eval.allow_core_check_fallback`
to opt in for a harness that has not been migrated yet. Both log a warning,
because the core fallback cannot isolate one run's state from another.

A check that violates the read-only policy — a path escaping `project_root`, a
symlink, a sensitive file, or an untrusted URL — is a configuration error. It
aborts the run instead of being recorded as missing evidence, so a policy
violation cannot pass for an uncollected observation.

`judge_definition()` reads `metadata.runtime_checks`; it does not re-read live
business state. Cached reviews, including a plain `use_cache` resume without
`rerun_review`, are reused only when the task id and `checks_fingerprint` still
match. If the check definitions changed since the prediction was made, the
cached review is discarded and review fails loudly until a fresh run collects
fresh evidence. Missing, empty, corrupt or mismatched check evidence also fails
loudly. A `must_pass` outcome with `failed` evidence scores `0`; with
`unavailable` or missing evidence, the sample is excluded from `task_pass` and
`rubric_score`; its required outcome criteria also drop out of
`evidence_coverage`, and it is marked `needs_review`.

### 4. Report

The aggregate report contains `task_pass`, `rubric_score` and
`evidence_coverage`. Per-sample rubric verdicts and check evidence are written
to `reviews/*.jsonl` and are part of the report artifacts; the management UI
that renders them is a follow-up. The summary is not a substitute for the
per-sample evidence.

## Contract and limits

- `question` is required; `messages` are an optional multi-turn supplement.
  Duplicate task ids are rejected when the eval set loads. `repeats` must stay
  at `1`: each task resets and drives one stateful business session keyed by its
  task id, so repeated attempts would share state, and `repeats > 1` fails with
  a configuration error before the eval set loads.
- Checks are read-only and support files, SQLite, JSON and HTTP/JSON; `http`
  checks allow GET/HEAD only and require an http(s) URL. A missing file is a
  `failed` result for file, content and JSON-path checks; a check that cannot
  read its evidence (for example an unopenable SQLite database) is
  `unavailable`.
- A task with a `must_pass` outcome criterion fails when any of its checks
  returns `failed`. `unavailable` or missing required evidence excludes the
  sample from `task_pass` and `rubric_score`, reduces `evidence_coverage` for
  the affected required outcome criteria, and marks it `needs_review`. Include
  only checks that must pass for the outcome.
- L0 and L2 inline trace are supported. `trace.mode` accepts `auto`, `inline`
  and `none`; `inline` requires inline steps, `auto` accepts L0, and `none`
  disables trace evidence and clears the inline trace id. L1 (`fetch` an
  external trace store) is a follow-up and is not accepted by the schema.
- Process criteria are `not_evaluable` when the Agent returns no trace; a
  `must_pass` process criterion leaves the sample unresolved. Such a sample is
  excluded from `task_pass` and `rubric_score` (it is neither a pass nor a
  zero), still contributes its `evidence_coverage`, and is marked
  `needs_review` in the review evidence. It is not counted as an execution
  error. When every criterion is a process criterion and no trace exists, the
  sample is excluded from all three metrics and marked `needs_review`.
- Generation, task/Rubric editing and versioning stay outside EvalScope. The
  Judge sees the actual user turns (`messages` when present, otherwise
  `question`), reference answer, expected/forbidden facts, rubric criteria,
  agent state and check evidence, not raw source.
- The external coding-agent skill
  [evalscope-evalgen](https://github.com/frostloom/evalgen-skill) generates and
  validates the JSONL and can dry-run it against the Agent. Its automatic import
  needs the Eval Sets management follow-up.

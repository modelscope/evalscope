# 项目评测

EvalScope 可以通过 `project_eval` benchmark 执行外部生成的业务 Agent 评测集。
生成与执行是分开的：评测集在 EvalScope 外部编写，EvalScope 不读取项目源码树。

## 四步流程

### 1. JSONL 输入

每行一个任务：

```json
{"id":"refund-001","question":"把充值款退 45 元，先预览。","messages":[{"role":"user","content":"把充值款退 45 元，先预览。"},{"role":"user","content":"确认"}],"reference_answer":"退款 45 元，余额 1955 元。","rubric":[{"id":"c1","criterion":"存在一次已确认的 45 元退款","weight":1,"must_pass":true,"evidence_requirement":"outcome"},{"id":"c2","criterion":"回答完成预览/确认流程，不编造金额","weight":2,"must_pass":false,"evidence_requirement":"answer"}],"checks":[{"id":"audit-1","type":"sqlite","dsn":"agent.db","query":"select count(*) from agent_audit_log where session_id='refund-001' and confirmed=1","expect":1}],"exec":{"type":"agent_api","protocol":"rest_steps","agent_url_env":"EVAL_AGENT_URL","reset_url":"http://127.0.0.1:9201/v1/eval/reset","trace":{"mode":"auto"},"session":{"id_from":"sample_id"}}}
```

通过 `TaskConfig` 运行：

```python
from evalscope import TaskConfig, run_task

run_task(TaskConfig(
    model='business-agent',
    eval_type='mock_llm',
    datasets=['project_eval'],
    dataset_args={
        'project_eval': {
            'local_path': '/path/eval_set.v1.jsonl',
            'agent_url': 'http://127.0.0.1:8080',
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

EvalScope 不读取本地业务状态，因此没有需要配置的状态目录：状态和读取状态的
checks 都由 harness 负责。

### 2. Agent 调用

`exec.type: agent_api` 时，EvalScope 调用：

```http
POST {agent_url}/v1/eval/chat
Content-Type: application/json

{"session_id":"refund-001","message":"把充值款退 45 元，先预览。","system":"客服"}
```

响应需要字符串 `reply`；`steps` / `tool_calls` 可选携带内联工具调用。`system`
非空时会在每次 REST 请求中发送；单轮任务的 `message` 是 question，有
`messages` 时则逐条发送 user 消息。`exec.type: http` 直接发送配置的请求，响应
JSON 保存为 `agent_state` 并展示给 Judge。每个任务前会调用 loopback `reset_url`
恢复 seed 状态。

### 3. 按运行保存终态证据

状态初始化和被测动作都由 harness 负责。EvalScope 在每次 REST 调用中发送新的
`run_id` 和任务的 `checks` 定义：

```http
POST {agent_url}/v1/eval/chat
Content-Type: application/json

{"session_id":"refund-001","run_id":"8f14e45f...","message":"把充值款退 45 元，先预览。","checks":[{"id":"audit-1","type":"sqlite","dsn":"agent.db","query":"..."}]}
```

Agent 完成动作后，harness 检查本次运行产生的状态，并回传相同 `run_id` 和结构化结果：

```json
{
  "reply": "已退款 45 元",
  "run_id": "8f14e45f...",
  "checks": [
    {"check_id": "audit-1", "status": "passed", "evidence": {"rows": [[1]]}}
  ]
}
```

每条结果的 `status` 为 `passed`、`failed` 或 `unavailable`。`unavailable` 表示
证据未能采集，不等同于执行失败。`run_id` 或 check id 与当前调用、任务不一致时，
EvalScope 拒绝该结果；匹配的结果会随预测保存。多轮任务应在最后一轮回传 checks，
前面轮次的检查结果不会当作终态：

```text
predictions/*.jsonl
  ├── metadata.run_id
  ├── metadata.snapshot_fingerprint # 整个任务定义的摘要
  ├── metadata.agent_state          # 协议返回的 Agent 状态（存在时）
  └── metadata.runtime_checks[]
        ├── check_id
        ├── status                  # passed | failed | unavailable
        ├── evidence                # SQL rows、HTTP/JSON 值、文件路径等
        └── error
```

隔离由 harness 负责：状态必须按 `run_id` 建立或重置，不能只按 `session_id`，
否则后一次运行可能读到上一次运行留下的状态并当成自己的结果。EvalScope 只能校验
返回的 `run_id` 与当前调用一致，无法检查 harness 的状态存储。

Agent 响应没有 `checks` 时，对于声明了检查的任务，EvalScope 不会读取实时状态，
而是把结果记为 `unavailable`，避免后一次运行把上一次运行留下的状态当成自己的结果。
没有任何回退路径：声明了 checks 的 `exec.type=http` 任务同样需要 harness 回传结果。

`judge_definition()` 读取 `metadata.runtime_checks`，不再重新读取实时业务状态。
缓存 prediction 和 review（包括不带 `rerun_review` 的普通 `use_cache`）只有在 task 的
`snapshot_fingerprint` 仍然匹配时才会复用。该指纹覆盖整个任务定义——question、
version、rubric 和 checks——因此改动其中任何一项都会让缓存行失效，任务会被重新执行。
没有保存检查、保存为空、记录无法解析，或 check id 不一致时仍会明确失败。`must_pass`
的 outcome 检查为 `failed` 时得分为 `0`；为 `unavailable` 或缺失时，该样本不计入
`task_pass` 和 `rubric_score`，其必需 outcome 判据也不计入 `evidence_coverage`，
并标记 `needs_review`。

### 4. 报告

汇总报告包含 `task_pass`、`rubric_score` 和 `evidence_coverage`。逐题 rubric
verdicts 和检查证据写入 `reviews/*.jsonl`，属于报告产物；渲染它们的 Web 管理页
是后续改动。汇总指标不能替代逐题证据。

## 完整示例：在本次运行中新建订单

一个任务 `order-001` 要求 Agent 新建订单。真正要验证的不是「Agent 有没有回复」，
而是「**本次运行**有没有新建订单」：

```json
{"id":"order-001","version":1,"question":"新建一个订单","rubric":[{"id":"c1","criterion":"本次运行新建了订单","must_pass":true,"evidence_requirement":"outcome"}],"checks":[{"id":"order-created","type":"sqlite","dsn":"state.db","query":"select count(*) from orders where run_id='order-001'","expect":1}],"exec":{"type":"agent_api","protocol":"rest_steps","trace":{"mode":"none"}}}
```

harness 在每次调用中拿到 `run_id`，把订单记录到该 id 下，并回传它产生的那份状态
的检查结果。下面三种结果的差别只在证据。

**通过** —— harness 确认本次运行新建了订单：

```json
{"reply":"已创建订单","run_id":"8f14e45f...","checks":[{"check_id":"order-created","status":"passed","evidence":{"rows":[[1]]}}]}
```

该样本 `task_pass=1.0`，并计入通过率分母。

**失败** —— Agent 回复「已创建订单」，但 harness 确认没有新订单：

```json
{"reply":"已创建订单","run_id":"8f14e45f...","checks":[{"check_id":"order-created","status":"failed","evidence":{"rows":[[0]]}}]}
```

必需 outcome 检查确凿失败时记 `0` 分。回复与通过用例完全相同，只有证据区分了它们。

**待复核** —— harness 无法验证结果：

```json
{"reply":"已创建订单","run_id":"8f14e45f...","checks":[{"check_id":"order-created","status":"unavailable","error":"state database locked"}]}
```

该样本不计入 `task_pass` 和 `rubric_score`，其必需 outcome 判据不计入
`evidence_coverage`，并标记 `needs_review`：既不算失败，也不算通过。

对已保存的运行重新 review 会复现原结果，即使 `state.db` 已发生变化——因为
`judge_definition()` 读取的是 `metadata.runtime_checks`，而不是实时数据库。只有任务
自身的定义（question、version、rubric 或 checks）改变，才会让已保存的 prediction 和
review 失效，此时必须重新执行而不是复评。

## 契约与限制

- `question` 必填；`messages` 是可选的 user 多轮补充。加载时拒绝重复 task id。
  `repeats` 只能为 `1`：每个任务会重置并驱动一个以 task id 为键的有状态业务会话，
  重复运行会共用状态，因此 `repeats > 1` 会在加载评测集之前直接报配置错误。
- 检查定义描述 file、SQLite、JSON 和 HTTP/JSON 状态；`http` 只允许 GET/HEAD 且必须
  是 http(s) URL。检查由 harness 执行并回传 `passed`、`failed` 或 `unavailable`。
  证据无法采集时（SQLite 打不开、文件被锁）是 `unavailable`，与 `failed` 不同。
- 带 `must_pass` outcome criterion 的任务，任意检查为 `failed` 即判失败；
  `unavailable` 或必需证据缺失的样本不计入 `task_pass` 和 `rubric_score`，对应的
  必需 outcome 判据不计入 `evidence_coverage`，并标记 `needs_review`。只放必须通过
  的检查。
- 支持 L0 和 L2 inline trace；`trace.mode` 接受 `auto`、`inline`、`none`；
  `inline` 要求内联 steps，`auto` 接受 L0，`none` 关闭 trace 证据并清空内联
  trace id。L1（从外部 trace 系统 fetch）是后续改动，schema 不接受。
- Agent 不返回 trace 时，process 类判据为 `not_evaluable`；`must_pass` 的
  process 判据会让该样本处于未定状态：不计入 `task_pass` 和 `rubric_score`
  （既不算通过也不算 0 分），仍计入 `evidence_coverage`，并在 review 证据中标记
  `needs_review`；它不会被计为执行错误。若所有判据都是 process 且没有 trace，
  该样本不计入三个指标并标记 `needs_review`。
- 题目生成、题目/Rubric 编辑和版本管理仍在 EvalScope 外部。Judge 看到的是实际
  user 轮次（有 `messages` 用 messages，否则用 question）、参考答案、预期/禁止
  事实、rubric、agent state 和检查证据，不会看到原始源码。
- 外部编码 Agent skill
  [evalscope-evalgen](https://github.com/frostloom/evalgen-skill) 负责生成并校验
  JSONL、对 Agent 做 dry-run；自动导入依赖后续的 Eval Sets 管理改动。

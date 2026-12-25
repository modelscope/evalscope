# Project Eval

`project_eval` 执行外部生成的业务 Agent 评测集。生成与执行分离：评测集在 EvalScope 之外编写，
EvalScope 不读取项目源码。

## 输入

每行 JSONL 是一个任务。`question` 必填；`messages` 补充多轮 user 输入；`checks` 声明要验证的
终态，会被原样转发给 harness。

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
    # project_eval 由 harness 的检查结果打分，但框架的 JUDGE_ONLY 评分策略仍要求配置 judge。
    judge={'strategy': 'llm', 'models': [{'model_id': 'unused', 'api_url': '...', 'api_key': '...',
                                          'eval_type': 'openai_api'}]},
))
```

## Agent 契约

EvalScope 对每个 user 轮次向 `{agent_url}/v1/eval/chat` POST 一个 JSON 信封，带上任务的 `checks`，
以及每个任务生成一次、在该任务各轮次间复用的 `run_id`：

```json
{"session_id":"refund-001","run_id":"8f14e45f...","message":"把充值款退 45 元，先预览。","system":"客服","checks":[{"id":"audit-1","type":"sqlite"}]}
```

harness 准备状态、执行本轮，然后校验**本次运行**产生的状态，并回传相同的 `run_id`：

```json
{"reply":"已退款 45 元","run_id":"8f14e45f...","checks":[{"check_id":"audit-1","status":"passed","evidence":{"rows":[[1]]}}]}
```

- `status` 为 `passed`、`failed` 或 `unavailable`。`unavailable` 表示证据无法采集，不等于确凿失败。
- `run_id` 或检查 id 与本次调用不匹配的结果会被拒绝，绝不参与打分。
- 多轮任务只认**最后一轮**的检查结果；更早的轮次描述的是中间状态。
- 回复中没有 `checks` 时记为 `unavailable`。EvalScope 不会去读实时业务状态来补，否则一次运行
  可能把上一次运行的状态算成自己的。

harness 必须按 `run_id`（而不只是 `session_id`）隔离或重置状态，否则后一次运行会看到前一次
运行的状态并当作自己的上报。同一任务的所有轮次共用同一个 `run_id`，harness 应按 `run_id`
保持会话、只在新的 `run_id` 到来时重置状态。EvalScope 只校验回传的 `run_id`，无法检查
harness 的状态存储。

## 缓存

没有声明任何检查的任务无从验证，会被排除并标记 `needs_review`。逐题证据写入
`reviews/*.jsonl`。

已保存的 prediction 或 review 只有在 `metadata.snapshot_fingerprint` 仍与当前运行一致时才会
复用，该指纹覆盖执行会读取的所有字段（`question`、`messages`、`system`、`checks`，以及**解析后
的** `agent_url`）；review 还绑定到产生它的 `run_id`。因此改动检查、问题、版本，或把运行指向
另一个 Agent，都会重新执行任务而不是复用过时证据。`metadata` 和 `reference_answer` 不参与
指纹，修改它们不会触发重跑。

## 完整任务：在本次运行中新建订单

真正要验证的不是「Agent 有没有回复」，而是「**本次运行**有没有新建订单」。harness 按收到的
`run_id` 记录订单，并回传该状态的检查结果。下面三条回复完全相同，差别只在证据。

| harness 证据 | 报告结果 |
|---|---|
| `{"status":"passed","evidence":{"rows":[[1]]}}` —— 新建了订单 | `task_pass=1.0`，计入分母 |
| `{"status":"failed","evidence":{"rows":[[0]]}}` —— 回复「已创建订单」但没有新订单 | `task_pass=0.0` |
| `{"status":"unavailable","error":"state database locked"}` —— 无法验证 | 排除，`needs_review` |

对已保存的运行重新 review 会复现该结果，即使数据库已变化，因为 `judge_definition()` 只读
`metadata.runtime_checks`，从不读实时状态。

## 限制

- 加载时拒绝重复 task id。`repeats` 只能为 `1`：每个任务驱动一个以 id 为键的有状态会话，
  重复运行会共用状态。
- 生成、任务编辑和 rubric 评分都在 EvalScope 之外；本版本只依据声明的终态检查打分。
- [evalscope-evalgen](https://github.com/frostloom/evalgen-skill) skill 负责生成并校验 JSONL，
  并可对 Agent 做 dry-run。

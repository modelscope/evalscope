# Run an agent in Docker or E2B

Use `agent_config` to pick the agent and `sandbox` to choose where it works. Start with one Terminal-Bench task to check the environment, model connection and score.

## Run one task in E2B

```bash
pip install 'evalscope[sandbox,terminal_bench]' 'harbor[e2b]>=0.31.0,<1'
```

Set `E2B_API_KEY` and your Model Studio key (`DASHSCOPE_API_KEY`) where you run EvalScope. You can leave Docker, Node.js and Codex off your machine. With a direct connection, programs in the sandbox can read the model key. Use a key with a spending limit.

```python
import os

from evalscope import TaskConfig, run_task

config = TaskConfig(
    model='qwen3.8-flash',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    datasets=['terminal_bench_v2'],
    dataset_args={'terminal_bench_v2': {'extra_params': {'task_names': ['fix-git']}}},
    agent_config='codex',
    sandbox='e2b',
    limit=1,
)
run_task(config)
```

Open [Samples in the report](index.md#trace-visualization) to inspect tool calls and the last reply. For `fix-git`, `acc=1` means the official tests passed. One task checks the setup, not overall performance.

## Switch environments or agents

- **Local Docker**. Start Docker and change `sandbox` to `'docker'`. You can omit the E2B key.
- **Another agent**. Change only `agent_config`. To set a timeout, expand `'dsh'` to `{'framework': 'dsh', 'timeout': 600}`. The timeout in seconds covers CLI execution only. Installation and verification have separate limits.
- **Command line**. The equivalent flags are `--agent-config codex --sandbox e2b`.

| `agent_config` | Model API for direct access | Where it works |
|---|---|---|
| `'codex'` | Responses | Benchmarks that support external CLIs |
| `'claude-code'` | Anthropic Messages | Same as above |
| `'dsh'` (DeepSeek Harness) | Chat Completions | Same as above |
| `'terminus-2'` | EvalScope calls the model | Harbor tasks only. Commands run in the sandbox |

Keep the Model Studio URL above and omit `eval_type`. For other gateways, check that the selected model supports the required API. The sandbox needs access to the model and package sources. To save setup time, [preinstall the CLI](bridge.md#pre-built-docker-images). Harbor prepares the Terminal-Bench environment and runs the official tests. Preserve the task image and dependencies.

## Switch benchmarks

Replace `datasets` and remove `dataset_args` from the example. Omit `agent_config` to keep the benchmark’s own workflow.

| Goal | What to change |
|---|---|
| Solve text questions with a CLI | `datasets=['gsm8k']`. No judge required |
| Evaluate a search agent | `datasets=['deepsearchqa']` requires a judge. If the endpoint supports Chat Completions, `judge='same'` reuses the model connection. Judge calls incur separate charges |
| Let a CLI read GAIA attachments | Use `datasets=['gaia']` with Docker. The CLI uses its own tools and does not inherit benchmark tools |
| Evaluate deliverables with JobBench | Set `datasets=['job_bench']`, use `sandbox='docker'` and configure a judge. Reference files are read-only. The agent writes deliverables to `jobbench_output/`. JobBench requires directory mounts and does not yet support E2B. |
| Run specialized interactions such as Multi-IF or MCP Atlas | Omit the external CLI and keep the benchmark workflow |

## Choose Direct or Bridge

EvalScope prefers a direct connection. Direct reads visible replies and tool results from CLI logs, which may omit individual model requests. Use [Bridge](bridge.md) to inspect requests or connect to a Chat Completions-only backend. Both appear in Agent Trace under Samples. A failed request never triggers an automatic retry through the other route.

Existing scripts still work. See the [parameter reference](../../get_started/parameters.md) for legacy defaults, private E2B endpoints and images. You can also [import and score existing traces](../../advanced_guides/custom_dataset/recorded_agent.md).

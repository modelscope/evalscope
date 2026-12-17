# External Agent Bridge Mode

Use Agent Bridge to compare different agent CLIs with one model, or different models with the same CLI. EvalScope forwards CLI requests to an OpenAI Chat Completions compatible service and records the conversation.

> To wrap GSM8K / AIME and other regular benchmarks in the model's own multi-turn tool-use loop, see [Native AgentLoop Mode](native.md).

## When to use

- **Benchmark an off-the-shelf agent CLI on a specific dataset.**
  e.g. Claude Code's code-fix score on SWE-bench Pro, Codex's tool-use ability on GAIA.

- **Compare the same agent CLI across different backend models.**
  e.g. point claude-code at qwen3-max, deepseek-v3, your own fine-tuned model on the same task set to see which backend best supports agentic workloads.

- **Your backend only speaks OpenAI Chat Completions, but you still want to drive claude-code / codex.**
  The bridge transparently translates Anthropic Messages / OpenAI Responses into Chat Completions on the way out — the backend never needs to support those protocols natively.

## Quick start

Start with one GSM8K question to check that the bridge returns a response and records a trace. The first run downloads the dataset. The built-in mock CLI and model require no external CLI installation or paid model calls.

```python
from evalscope import TaskConfig, run_task
from evalscope.agent.external import ExternalAgentConfig

run_task(TaskConfig(
    model='mock_llm',
    eval_type='mock_llm',
    datasets=['gsm8k'],
    limit=1,
    agent_config=ExternalAgentConfig(framework='mock', environment='local'),
))
```

Inspect the mock reply under `outputs/<timestamp>/predictions/` or [replay the trace](index.md#trace-visualization) to check the request and response. The mock score carries no information about model quality.

```{warning}
Choose an environment before switching to Claude Code. In `local` mode the CLI runs directly on your machine with access to local files. If the CLI is missing, the runner attempts to install Node.js and a global npm package by default. Claude Code also skips tool permission prompts by default. Use the [pre-built Docker image](#bridge-images) below and set `kwargs={'auto_install': False}` to disable automatic installation. The separate `skip_permissions` option controls permission prompts.
```

## Supported agent CLIs

| Name | CLI | Protocol | Notes |
|------|-----|----------|-------|
| `claude-code` | Anthropic [Claude Code](https://github.com/anthropics/claude-code) (`claude --print`) | Anthropic Messages | Recommended default |
| `codex` | OpenAI [Codex](https://github.com/openai/codex) (`codex exec`) | OpenAI Responses | Requires codex ≥ v0.133 |
| `opencode` | [OpenCode](https://github.com/opencode-ai/opencode) (`opencode run`) | OpenAI Responses | Auto-registers model config |
| `gemini-cli` | Google [Gemini CLI](https://github.com/google-gemini/gemini-cli) (`gemini`) | Gemini generateContent | Headless non-interactive mode |
| `hermes` | Nous Research [Hermes Agent](https://github.com/NousResearch/hermes-agent) (`hermes chat`) | OpenAI Chat Completions | Via custom provider config |
| `deepseek-harness` | [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) (`dsh --profile headless`) | OpenAI Chat Completions | Isolated custom provider; pinned version |
| `mock` | bundled Python script | Anthropic Messages | Smoke-test runner; no external dependency |

Want to plug in aider, continue, or another CLI? See [Advanced: custom runners](#custom-runner).

## Common configuration

Most-used `ExternalAgentConfig` fields:

| Field | Description | Recommended |
|-------|-------------|-------------|
| `framework` | Which CLI to drive | `claude-code` / `codex` / `opencode` / `gemini-cli` / `hermes` / `deepseek-harness` |
| `environment` | Where to run | `local` (dev) / `docker` (production) |
| `environment_extra` | Environment constructor options | Docker image, timeout, mounts, and other environment-specific settings |
| `timeout` | Per-sample wall-clock budget in seconds | 120 for math, 1800+ for code fixes |
| `skills_dir` | Optional host Agent Skills directory | EvalScope makes the skills available before launching the runner |
| `kwargs` | Kwargs forwarded to the CLI, see below | `{}` |

Most-tweaked `kwargs` keys (largely shared between claude-code and codex; full list in [source](https://github.com/modelscope/evalscope/tree/main/evalscope/agent/external/runners)):

| Key | Applies to | Default | When to change |
|-----|-----------|---------|----------------|
| `allowed_tools` | claude-code | CLI default | Empty string `''` disables every tool (good for math / single-turn tasks) |
| `auto_install` | both | `True` | Set `False` when the CLI is already baked into the image |
| `install_timeout_s` | both | 300 (claude-code) / 600 (codex) | Bump on slow networks / cold-start timeouts |
| `home_override` | both | tempdir | Set to a path when you need to reuse the host's CLI configuration |

For the real-model examples below, install `pip install -U 'evalscope[sandbox]'`, start Docker and set `DASHSCOPE_API_KEY` for DashScope. Model calls may incur charges.

## Agent Skills

Set `ExternalAgentConfig.skills_dir` to a host directory whose child folders contain `SKILL.md` files. EvalScope makes
those skills available to the wrapped runner before it starts, and adds a short prompt hint when
`skill_prompt_nudge=True`.

## Example: Claude Code on SWE-bench Pro

Let Claude Code autonomously fix code inside a container; when the sample finishes EvalScope automatically takes `git diff` from the working tree as the final patch.

```python
import os

from evalscope import TaskConfig, run_task
from evalscope.agent.external import ExternalAgentConfig

task_config = TaskConfig(
    model='qwen3.8-flash',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    eval_type='openai_api',
    datasets=['swe_bench_pro'],
    limit=1,
    agent_config=ExternalAgentConfig(
        framework='claude-code',
        timeout=1800.0,
    ),
)
run_task(task_config)
```

`swe_bench_pro` ships its own per-sample Docker environment, so leaving `environment` empty is fine.

## Prerequisites

- **`local` environment**: the built-in `mock` needs only the main package. Check dependencies, permissions and installation settings before using a real CLI.
- **`docker` environment**: Docker installed and running locally; see [Sandbox Environment](../sandbox.md).
- **claude-code / codex / opencode CLIs**: on first run EvalScope auto-installs Node.js + the matching npm package inside the sandbox. **Only Debian/Ubuntu-based images are supported.**
- **gemini-cli**: requires Node.js; use the pre-built image `evalscope-gemini-cli:latest`.
- **hermes**: requires Python 3.11 + uv; use the pre-built image `evalscope-hermes:latest`.
- **deepseek-harness**: requires Node.js 22.19+ or 24+ and runs `dsh --profile headless`; use the pinned image `evalscope-deepseek-harness:0.1.5-rc.2`.

```{tip}
Cold starts download Node and the npm package and can take several minutes. For production, bake the CLI into the image and set `kwargs={'auto_install': False}`, or mount a persistent npm cache volume for Docker.
```

(bridge-images)=
## Pre-built Docker images

EvalScope ships a Dockerfile for each agent CLI under `evalscope/agent/external/dockerfiles/`. Pre-built images skip the runtime installation step and significantly reduce cold-start time.

### Building images

Run from the project root (Docker must be installed):

```bash
# Claude Code
docker build -f evalscope/agent/external/dockerfiles/Dockerfile.claude-code \
             -t evalscope-claude-code:latest .

# Codex
docker build -f evalscope/agent/external/dockerfiles/Dockerfile.codex \
             -t evalscope-codex:latest .

# OpenCode
docker build -f evalscope/agent/external/dockerfiles/Dockerfile.opencode \
             -t evalscope-opencode:latest .

# Gemini CLI
docker build -f evalscope/agent/external/dockerfiles/Dockerfile.gemini-cli \
             -t evalscope-gemini-cli:latest .

# Hermes Agent (clone the source first)
git clone https://github.com/NousResearch/hermes-agent.git \
    evalscope/agent/external/dockerfiles/hermes-agent-src
docker build -f evalscope/agent/external/dockerfiles/Dockerfile.hermes \
             -t evalscope-hermes:latest .

# DeepSeek Harness
# Re-run the local E2E test before upgrading the pinned version.
docker build -f evalscope/agent/external/dockerfiles/Dockerfile.deepseek-harness \
             -t evalscope-deepseek-harness:0.1.5-rc.2 .
```

### Using images

Set `environment='docker'` in `ExternalAgentConfig` and put constructor options under `environment_extra`:

```python
import os

from evalscope import TaskConfig, run_task
from evalscope.agent.external import ExternalAgentConfig

task_config = TaskConfig(
    model='qwen3.8-flash',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    eval_type='openai_api',
    datasets=['gsm8k'],
    limit=1,
    agent_config=ExternalAgentConfig(
        framework='claude-code',
        environment='docker',
        environment_extra={
            'sandbox_config': {
                'image': 'evalscope-claude-code:latest',
                'network_enabled': True,
            },
        },
        kwargs={
            'auto_install': False,  # CLI is pre-installed, skip setup
        },
    ),
)
run_task(task_config)
```

For other CLIs, just swap `framework` and `image`:

| framework | Recommended image |
|-----------|-------------------|
| `claude-code` | `evalscope-claude-code:latest` |
| `codex` | `evalscope-codex:latest` |
| `opencode` | `evalscope-opencode:latest` |
| `gemini-cli` | `evalscope-gemini-cli:latest` |
| `hermes` | `evalscope-hermes:latest` |
| `deepseek-harness` | `evalscope-deepseek-harness:0.1.5-rc.2` |

### DeepSeek Harness example

```python
from evalscope.agent.external import ExternalAgentConfig

agent_config = ExternalAgentConfig(
    framework='deepseek-harness',
    environment='docker',
    environment_extra={
        'sandbox_config': {
            'image': 'evalscope-deepseek-harness:0.1.5-rc.2',
            'network_enabled': True,
        },
    },
    kwargs={
        'model_name': 'qwen3.8-flash',
        'auto_install': False,
        'permission_mode': 'danger-full-access',
    },
)
```

The runner creates an isolated `DSH_HOME` with an `evalscope-bridge` provider and injects the bridge's short-lived token through `OPENAI_API_KEY`. Its `baseURL` must be `{bridge}/openai/v1` and its protocol must be `openai-completions`. The default `permission_mode='danger-full-access'` auto-approves tools for headless batch runs; use Docker or a benchmark-provided isolated environment for coding tasks.

```{note}
- Some Dockerfiles include Chinese mirror sources (Aliyun apt/pip/npm); the DeepSeek Harness image uses the npm registry to obtain its pinned preview version.
- Customize the base image or add extra dependencies by editing the corresponding Dockerfile.
- `network_enabled: True` allows the container to access the network (some CLIs require it at runtime).
```

## FAQ

**The CLI runs but no `model_generate` events show up in the trace**

- **claude-code**: if your machine is logged into Claude OAuth, the CLI reads the keychain and bypasses the `ANTHROPIC_BASE_URL` EvalScope sets. The default behavior uses a fresh `HOME` to avoid this; if you set `home_override` yourself, make sure the target directory has no stored credentials.
- **codex**: confirm version ≥ v0.133 — older codex only speaks Chat Completions and is incompatible with the bridge.
- **opencode**: the runner auto-writes `~/.config/opencode/opencode.json` to register the model; if the trace is empty, check whether `home_override` points to a directory with an existing config that overrides the bridge endpoint.
- **gemini-cli**: requires `--non-interactive` mode; if the `gemini` command is not found in the container, confirm you are using the pre-built image or have `auto_install=True`.
- **hermes**: the runner injects `provider: custom` + bridge URL via `config.yaml`; if the trace is empty, verify Hermes version ≥ v0.17.
- **deepseek-harness**: do not override the isolated `DSH_HOME` unless necessary. If the trace is empty, verify the custom provider uses `{bridge}/openai/v1` with `api: openai-completions`. The runner sets `supportsDeveloperRole: false` because the current bridge accepts `system`, not `developer`, messages. DSH is a developer preview; rerun E2E tests after every version upgrade.
- **Docker scenarios**: Docker Desktop on macOS / Windows provides `host.docker.internal` natively; on Linux EvalScope injects it automatically. Usually no manual setup needed.

**Auto-install fails / npm package can't be pulled**

- Bump `install_timeout_s`.
- Or bake the CLI into the image and set `kwargs={'auto_install': False}`.
- For long-running pipelines, mount an npm cache volume to speed up cold starts.

**Evaluation is slow / per-sample timeout**

- `timeout` is the per-sample cap; SWE-bench-style tasks need 1800–3600 seconds.
- Raise `eval_batch_size` for more parallelism (mind host resources).

(custom-runner)=
## Advanced: custom runners

To plug in a third-party agent CLI, implement the `AgentRunner` protocol and register it with `@register_runner`. Reference the existing implementations:

- Protocol: [runners/base.py](https://github.com/modelscope/evalscope/blob/main/evalscope/agent/external/runners/base.py)
- Official runners: [claude_code.py](https://github.com/modelscope/evalscope/blob/main/evalscope/agent/external/runners/claude_code.py), [codex.py](https://github.com/modelscope/evalscope/blob/main/evalscope/agent/external/runners/codex.py), [opencode.py](https://github.com/modelscope/evalscope/blob/main/evalscope/agent/external/runners/opencode.py), [gemini_cli.py](https://github.com/modelscope/evalscope/blob/main/evalscope/agent/external/runners/gemini_cli.py), [hermes.py](https://github.com/modelscope/evalscope/blob/main/evalscope/agent/external/runners/hermes.py), [deepseek_harness.py](https://github.com/modelscope/evalscope/blob/main/evalscope/agent/external/runners/deepseek_harness.py)

Once registered it becomes available as `ExternalAgentConfig(framework='<your-name>')`.

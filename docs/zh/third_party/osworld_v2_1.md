# 在 E2B 上评测 OSWorld 2.1

用支持视觉和原生函数调用的模型操作远程 Ubuntu 桌面。默认的 `desktop` 子集是 EvalScope 选出的 5 道题，覆盖文件整理、电子表格、GIMP 和图片定位。每题使用独立沙箱，复用 [OSWorld-Verified](osworld_verified.md) 的公共模板，无需在本地安装 Docker、Node.js 或构建镜像。

## 一次性准备

先申请 ModelScope 上的[任务代码](https://modelscope.cn/datasets/evalscope/osworld_v2_tasks)和[素材](https://modelscope.cn/datasets/evalscope/osworld_v2_assets_gated)访问权限。使用 macOS 或 Linux，安装 EvalScope、Git 和 uv。Task051 还需要本机能运行 ImageMagick 的 `identify` 和 `convert` 命令。

[官方 2.1 版本](https://github.com/xlang-ai/OSWorld-V2/tree/osworld-v2.1)使用 Python 任务。在环境变量 `MODELSCOPE_API_TOKEN` 中设置已获授权账号的访问令牌。准备命令在独立副本中注册 E2B 并缓存素材索引。运行时会自动下载所选任务的脚本和素材，校验后复用。首次安装依赖较多。判分代码在本机执行，工作进程会获得 E2B 密钥，请使用可信的代码和环境。

```bash
modelscope login --token "$MODELSCOPE_API_TOKEN"

export OSWORLD_V2_ROOT="$HOME/.cache/osworld-v2-1"
provider="$HOME/.cache/osworld-v2-e2b"
git clone --branch osworld-v2.1 --depth 1 https://github.com/xlang-ai/OSWorld-V2.git "$OSWORLD_V2_ROOT"
git clone https://github.com/mattteufel-e2b/osworld-v2-e2b.git "$provider"
git -C "$provider" checkout --detach d86f8fee669efab362554e6e1bd0e1262e76baaf
python -m evalscope.benchmarks.osworld_v2_1.prepare "$OSWORLD_V2_ROOT" "$provider"

(
  cd "$OSWORLD_V2_ROOT" || exit 1
  uv sync --python 3.12 --frozen --no-install-project
  uv pip install --python .venv/bin/python -r "$provider/runner/requirements-e2b.txt"
)
```

已有默认路径下的 Verified Python 3.12 环境时，可在首次准备时用以下命令替代上面的两行 `uv` 安装命令。在 2.1 仓库根目录执行。这样只补装两个依赖，保留原环境不变。两个环境都需要保留。

```bash
verified="$HOME/.cache/osworld-e2b/runner/OSWorld/.venv/lib/python3.12/site-packages"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python websockets==17.4 openai==3.72.0
echo "$verified" > .venv/lib/python3.12/site-packages/verified.pth
```

如已下载对应版本，可用 `OSWORLD_V2_TASKS` 和 `OSWORLD_FILE_BASE_URL` 分别指向包含 `task_012.py` 和 `task_012/` 的本地目录。切换已有安装时，重新执行 `prepare` 更新索引。`OSWORLD_V2_PYTHON` 可指定其他兼容的 Python 解释器。

## 先跑一道题

设置环境变量 `E2B_API_KEY` 和 `DASHSCOPE_API_KEY`。示例最多调用模型 20 轮，会产生模型和 E2B 费用。

```python
import os
from evalscope import TaskConfig, run_task

run_task(TaskConfig(
    model='qwen3.8-flash',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    eval_type='openai_api',
    datasets=['osworld_v2_1'],
    dataset_args={'osworld_v2_1': {'extra_params': {'task_ids': ['012']}}},
    eval_batch_size=1,
    agent_config={'max_steps': 20},
    generation_config={'max_tokens': 900, 'extra_body': {'enable_thinking': False}},
))
```

去掉 `dataset_args` 可跑 5 题（012、040、051、054、099）。默认每阶段 50 轮。模型每轮可用 `desktop` 操作桌面，启用用户模拟器的任务还可以用 `ask_user` 提问。

## 如何看分数

官方判分器在沙箱释放前检查桌面。查看 `artifacts/osworld_v2_1` 下的 `result.json` 获取原始得分。报告的 `reward` 是有效得分的均值，保留部分分。用 `execution_summary` 核对有效题数和异常数。截图、任务内容和日志请保存在受信任的环境中。

保持选题、顺序、模型、模板和步数配置不变，将 `use_cache` 设为上次的输出目录即可续跑。无法在桌面释放后重新判分，所以不支持 `rerun_review=True`。

## 扩展范围

`subset_list` 可单选 `['offline']`（82 题）或 `['all']`（108 题），再用 `task_ids` 筛选。请先准备所需软件、磁盘空间、网站、代理或额外模型服务。离线清单也可能有这些依赖。可通过 `sandbox={'default_config': {'template': '<template_id>:<build_id>'}}` 指定兼容的 1920 × 1080 桌面。公共模板只验证了默认 5 题，不可将该子集均分当作官方全量成绩。

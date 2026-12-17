# 在 E2B 上评测 OSWorld 2.1

用支持视觉和原生函数调用的模型操作远程 Ubuntu 桌面。默认的 `desktop` 子集是 EvalScope 选出的 5 道题，覆盖文件整理、电子表格、GIMP 和图片定位。每题使用独立沙箱，复用 [OSWorld-Verified](osworld_verified.md) 的公共模板，无需在本地安装 Docker、Node.js 或构建镜像。

## 首次运行

在 macOS 或 Linux 上安装 EvalScope 和 Git，申请 ModelScope 的[任务代码](https://modelscope.cn/datasets/evalscope/osworld_v2_tasks)和[素材](https://modelscope.cn/datasets/evalscope/osworld_v2_assets_gated)访问权限。设置获批账号的 `MODELSCOPE_API_TOKEN` 即可。已用该账号登录 ModelScope 的用户可以直接运行。

首次评测时，EvalScope 自动下载固定版本的 [OSWorld 2.1](https://github.com/xlang-ai/OSWorld-V2/tree/osworld-v2.1) 和 E2B 驱动，在 `~/.cache/osworld-v2-1` 准备独立的 Python 3.12 环境。未安装 uv 时会通过 pip 将它装到缓存目录。首次下载较大，后续直接复用。任务脚本和素材按需下载并校验。桌面在 E2B 上运行，官方判分代码在本机执行，可以访问 E2B 密钥，请使用可信环境。

默认五题中，只有第 051 题需要本机的 ImageMagick。若缺少 `identify` 和 `convert`，EvalScope 会用已有的 Conda 在缓存目录单独安装。没有 Conda 时请先安装 ImageMagick，或选其他题目。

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

`subset_list` 可单选 `['offline']`（82 题）或 `['all']`（108 题），再用 `task_ids` 筛选。请先准备所需软件、磁盘空间、网站、代理或额外模型服务。离线清单也可能有这些依赖。扩展任务用到的 FFmpeg 会按需安装。可通过 `sandbox={'default_config': {'template': '<template_id>:<build_id>'}}` 指定兼容的 1920 × 1080 桌面。公共模板只验证了默认 5 题，不可将该子集均分当作官方全量成绩。

可用 `OSWORLD_V2_ROOT` 指定运行目录，`OSWORLD_V2_PYTHON` 指定已装好依赖的解释器。已有对应版本的任务和素材时，可将 `OSWORLD_V2_TASKS` 和 `OSWORLD_FILE_BASE_URL` 分别指向包含 `task_012.py` 和 `task_012/` 的本地目录。

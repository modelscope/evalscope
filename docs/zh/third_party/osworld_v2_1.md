# 在 E2B 上评测 OSWorld 2.1

用支持视觉和原生函数调用的模型操作远程 Ubuntu 桌面。默认的 `desktop` 子集是 EvalScope 选出的 5 道题，覆盖文件整理、电子表格、GIMP 和图片定位。每题使用独立沙箱，复用 [OSWorld-Verified](osworld_verified.md) 的公共模板，无需在本地安装 Docker、Node.js 或构建镜像。

## 首次运行

本地安装 `evalscope` 和 `e2b>=2.63.0`。申请 ModelScope 的[任务代码](https://modelscope.cn/datasets/evalscope/osworld_v2_tasks)和[素材](https://modelscope.cn/datasets/evalscope/osworld_v2_assets_gated)访问权限，用获批账号登录或设置 `MODELSCOPE_API_TOKEN`。

EvalScope 校验所选题目的文件后，将其发送到独立的 E2B 沙箱，在云端运行[官方判分程序](https://github.com/xlang-ai/OSWorld-V2/tree/osworld-v2.1)。自动准备环境可能需要几分钟。同一次评测的任务共用判分沙箱，评测结束后自动释放。`eval_batch_size=1` 时需要两个并发沙箱名额，判分和桌面沙箱都会计费。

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

部分任务在判分时会改变桌面状态。例如第 054 题在找不到输出时会尝试从 GIMP 导出图片。比较结果时请使用保存的首次判分。

保持选题、顺序、模型、模板和步数配置不变，将 `use_cache` 设为上次的输出目录即可续跑。无法在桌面释放后重新判分，所以不支持 `rerun_review=True`。

## 扩展范围

`subset_list` 可单选 `['offline']`（82 题）或 `['all']`（108 题），再用 `task_ids` 筛选。请先准备所需软件、磁盘空间、网站、代理或额外模型服务。离线清单也可能有这些依赖。可通过 `sandbox={'default_config': {'template': '<template_id>:<build_id>'}}` 指定兼容的 1920 × 1080 桌面。公共模板只验证了默认 5 题，不可将该子集均分当作官方全量成绩。

026 和 041 需要专用测试实例的 `GITLAB_URL` 和 `GITLAB_PRIVATE_TOKEN`，只有这两题会收到该令牌。需要模型判分时，请为私有判分沙箱单独配置 `OSWORLD_EVAL_MODEL_PROVIDER`、`OSWORLD_EVAL_MODEL_NAME`、`OSWORLD_EVAL_MODEL_API_KEY` 和可选的 `OSWORLD_EVAL_MODEL_BASE_URL`。

已有对应版本的任务和素材时，可将 `OSWORLD_V2_TASKS` 和 `OSWORLD_FILE_BASE_URL` 分别指向包含 `task_012.py` 和 `task_012/` 的本地目录。

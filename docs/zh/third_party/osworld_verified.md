# 在 E2B 上评测 OSWorld-Verified

本地安装 `evalscope` 和 `e2b>=2.63.0` 即可。EvalScope 在本机调用模型，在独立的 E2B 沙箱中运行官方判分程序，每题另开一个 Ubuntu 桌面沙箱。无需在本机安装 OSWorld、Docker 或构建镜像。

遇到第一道未完成的任务时，EvalScope 自动准备判分环境，可能需要几分钟。同一次评测的任务共用判分沙箱，评测结束后自动释放。建议从 `eval_batch_size=1` 开始，需要两个并发沙箱名额，两个沙箱都会计费。

任务定义来自 GitHub 上的固定版本，初始化文件和判分参考文件来自 [ModelScope 公共仓库](https://modelscope.cn/datasets/xlangai/ubuntu_osworld_file_cache)，无需登录。部分任务还会访问指定网站。

## 先跑一题

设置 `E2B_API_KEY` 和示例模型所需的 `DASHSCOPE_API_KEY`。以下示例最多调用模型四轮。

```python
import os
from evalscope import TaskConfig, run_task

run_task(TaskConfig(
    model='qwen3.8-flash',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    eval_type='openai_api',
    datasets=['osworld_verified'],
    dataset_args={'osworld_verified': {'extra_params': {
        'task_ids': ['28cc3b7e-b194-4bc9-8353-d04c0f4d56d2'],
    }}},
    eval_batch_size=1,
    agent_config={'max_steps': 4},
    generation_config={'max_tokens': 800, 'extra_body': {'enable_thinking': False}},
))
```

- 默认选择 312 题。删除示例中的 `dataset_args` 可运行整个默认集，删除 `agent_config` 可恢复每题 50 轮。也可用 `limit` 限量。
- 运行 [361 题清单](https://github.com/e2b-dev/osworld-e2b/blob/d762ce2d248085d9cf64624c56d6dedf2e327171/validation/inventories/current-v1-nogdrive.json) 时，将示例中的选题配置替换为 `dataset_args={'osworld_verified': {'subset_list': ['nogdrive']}}`，并将 `PROXY_CONFIG_FILE` 指向本地 JSON 文件。内容为非空数组，每项包含 HTTP 代理的 `host`、整数 `port`、`username`、`password`。49 题使用代理，建议使用专用临时凭据，环境配置会写入远程桌面。两套题都不含 8 道 Google Drive 题。
- 默认模板为 `z5mh0bepqq5fzpby2kmo:aea78b1d-7c00-45f8-b9fd-e3e700e88a42`。若需覆盖，在 `TaskConfig` 中指定 `sandbox={'default_config': {'template': '<template_id>:<build_id>'}}`。必须使用兼容的固定构建，桌面分辨率为 1920 × 1080。普通 E2B 代码沙箱缺少上游桌面服务。

## 如何看结果

部分官方检查会在桌面内执行命令。判分沙箱隔离了自身的文件和凭据，这些检查仍依赖桌面返回的结果。

每轮模型通过一个原生 `desktop` 工具调用返回动作，坐标使用截图像素。保留最近三张截图作为模型输入。普通文本和 Python 代码不会被当成动作执行。模型显式提交 `DONE` 或 `FAIL`、或用完步数后，按当时桌面状态调用官方 `evaluate()`。不可完成的任务可能因显式 `FAIL` 得到满分。

查看 `reports` 下的 JSON。主指标 `reward` 是有效样本的平均奖励，保留部分分。用 `execution_summary` 核对请求数、成功数与错误数。无效会话排除在均值之外。任务集、哈希与模板构建信息见报告描述。比较结果时注明子集、有效题数和步数限制。

中断后，保持原配置并将 `use_cache` 设为上次的输出目录即可续跑。已记录得分的任务无需重新启动桌面。官方判分依赖当时的桌面状态，沙箱释放后无法重新判分，因此不支持 `rerun_review=True`。如需重新评测，请去掉 `use_cache` 并使用新的输出目录。

`predictions` 和 `reviews` 保存工具轨迹，`artifacts/osworld_verified` 保存各题的截图和官方判分结果。截图和日志可能含敏感数据。仅在受信任的环境中保存和查看。

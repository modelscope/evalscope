# 在 E2B 上评测 OSWorld-Verified

EvalScope 在本地调用视觉模型和官方判分器。每题使用独立的远程 Ubuntu 桌面。E2B 公共模板已包含 GNOME、Chrome、VS Code、LibreOffice、VLC 和 GIMP。用户无需本地 Docker、Node.js 或构建镜像。

EvalScope 从 [ModelScope 公共仓库](https://modelscope.cn/datasets/xlangai/ubuntu_osworld_file_cache)下载初始化文件和判分参考文件，无需登录。任务定义和判分器来自下面固定版本的 OSWorld。个别任务仍需要访问指定的网站。

## 一次性准备

在 macOS 或 Linux 上安装 EvalScope、Git 和 uv。用下列命令准备隔离的 Python 3.12 环境和带 E2B Provider 的 OSWorld。首次安装会下载较多依赖。运行时本机需能访问模型 API、E2B 和任务素材站点。

```bash
git clone https://github.com/e2b-dev/osworld-e2b.git "$HOME/.cache/osworld-e2b"
git -C "$HOME/.cache/osworld-e2b" checkout --detach d762ce2d248085d9cf64624c56d6dedf2e327171
bash "$HOME/.cache/osworld-e2b/runner/setup.sh" --profile current-v1
```

默认查找 `~/.cache/osworld-e2b/runner/OSWorld`。自定义安装可用 `OSWORLD_ROOT` 指向含 `desktop_env` 和 `evaluation_examples` 的目录，`OSWORLD_PYTHON` 可覆盖该目录下的 `.venv/bin/python`。只使用可信的运行环境，它将获得 E2B 凭据并执行上游判分代码。

## 先跑一题

在环境变量中设置 `E2B_API_KEY` 和示例模型所需的 `DASHSCOPE_API_KEY`。以下示例最多调用模型四轮，会产生模型和 E2B 费用。沙箱使用 4 vCPU、8 GiB 内存。上游在首次重置时也会重建沙箱，请从并发 1 开始。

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

每轮模型通过一个原生 `desktop` 工具调用返回动作，坐标使用截图像素。保留最近三张截图作为模型输入。普通文本和 Python 代码不会被当成动作执行。模型显式提交 `DONE` 或 `FAIL`、或用完步数后，按当时桌面状态调用官方 `evaluate()`。不可完成的任务可能因显式 `FAIL` 得到满分。

查看 `reports` 下的 JSON。主指标 `reward` 是有效样本的平均奖励，保留部分分。用 `execution_summary` 核对请求数、成功数与错误数。无效会话排除在均值之外。任务集、哈希与模板构建信息见报告描述。比较结果时注明子集、有效题数和步数限制。

中断后，保持原配置并将 `use_cache` 设为上次的输出目录即可续跑。已记录得分的任务无需重新启动桌面。官方判分依赖当时的桌面状态，沙箱释放后无法重新判分，因此不支持 `rerun_review=True`。如需重新评测，请去掉 `use_cache` 并使用新的输出目录。

`predictions` 和 `reviews` 保存工具轨迹，`artifacts/osworld_verified` 保存各题的截图、缓存、工作进程日志及沙箱生命周期记录。截图和日志可能含敏感数据。仅在受信任的环境中保存和查看。

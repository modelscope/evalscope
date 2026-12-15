# LongBench-Write

## 描述

LongBench-Write 可以分别回答两个问题。模型能否按要求写够篇幅？生成内容是否准确、连贯且切题？长度评分只用本地计算，质量评分还需要评审模型。可先用一条自定义输入检查流程，再切换到完整数据集。

GitHub: [LongWriter](https://github.com/THUDM/LongWriter)

技术报告： [Minimum Tuning to Unlock Long Output from LLMs with High Quality Data as the Key](https://arxiv.org/abs/2410.10210)


## 使用方式

### 安装

```bash
pip install -U evalscope matplotlib
pip install -U vllm
```

已有兼容的本地模型服务时可跳过 vLLM 安装和启动步骤。请确保运行评测的环境也安装了 PyTorch。

### 启动模型预测服务

本例使用一张 A100 80 GB 部署 LongWriter。确认信任模型仓库的代码后，再启用 `--trust-remote-code`。在单独的终端运行服务。

```bash
CUDA_VISIBLE_DEVICES=0 VLLM_USE_MODELSCOPE=True vllm serve ZhipuAI/LongWriter-glm4-9b \
  --max-model-len 65536 --gpu-memory-utilization 0.95 --trust-remote-code
```

### 任务配置

将下面一行保存为 `sample.jsonl`。`length` 是要求的篇幅，`prompt` 也应明确提出同样的长度要求。

```json
{"prompt":"Write a 100-word introduction to solar energy.","length":100}
```

运行完整评测时，将 `input_data_path` 设为 `None` 以使用[内置数据](https://github.com/modelscope/evalscope/blob/main/evalscope/third_party/longbench_write/resources/longbench_write.jsonl)，并选择新的输出目录，以免覆盖试跑结果。配置也可保存为 [JSON](https://github.com/modelscope/evalscope/blob/main/evalscope/third_party/longbench_write/default_task.json) 或 [YAML](https://github.com/modelscope/evalscope/blob/main/evalscope/third_party/longbench_write/default_task.yaml)，将文件路径传给下方的 `run_task`。

### 运行评测任务

在 `sample.jsonl` 所在目录运行。`infer` 将回答保存到 `pred.jsonl`，`eval_l` 计算长度分。示例使用无需密钥的本地服务。

```python
from evalscope.third_party.longbench_write import run_task

task_cfg = {
    'stage': ['infer', 'eval_l'],
    'model': 'ZhipuAI/LongWriter-glm4-9b',
    'input_data_path': 'sample.jsonl',
    'output_dir': './outputs',
    'infer_config': {
        'openai_api_base': 'http://127.0.0.1:8000/v1/chat/completions',
        'is_chat': True,
        'generation_kwargs': {'max_new_tokens': 32768, 'temperature': 0.5, 'repetition_penalty': 1.0},
        'proc_num': 1,
    },
    'eval_config': {},
}
run_task(task_cfg)
```

### 配置质量评审模型

LongBench-Write 的官方质量评分脚本使用 `gpt-4o-2024-05-13`。OpenAI 已于 2026 年 10 月 23 日从 API 下线该快照。[官方评分脚本](https://github.com/THUDM/LongWriter/blob/main/evaluation/eval_quality.py) · [OpenAI 下线公告](https://developers.openai.com/api/docs/deprecations)

如需评分写作质量，在同一 Python 会话中继续运行下段代码。它会复用已生成的回答。设置 `JUDGE_MODEL_ID`、`JUDGE_API_KEY` 及 `JUDGE_API_URL`，最后一项须填完整的 Chat Completions 地址，例如 `https://api.openai.com/v1/chat/completions`。评审服务将收到问题和回答。

```python
import os

run_task({
    **task_cfg,
    'stage': ['eval_q'],
    'eval_config': {
        'openai_gpt_model': os.environ['JUDGE_MODEL_ID'],
        'openai_api_key': os.environ['JUDGE_API_KEY'],
        'openai_api_base': os.environ['JUDGE_API_URL'],
    },
})
```

所选服务和模型需接受当前实现发送的 `max_tokens`、`temperature` 和 `stop` 参数，并在 `choices[0].message.content` 中返回包含六项评分的 JSON。建议先用少量样本确认请求和评分解析成功。使用自选 judge 时，请在报告中注明模型 ID，并单独解读质量分。

### 结果和指标

打开 `outputs/ZhipuAI__LongWriter-glm4-9b/`，对照 `pred.jsonl` 中的回答查看以下文件。

- `eval_length.jsonl` 中的 `score_l` 是平均长度分。篇幅等于目标时得 100 分，过长或过短都会扣分。
- `eval_quality.jsonl` 中的 `total` 是六个维度换算为百分制后的平均分。请同时记录评审模型和数据范围。

**引用质量分前请检查日志。** 若日志出现 `Failed to extract scores`，缺失的评分会按 3 分填补，换算后为 50 分。即使所有回复都无法解析，也可能得到 `total=50`。修正评审配置后重新运行 `eval_q`。

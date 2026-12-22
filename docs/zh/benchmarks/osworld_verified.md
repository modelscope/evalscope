# OSWorld-Verified


## 概述

OSWorld-Verified 测试模型能否使用 Ubuntu 编辑文档、更改设置并完成其他日常任务。

## 任务描述

- **任务类型**: 桌面控制
- **输入**: 任务指令和桌面截图
- **输出**: 每轮一个工具调用，用于点击、输入、使用快捷键或结束任务
- **领域**: 浏览器、办公应用、编程、媒体和系统设置

## 主要特点

- 默认运行 312 个任务，若使用代理及 `nogdrive` 子集则运行 361 个任务。两组数据均排除 Google Drive。
- 任务文件和参考输出来自 ModelScope。每个任务都在全新的 E2B 桌面上启动。默认限制为每个任务 50 轮。

## 评估说明

- 官方评估器检查最终桌面状态。得分基于有效任务奖励（0–1）的平均值，包含部分得分。
- 如果任务无法完成，只有 `FAIL` 动作才能获得分数。
- 安装 `e2b>=2.63.0` 并使用支持函数调用的视觉模型。需要至少拥有两个沙箱槽位的 E2B 密钥。
- EvalScope 在独立的 E2B 沙箱中准备官方评估器并在运行期间复用。无需本地安装 OSWorld 或 Docker。
  [尝试单个任务](../third_party/osworld_verified.md)。


## 属性

| 属性 | 值 |
|----------|-------|
| **基准测试名称** | `osworld_verified` |
| **数据集ID** | [xlangai/ubuntu_osworld_file_cache](https://modelscope.cn/datasets/xlangai/ubuntu_osworld_file_cache/summary) |
| **论文** | N/A |
| **标签** | `Agent`, `FunctionCalling`, `MultiModal`, `MultiTurn` |
| **指标** | `reward` |
| **默认示例数** | 0-shot |
| **评估划分** | `test` |


## 数据统计

| 指标 | 值 |
|--------|-------|
| 总样本数 | 312 |
| 提示词长度 (平均) | 167.27 字符 |
| 提示词长度 (最小/最大) | 36 / 769 字符 |

## 样例示例

**子集**: `default`

```json
{
  "input": [
    {
      "id": "4a2739d1",
      "content": "Can you make Bing the main search engine when I look stuff up on the internet?"
    }
  ],
  "target": "1",
  "id": 0,
  "group_id": 0,
  "tools": [
    {
      "name": "desktop",
      "description": "Perform one desktop action. Use absolute screenshot pixel coordinates. DRAG_TO starts at the current pointer. SCROLL dy is positive up, negative down. Use key names like enter, ctrl, tab, or HOTKEY keys [\"ctrl\",\"s\"]. Only provide the parameters listed for the selected action. MOVE_TO(x, y), CLICK(x, y), RIGHT_CLICK(x, y), DOUBLE_CLICK(x, y), DRAG_TO(x, y), MOUSE_DOWN(), MOUSE_UP(), SCROLL(dy), TYPING(text), PRESS(key), KEY_DOWN(key), KEY_UP(key), HOTKEY(keys), WAIT(), DONE(), FAIL()",
      "parameters": {
        "properties": {
          "action": {
            "type": "string",
            "enum": [
              "MOVE_TO",
              "CLICK",
              "RIGHT_CLICK",
              "DOUBLE_CLICK",
              "DRAG_TO",
              "MOUSE_DOWN",
              "MOUSE_UP",
              "SCROLL",
              "TYPING",
              "PRESS",
              "... [TRUNCATED 6 more items] ..."
            ]
          },
          "x": {
            "type": "integer"
          },
          "y": {
            "type": "integer"
          },
          "dy": {
            "type": "integer"
          },
          "text": {
            "type": "string"
          },
          "key": {
            "type": "string"
          },
          "keys": {
            "type": "array",
            "items": {
              "type": "string"
            }
          }
        },
        "required": [
          "action"
        ]
      }
    }
  ],
  "metadata": {
    "domain": "chrome",
    "id": "bb5e4c0d-f964-439c-97b6-bdb9747de3f4",
    "proxy": false,
    "task_sha256": "810d924383e9723f8e59cef2ddf03a0ea4858cd40e1f2c801d4b110d6a4ae684",
    "subset": "default"
  }
}
```

*注意：部分内容已截断以显示。*

## 提示模板

**提示模板:**
```text
{question}
```

## 额外参数

| 参数 | 类型 | 默认值 | 描述 |
|-----------|------|---------|-------------|
| `task_ids` | `list` | `None` | 所选子集中可选的任务 UUID。 |

## 使用方法

### 使用 CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets osworld_verified \
    --agent-config '{"mode":"native","strategy":"function_calling","max_steps":50}' \
    --limit 10  # 正式评估时请删除此行
```

### 使用 Python

```python
from evalscope import TaskConfig, run_task
from evalscope.api.agent import NativeAgentConfig

task_cfg = TaskConfig(
    model='YOUR_MODEL',
    api_url='OPENAI_API_COMPAT_URL',
    api_key='EMPTY_TOKEN',
    datasets=['osworld_verified'],
    agent_config=NativeAgentConfig(
        strategy='function_calling',
        max_steps=50,
    ),
    dataset_args={
        'osworld_verified': {
            # extra_params: {}  # 使用默认额外参数
        }
    },
    limit=10,  # 正式评估时请删除此行
)

run_task(task_cfg=task_cfg)
```

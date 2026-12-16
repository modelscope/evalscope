# OSWorld-Verified


## 概述

OSWorld-Verified 评估视觉智能体在真实 Ubuntu 桌面上完成任务的能力。
每个回合（episode）均使用全新的 E2B 沙箱以及上游的 OSWorld 评估器。

## 任务描述

- **任务类型**：交互式桌面控制
- **输入**：任务指令，以及每次操作后的 1920 × 1080 截图
- **输出**：每轮一个结构化的桌面工具调用，以 DONE 或 FAIL 结束
- **领域**：网页浏览、办公文档、开发工具、媒体及操作系统任务

## 主要特点

- 默认划分包含 312 个任务，无需声明代理或 Google Drive 依赖。
  但仍需要网络访问权限以获取任务资源及部分网站内容。
- 选择 `nogdrive` 子集可额外包含 49 个依赖代理的任务（总计 361 个）。
  两个子集均排除了八个 Google Drive 任务。
- 任务定义固定指向 [OSWorld](https://github.com/xlang-ai/OSWorld) 提交版本 `fc31a904`。
  这些是 v1 版本的子集，不能直接与完整套件或 OSWorld 2.1 的分数进行比较。

## 评估说明

- 分数为官方奖励的平均值，包含部分得分。无效会话将被排除。
  对于不可行任务，FAIL 也可获得相应积分。设置或传输错误绝不会生成 FAIL。
- 请使用支持原生函数调用的视觉模型。默认预算为 50 轮。
- 准备 [E2B runner](https://github.com/e2b-dev/osworld-e2b) 并设置 `OSWORLD_ROOT` 和 `E2B_API_KEY`。
  `nogdrive` 子集还需要 `PROXY_CONFIG_FILE`。
- 请参阅[设置与验证指南](https://github.com/modelscope/evalscope/blob/main/docs/en/third_party/osworld_verified.md)。


## 属性

| 属性 | 值 |
|----------|-------|
| **基准测试名称** | `osworld_verified` |
| **数据集ID** | [OSWorld](https://github.com/xlang-ai/OSWorld) |
| **论文** | N/A |
| **标签** | `Agent`, `FunctionCalling`, `MultiModal`, `MultiTurn` |
| **指标** | `reward` |
| **默认示例数** | 0-shot |
| **评估划分** | `test` |


## 数据统计

| 指标 | 值 |
|--------|-------|
| 总样本数 | 312 |
| 提示词长度（平均值） | 167.14 字符 |
| 提示词长度（最小/最大） | 36 / 769 字符 |

## 样例示例

**子集**: `default`

```json
{
  "input": [
    {
      "id": "e06fcf8a",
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

*注意：部分内容因显示原因被截断。*

## 提示模板

**提示模板：**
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

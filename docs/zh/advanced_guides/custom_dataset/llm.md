# 大语言模型

按数据类型选择入口。若题目有固定选项，用 [`general_mcq`](#选择题格式mcq) 评准确率。若模型要生成自由文本，用 [`general_qa`](#问答题格式qa) 比较参考答案或请裁判模型评分。若要检查是否调用工具、参数格式是否正确，用 [`general_fc`](#工具调用格式fc)。

下文所有路径都相对于运行 Python 脚本的目录。选择题和问答题示例会下载本地模型。使用云端模型或裁判时，先设置 `DASHSCOPE_API_KEY` 并确认可用模型及费用。请只发送允许外传的数据。

如果要评测 Choice、Noul、Score 的决策概率，请使用单独的[决策模型数据格式](decision.md)。

## 选择题格式（MCQ）
每道题列出全部候选答案，用正确选项的字母评分。

### 数据准备
准备选择题格式的文件，支持CSV和JSONL两种格式，该目录结构如下：

**CSV格式**

```text
custom_eval/text/mcq/
├── example_dev.csv   # （可选）文件名组成为`{subset_name}_dev.csv`，用于fewshot评测
└── example_val.csv   # 文件名组成为`{subset_name}_val.csv`，用于实际评测的数据
```

CSV文件需要为下面的格式：

```text
id,question,A,B,C,D,answer
1,通常来说，组成动物蛋白质的氨基酸有____,4种,22种,20种,19种,C
2,血液内存在的下列物质中，不属于代谢终产物的是____。,尿素,尿酸,丙酮酸,二氧化碳,C
```

**JSONL格式**

```text
custom_eval/text/mcq/
├── example_dev.jsonl # （可选）文件名组成为`{subset_name}_dev.jsonl`，用于fewshot评测
└── example_val.jsonl # 文件名组成为`{subset_name}_val.jsonl`，用于实际评测的数据
```

JSONL文件需要为下面的格式：

```json
{"id": "1", "question": "通常来说，组成动物蛋白质的氨基酸有____", "A": "4种", "B": "22种", "C": "20种", "D": "19种", "answer": "C"}
{"id": "2", "question": "血液内存在的下列物质中，不属于代谢终产物的是____。", "A": "尿素", "B": "尿酸", "C": "丙酮酸", "D": "二氧化碳", "answer": "C"}
```

其中：
- `id`是序号（可选字段）
- `question`是问题
- `A`, `B`, `C`, `D`等是可选项，最大支持10个选项
- `answer`是正确选项

### 配置评测任务

CSV 和 JSONL 任选一种。默认中文模板根据连续的选项列自动生成字母列表，2 到 10 个选项都能直接使用。若要改写提示词，取消下面 `prompt_template` 行的注释，并保留 `{question}` 和 `{choices}`。可选的 `{letters}` 会列出可用字母。

```python
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    model='Qwen/Qwen2-0.5B-Instruct',
    datasets=['general_mcq'],  # 数据格式，选择题格式固定为 'general_mcq'
    dataset_args={
        'general_mcq': {
            # 'prompt_template': '{question}\n{choices}\nReply with ANSWER: followed by one of {letters}.',
            "local_path": "custom_eval/text/mcq",  # 自定义数据集路径
            "subset_list": [
                "example"  # 评测数据集名称，上述subset_name
            ]
        }
    },
)
run_task(task_cfg=task_cfg)
```

只保存上面两条题目时，检查结果中 `example` 的 `Num` 是否为 2。两题都选 C 时准确率为 100%，仅答对一题时为 50%。如与预期不符，在本次输出目录的 `reviews/` 核对提取出来的字母。

### 多正确答案（Multiple Correct Answers）

如果题目存在多个正确选项，可通过 `extra_params` 开启多答案模式。此时 `answer` 字段必须为字母列表（仅支持 JSONL 格式）。

**数据格式**

```text
custom_eval/text/mcq/
├── example_multi_dev.jsonl  # （可选）few-shot 样例，answer 同为列表
└── example_multi_val.jsonl  # 实际评测数据
```

每条样本示例：

```json
{"id": "1", "category": "生物学", "question": "下列属于哺乳动物的是？", "A": "鲸", "B": "蛇", "C": "蝙蝠", "D": "鲨鱼", "answer": ["A", "C"]}
```

**extra_params 说明**

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `multiple_correct` | bool | `False` | 为 `True` 时切换到多答案模板 `CHINESE_MULTIPLE_ANSWER_TEMPLATE`，并要求 `answer` 为字母列表 |
| `use_cot` | bool | `False` | 为 `True` 时切换到 CoT 变体模板（`*_COT`），可与 `multiple_correct` 组合使用 |

**配置示例**

```python
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    model='Qwen/Qwen2-0.5B-Instruct',
    datasets=['general_mcq'],
    dataset_args={
        'general_mcq': {
            'local_path': 'custom_eval/text/mcq',
            'subset_list': ['example_multi'],
            'extra_params': {
                'multiple_correct': True,
                # 'use_cot': True,  # 可选：启用 CoT 模板
            }
        }
    },
)
run_task(task_cfg=task_cfg)
```

```{note}
当 `multiple_correct=True` 时，若 `answer` 字段不是列表（例如误填字符串 `"AC"`），数据加载阶段会直接抛出 `ValueError` 以便排查。
```

## 问答题格式（QA）

本框架支持有参考答案和无参考答案两种问答题格式。

1. **有参考答案**问答：适合有明确的正确答案的问题，默认评测指标为`ROUGE`和`BLEU`，也可以配置LLM裁判，进行基于语义的正确性判断。
2. **无参考答案**问答：适合没有明确的正确答案的问题，例如开放式问答，请配置裁判模型评分。缺少参考答案时，文本重合度无法反映回答质量。

具体使用方法如下：


### 数据准备

准备问答题格式的jsonline文件，例如下面目录包含一个文件：

```text
custom_eval/text/qa/
└── example.jsonl
```

该 JSONL 文件为一行一条样本，支持以下三种结构：

```json
{"system": "你是一位地理学家", "query": "中国的首都是哪里？", "response": "中国的首都是北京"}
{"query": "世界上最高的山是哪座山？", "response": "是珠穆朗玛峰"}
{"messages": [{"role": "system", "content": "你是一位地理学家"}, {"role": "user", "content": "世界上最大的热沙漠是哪个？"}], "response": "是撒哈拉沙漠"}
```

字段说明与必填项：
- 格式1（system + query [+ response]）
  - query：必填
  - response：有参考答案评测时必填；无参考答案评测时可省略或置空
  - system：可选
- 格式2（query [+ response]）
  - query：必填
  - response：有参考答案评测时必填；无参考答案评测时可省略或置空
- 格式3（messages [+ response]）
  - messages：必填，数组元素为 {"role": "system"|"user"|"assistant", "content": "<文本>"}；建议最后一条为用户提问
  - response：有参考答案评测时必填；无参考答案评测时可省略或置空

### 有参考答案问答

下面展示了如何配置有参考答案的问答题评测，以`Qwen2.5`模型为例，在`example.jsonl`上进行测试。

**方法1. 基于`ROUGE`和`BLEU`评测**

**英文 BLEU 的前置依赖。** 在运行评测的 Python 环境中安装 NLTK 分词资源，并在评测前检查英文分词是否正常：

```bash
python -m nltk.downloader punkt_tab
python -c "from nltk import word_tokenize; print(word_tokenize('The sky is blue.'))"
```

若检查抛出 `LookupError`，请确认评测进程可以访问该资源（使用自定义数据目录时可设置 `NLTK_DATA`）。缺少分词资源时，即使回答与参考答案完全一致，BLEU-1 至 BLEU-4 也可能为零。这些零分仍计入评分样本数（`Num`）；可在 `reviews/` 的单条评测记录中查看 `sample_score.score.metadata.metric_errors.BLEU` 是否包含资源查找错误，以区分正常的零分。

直接运行下面的代码：
```python
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    model='Qwen/Qwen2.5-0.5B-Instruct',
    datasets=['general_qa'],  # 数据格式，问答题格式固定为 'general_qa'
    dataset_args={
        'general_qa': {
            "local_path": "custom_eval/text/qa",  # 自定义数据集路径
            "subset_list": [
                # 评测数据集名称，上述 *.jsonl 中的 *，可配置多个子数据集
                "example"
            ]
        }
    },
)

run_task(task_cfg=task_cfg)
```

三条样本都提供了参考答案。BLEU 和 ROUGE 衡量文本重合度，措辞不同也可能得低分。可从报告的 ROUGE-L 召回率开始，再在 `reviews/` 中查看具体回答。若要判断含义是否正确，使用下方裁判示例。

**方法2. 基于LLM的评测**

基于 LLM 的评测可以方便地评测模型的正确性（或其他维度的指标，需要设置自定义 prompt）。下面是一个使用预置 `pattern` JSON 契约判断模型输出是否正确的示例。

完整的judge参数说明请[参考文档](../../get_started/parameters.md#judge参数)。

```{note}
裁判模型的最终回复必须完整地是一个 JSON 对象，不能包含对象外的说明、思考块或 Markdown 代码围栏。
解释应放在声明的 JSON 字段内。无效裁判观测会被**排除**，不会自动记为 0 分，因此 `Num` 可能小于样本数；
明确定义的规则回退仍然有效。自定义 `prompt_template` 只需描述打分标准，回复格式要求会自动追加。
```

如果裁判 API 支持 [JSON 输出模式](https://help.aliyun.com/zh/model-studio/qwen-structured-output)，
可以通过裁判模型的生成参数要求返回合法 JSON：

```python
judge = {
    'strategy': 'llm',
    'models': [{
        'model_id': 'YOUR_JUDGE_MODEL',
        # Keep the judge's API URL, credentials, and other generation settings here.
        'generation_config': {
            'extra_body': {'response_format': {'type': 'json_object'}},
        },
    }],
}
```

请将该配置放在 `judge.models` 中，而不是被评测模型的生成参数中。是否支持该选项取决于 API 服务，框架不会自动开启。
EvalScope 仍会校验字段结构并排除无效回复；JSON 格式合法也不代表裁判的判断一定正确。

```python
import os
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    model='Qwen/Qwen2.5-0.5B-Instruct',
    datasets=[
        'general_qa',
    ],
    dataset_args={
        'general_qa': {
            'local_path': 'custom_eval/text/qa',
            'subset_list': [
                'example'
            ],
        }
    },
    judge={
        'strategy': 'llm',
        'models': {
            'model_id': 'qwen3.8-flash',
            'api_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
            'api_key': os.getenv('DASHSCOPE_API_KEY'),
            'generation_config': {'temperature': 0.0, 'max_tokens': 4096},
        },
        'contract': {'score_type': 'pattern'},
    },
    # 评测并发数
    eval_batch_size=5,
)

run_task(task_cfg=task_cfg)
```

检查 `Num` 和准确率，若有效题数少于 3，请在 `reviews/` 中检查裁判回复。

### 无参考答案问答

将下面一条记录单独保存为 `custom_eval/text/qa/open.jsonl`，省略 `response`。对这类问题，用 `numeric` 裁判从 0 到 1 评分。分数越高，表示裁判认为回答越符合要求。

```json
{"query":"请用日常生活中的例子向小学生解释什么是摩擦力。"}
```

完整的judge参数说明请[参考文档](../../get_started/parameters.md#judge参数)。
```python
import os
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    model='Qwen/Qwen2.5-0.5B-Instruct',
    datasets=[
        'general_qa',
    ],
    dataset_args={
        'general_qa': {
            'local_path': 'custom_eval/text/qa',
            'subset_list': [
                'open'
            ],
        }
    },
    judge={
        'strategy': 'llm',
        'models': {
            'model_id': 'qwen3.8-flash',
            'api_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
            'api_key': os.getenv('DASHSCOPE_API_KEY'),
            'generation_config': {'temperature': 0.0, 'max_tokens': 4096},
        },
        'contract': {'score_type': 'numeric'},
    },
    # 评测并发数
    eval_batch_size=5,
)

run_task(task_cfg=task_cfg)
```

在 `reviews/` 中核对裁判依据。这里得到的是单条回答的评分，不能直接当作答对题目的比例。

## 工具调用格式（FC）

适用于需要函数调用决策与参数结构校验的评测场景，用于测试模型是否能在函数调用时正确决策并传递参数。支持：
- 预置数据集：evalscope/GeneralFunctionCall-Test
- 自定义数据集：通过本地路径传入 JSONL 文件

数据由官方 MoonshotAI [公开样本](https://github.com/MoonshotAI/K2-Vendor-Verifier)合成，包含“是否应触发工具”的标签（K2-Thinking模型作为标签来源），便于复现实验与自动化回归测试。

### 数据格式

数据以 JSONL 提供，每行一个样本，包含对话上下文、工具定义与是否应触发工具的标签。

下面将一条样本分行展示。可直接复制的三行 JSONL 见本节的“方法二”。
```json
{
    "messages": [
        {
            "role": "system",
            "content": "你是助手"
        },
        {
            "role": "user",
            "content": "请把 2 和 3 相加"
        }
    ],
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "add",
                "description": "将两个数字相加",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "a": {
                            "type": "number",
                            "description": "第一个数字"
                        },
                        "b": {
                            "type": "number",
                            "description": "第二个数字"
                        }
                    },
                    "required": [
                        "a",
                        "b"
                    ],
                    "additionalProperties": false
                }
            }
        }
    ],
    "should_call_tool": true
}
```

字段说明：
- messages：评测输入上下文（OpenAI 风格 role/content）
- tools：可用函数列表（OpenAI 工具定义，`type=function，function={name, parameters(JSON Schema)}`）
- should_call_tool：是否应触发工具的标签（来源于官方 K2-thinking 模型结果中 `finish_reason == "tool_calls"`）

```{note}
- 评测时，模型若给出 `finish_reason == "tool_calls"` 视为“模型预测调用工具”。
- 参数合法性使用 JSON Schema 校验（必须命名匹配、参数能解析为 JSON 并满足 schema）。
```

### 使用方法

```{note}
推荐**使用模型 API 服务**进行工具调用评测，并确保模型支持工具调用，本地模型推理暂不支持工具调用。
```

方法一：使用预置数据集（[evalscope/GeneralFunctionCall-Test](https://modelscope.cn/datasets/evalscope/GeneralFunctionCall-Test)）

```python
import os
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    model='qwen3.8-flash',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.getenv('DASHSCOPE_API_KEY'),
    eval_type='openai_api',
    limit=3,
    datasets=['general_fc'],  # 工具调用格式固定为 'general_fc'
    # 如需显式指定，可加入 dataset_args={"general_fc": {"dataset_id": "evalscope/GeneralFunctionCall-Test"}}
)
run_task(task_cfg=task_cfg)
```

方法二：使用自定义本地数据集

目录结构示例：
```text
custom_eval/text/fc/
└── example.jsonl  # 每行一个样本，结构见上文
```

简单示例（example.jsonl，3 行）：
```json
{"messages":[{"role":"system","content":"你是助手"},{"role":"user","content":"请把 2 和 3 相加"}],"tools":[{"type":"function","function":{"name":"add","description":"将两个数字相加","parameters":{"type":"object","properties":{"a":{"type":"number","description":"第一个数字"},"b":{"type":"number","description":"第二个数字"}},"required":["a","b"],"additionalProperties":false}}}],"should_call_tool":true}
{"messages":[{"role":"system","content":"你是助手"},{"role":"user","content":"今天天气不错，我们聊聊天"}],"tools":[{"type":"function","function":{"name":"add","description":"将两个数字相加","parameters":{"type":"object","properties":{"a":{"type":"number","description":"第一个数字"},"b":{"type":"number","description":"第二个数字"}},"required":["a","b"],"additionalProperties":false}}}],"should_call_tool":false}
{"messages":[{"role":"system","content":"你是助手"},{"role":"user","content":"把 37 摄氏度转换为华氏度"}],"tools":[{"type":"function","function":{"name":"convert_temperature","description":"将摄氏度转换为华氏度","parameters":{"type":"object","properties":{"celsius":{"type":"number","description":"摄氏温度值"}},"required":["celsius"],"additionalProperties":false}}}],"should_call_tool":true}
```


运行示例：
```python
import os
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    model='qwen3.8-flash',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.getenv('DASHSCOPE_API_KEY'),
    eval_type='openai_api',
    limit=3,
    datasets=['general_fc'],
    dataset_args={
        'general_fc': {
            "local_path": "custom_eval/text/fc",  # 自定义数据集根目录
            "subset_list": ["example"]       # 对应 example.jsonl
        }
    },
)
run_task(task_cfg=task_cfg)
```

### 评测指标说明

general_fc 输出以下指标：
- `count_finish_reason_tool_call`：模型预测调用工具的样本数（`finish_reason == "tool_calls"`）
- `count_successful_tool_call`：在尝试调用的样本中，工具名匹配且参数通过 JSON Schema 校验的样本数
- `schema_accuracy`：在尝试调用的样本中，参数校验通过的比例
- `tool_call_f1`：基于标签 `should_call_tool` 与模型是否调用工具的二分类 F1

本地示例共 3 条，第一、三条要求调用工具。若两次调用的工具名和参数结构都正确，且第二条没有调用，`schema_accuracy` 和 `tool_call_f1` 均为 1。参数符合结构不代表参数值正确，也不能证明工具已经执行。

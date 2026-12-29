# 文生图评测

文生图评测可以检查图片是否符合提示词、文字是否准确以及图像是否符合人类偏好。可连接生成服务或在本地生成图片，也可以[直接给已有图片评分](#score-existing-t2i)。

## 支持的评测数据集

请参考[文档](../../get_started/supported_dataset/aigc.md#aigc评测集)。

## 支持的评测指标

EvalScope框架支持多种评测指标，用户可以根据需求选择合适的指标进行评测。以下是支持的评测指标列表：


| 评估指标        | 项目地址       | 打分范围       | 备注           |
|-----------------|----------------|---------------|---------------|
| `VQAScore`        | [Github](https://github.com/linzhiqiu/t2v_metrics) | [0, 1]（通常）      | 用问答方式评估图文一致性 |
| `CLIPScore`       | [Github](https://github.com/linzhiqiu/t2v_metrics) | [0, 0.3]（通常） | 使用CLIP评估图像与文本的匹配程度 |
| `BLIPv2Score`     | [Github](https://github.com/linzhiqiu/t2v_metrics) | [0, 1]（通常）      | 使用BLIP的ITM评估图像与文本的匹配程度 |
| `PickScore`       | [Github](https://github.com/yuvalkirstain/PickScore) | [0, 0.3]（通常）      | 基于 CLIP 模型的评分系统，预测用户对生成图像的偏好 |
| `HPSv2Score`/`HPSv2.1Score` | [Github](https://github.com/tgxs002/HPSv2) | [0, 0.3]（通常）      | 基于人类偏好的评估指标，在人类偏好数据集（HPD v2）上进行训练 |
| `ImageRewardScore` | [Github](https://github.com/THUDM/ImageReward) | [-3, 1]（通常）      | 一种奖励模型，通过人类反馈训练，反映人类对图片的偏好 |
| `MPS`             | [Github](https://github.com/Kwai-Kolors/MPS) | [0, 15]（通常）      | 快手：一种多维度的偏好评分方法，综合考虑生成图像的多个属性（如逼真度、语义对齐等）来评估其质量 |
| `FGA_BLIP2Score`  | [Github](https://github.com/DYEvaLab/EvalMuse) | 总体 [0, 5]（通常，各维度为[0, 1]） | 字节跳动：用于评估细粒度的生成图像的质量和语义对齐 |
| `ssim`            | 内置 | [-1, 1]（越高越好） | 全参考结构相似性指标，需要提供参考图像 |
| `psnr`            | 内置 | [0, 100]（越高越好） | 全参考峰值信噪比指标，完全相同图像上限为100。需要提供参考图像 |
| `lpips`           | [Github](https://github.com/richzhang/PerceptualSimilarity) | [0, +∞)（越低越好） | 学习型感知相似度指标，需要提供参考图像，并安装`evalscope[aigc]` |
| `CVTGWordAccuracy` / `CVTGNED` / `CLIPScore` | [TextCrafter](https://github.com/NJU-PCALab/TextCrafter) | OCR [0, 1]；CLIPScore [0, 2.5]（越高越好） | CVTG-2K：按参考词数汇总的词匹配准确率和归一化编辑相似度；CLIPScore 遵循官方 OpenAI CLIP ViT-L/14 口径 |
| `LongTextScore` | [X-Omni](https://github.com/X-Omni-Team/X-Omni) | [0, 1]（越高越好） | LongText-Bench：匹配的英文词或中文字符数占参考词或字符总数的比例 |

### 如何选择和解读指标

不同指标回答的问题不同，分数不能跨指标直接比较：

| 评测目标 | 可选指标 | 如何解读 | 常见误读 |
|---------|---------|---------|---------|
| 提示词与图像是否语义一致 | `VQAScore`、`CLIPScore`、`BLIPv2Score` | 关注主体、属性或关系是否与提示词匹配 | 高分不代表构图、清晰度或审美质量一定更好 |
| 图像是否符合人类偏好 | `PickScore`、`HPSv2Score`/`HPSv2.1Score`、`ImageRewardScore`、`MPS` | 反映偏好模型对图像整体质量和提示词对齐的综合判断 | 表中的常见范围是经验范围，不是百分制，也不能在不同指标之间换算 |
| 哪类细节出现问题 | `FGA_BLIP2Score` | 除总体得分外，还可查看对象、属性、颜色、空间关系等细粒度结果 | 只看总体得分可能掩盖某个维度的明显短板 |
| 与指定参考图是否相似 | `ssim`、`psnr`、`lpips` | 需要参考图；`ssim`、`psnr`越高越相似，`lpips`越低越相似 | 参考图相似度高不等于提示词契合度或人类偏好得分高 |

选择指标前应先明确评测问题：关注提示词还原时使用语义一致性指标，关注整体观感时使用偏好指标，有目标参考图时再使用全参考指标。如果需要同时衡量提示词还原和整体观感，可以组合不同类别的指标。比较两个模型时，应保持数据集、提示词、指标及其模型版本、生成参数一致。


## 安装依赖

用户可以通过以下命令安装相关依赖：

```bash
pip install -U 'evalscope[aigc,service]'
```

## OpenAI 兼容的图像生成服务

对于自托管服务，当前支持符合 OpenAI Images API 格式的接口。将 `eval_type` 设为
`text2image`，并传入 API 的基础地址。图像生成任务不填 `eval_type` 时会自动选择 `text2image`；
填 `openai_api` 会在告警后被纠正为 `text2image`，因为 Chat Completions 接口无法生成图像：

```python
from evalscope import TaskConfig, run_task
from evalscope.constants import EvalType, ModelTask

task_cfg = TaskConfig(
    model='YOUR_MODEL_ID',
    model_task=ModelTask.IMAGE_GENERATION,
    eval_type=EvalType.TEXT2IMAGE,
    api_url='http://localhost:8895/v1',
    api_key='EMPTY',
    datasets=['tifa160'],
    limit=1,
    generation_config={
        'height': 1024,
        'width': 1024,
        'timeout': 120,
        'retries': 3,
        'retry_interval': 1,
    },
)

run_task(task_cfg=task_cfg)
```

服务需要接受 `POST /v1/images/generations`，请求字段按 OpenAI 协议使用 `model`、`prompt`、
可选的 `n` 和 `size`。JSON 响应必须包含非空的 `data` 列表。EvalScope 只会评测首个元素，
该元素需提供 `b64_json` 或 HTTP(S) `url`。Base64 数据可以是纯字符串，也可以是
data URI。`api_url` 可以传基础地址、完整的 `/images/generations` 地址，或复制得到的 `/chat/completions`
地址；EvalScope 会在调用 Images API 前统一处理。

返回内容必须能解码为图像；HTML 页面等非图像内容会让该样本直接报错，而不是等到计算指标时才暴露。
`generation_config.retries` 表示 429、5xx 等临时错误的总尝试次数；400、401、403、404、422 等客户端错误
首次失败即抛出，不会重试。未显式设置 `generation_config` 时，服务模式只发送默认的 `size`（`1024x1024`）。
显式设置 `num_inference_steps` 或 `guidance_scale` 后，它们会随请求体发送；仅适用于接受这些非 OpenAI
字段的服务。

`api_key='EMPTY'` 会先读取 `EVALSCOPE_API_KEY`，再读取 `OPENAI_API_KEY`。如果都没有设置，
请求会把 `EMPTY` 作为本地服务的占位密钥。请求默认串行发送，调高 `eval_batch_size` 即为并发请求数。
这一模式暂不支持 DashScope/Model Studio 图像生成 API 等厂商私有协议、使用 `images` 字段的响应、
异步提交后轮询的接口和图像编辑。这些协议需要单独适配。

## 文字渲染评测

[CVTG-2K](../../benchmarks/cvtg_2k.md) 和 [LongText-Bench](../../benchmarks/longtext_bench.md)
用于评估生成图像是否正确呈现提示词要求的文字，默认分别从 ModelScope 的
[evalscope/CVTG-2K](https://modelscope.cn/datasets/evalscope/CVTG-2K) 和
[evalscope/LongText-Bench](https://modelscope.cn/datasets/evalscope/LongText-Bench) 加载。
CVTG 和 CVTG-Style 分别包含 1,002 和 998 条提示词；LongText-Bench 的中英文各有 160 条。

在有 PaddlePaddle wheel 的平台上，使用 Python 3.11 或 3.12 安装 CVTG-2K 的评分依赖：

```bash
pip install 'evalscope[cvtg_2k]'
```

如果在本地运行文生图模型，安装 `evalscope[aigc,cvtg_2k]`，其中也包含 CLIPScore 的可选依赖。
CVTG-2K 的 CLIPScore 遵循官方评估器：使用 OpenAI CLIP ViT-L/14，在提示词前添加 `"A photo depicts "`
前缀，计算余弦相似度并取 `2.5 * max(0, 相似度)`，再对所有图像求平均；首次使用时会下载 CLIP 权重。
缺少 `evalscope[aigc]` 时，CLIPScore 样本会带安装提示被排除，Word Accuracy 和 NED 仍可正常评分。
如需跳过 CLIPScore，可配置 `dataset_args={'cvtg_2k': {'metric_list': ['CVTGWordAccuracy', 'CVTGNED']}}`。

LongText-Bench 通过视觉模型 API 转写图中文字，不需要本地 VLM 权重或加速器。
默认调用 DashScope 的 `qwen3.8-flash`，关闭思考模式。设置 `DASHSCOPE_API_KEY` 后，
无需额外配置 `dataset_args` 即可使用默认评分器。如需覆盖配置：

```python
dataset_args = {
    'longtext_bench': {
        'metric_list': [{'LongTextScore': {
            'model': 'qwen3.8-flash',
            'generation_config': {'extra_body': {'enable_thinking': False}},
        }}],
    },
}
```

将这个 `dataset_args` 传给 `TaskConfig`。使用其他 OpenAI 兼容的视觉模型服务时，显式指定评分器的
`api_url` 和 `api_key`。这些参数属于文字转写服务，顶层的同名参数仍用于图像生成服务。
API 传输失败或输出达到 token 上限时，会从该指标中排除样本。

评分器只负责转写，之后由确定性规则计算文字匹配率。官方使用的转写模型是 Qwen2.5-VL-7B，
改用 `qwen3.8-flash` 等模型可能改变分数，因此应在结果中记录转写模型，不能与官方成绩直接比较。
这个评分器不需要安装 transformers 或其他本地 VLM 推理依赖。

通过 OpenAI 兼容的图像生成服务评测：

```python
from evalscope import TaskConfig, run_task

run_task(TaskConfig(
    model='YOUR_IMAGE_MODEL',
    model_task='image_generation',
    eval_type='text2image',
    api_url='http://localhost:8895/v1',
    api_key='EMPTY',
    datasets=['cvtg_2k', 'longtext_bench'],
    dataset_hub='modelscope',
    limit=1,  # 每个子集取一条；完整评测时移除。
))
```

CVTG 的 Word Accuracy 和 NED 将两个子集的所有参考词合并计分，CLIPScore 则对官方逐图得分取平均。LongText-Bench 在英文内按词、中文内按字符汇总，
总分取中英文得分的平均值。按官方 LongText 多图协议评测时，单独运行 `longtext_bench` 并设置 `repeats=4`。
如果同时评估中英文，而其中一种语言没有有效分数，报告只展示可用的单语结果。
评分失败的样本会从受影响的指标中排除，请同时检查指标样本数和运行摘要。识别成功但没有读出文字的图像按缺失文字计分。
如需用当前评分版本重新评审缓存的图像，请设置 `rerun_review=True`。

## 本地模型评测

以下示例在本地运行 Stable Diffusion XL，只取 `tifa160` 的一条提示词。请先准备支持半精度推理的 GPU。首次运行需要下载生成模型和默认评分模型 PickScore。

```python
from evalscope import TaskConfig, run_task
from evalscope.constants import ModelTask, EvalType

task_cfg = TaskConfig(
    model='stabilityai/stable-diffusion-xl-base-1.0',  # model id on modelscope
    model_task=ModelTask.IMAGE_GENERATION,  # must be IMAGE_GENERATION
    eval_type=EvalType.TEXT2IMAGE,
    model_args={
        'pipeline_cls': 'DiffusionPipeline',
        'use_safetensors': True,
        'variant': 'fp16',
        'torch_dtype': 'float16',
    },
    datasets=['tifa160'],
    limit=1,
    generation_config={
        'height': 1024,
        'width': 1024,
        'num_inference_steps': 50,
        'guidance_scale': 9.0,
    }
)

# 运行评测任务
run_task(task_cfg=task_cfg)
```
### 参数说明
基本参数请参考：[参数说明](../../get_started/parameters.md)。

需要注意的参数如下：
- `model`: 模型ID，支持本地模型和modelscope model id。
- `model_task`: 模型任务类型，必须为`image_generation`。
- `model_args`: 模型加载参数，支持传入模型加载参数，包括：
    - `pipeline_cls`: `diffusers`中的用于加载模型`Pipeline`类，默认为`DiffusionPipeline`。下面的其余参数均为该`Pipeline`的参数，请参考[diffusers文档](https://huggingface.co/docs/diffusers/using-diffusers/loading)。
    - `use_safetensors`: 是否使用安全张量。
    - `variant`: 模型变体。
- `generation_config`: 生成参数，支持传入模型生成参数，具体支持的参数参考对应的`Pipeline`类，一般包括：
    - `height`: 生成图像的高度。
    - `width`: 生成图像的宽度。
    - `num_inference_steps`: 生成图像的推理步数。
    - `guidance_scale`: 生成图像的引导比例。

### 输出结果

在 `outputs/<时间戳>/predictions/` 核对图片与提示词，在 `reports/` 查看 TIFA-160 的 PickScore 和有效样本数。单张图片只能帮你检查流程。比较两个模型时，固定提示词、生成参数和评分模型，在相同样本上比较平均得分。

(score-existing-t2i)=
## 自定义评测

已有图片时，可以跳过生成模型，直接读取文件。评分仍可能下载模型权重并占用显存。先选择一个指标，再根据上面的指标说明决定是否增加其他评分项。

### 自定义数据集评测

将提示词和对应图片保存为 `my_images.jsonl`。把 `image_path` 替换为本机可读的绝对路径。

```json
{"id": 1, "prompt": "A beautiful sunset over the mountains", "image_path": "/path/to/generated/image1.jpg"}
{"id": 2, "prompt": "A futuristic city skyline", "image_path": "/path/to/generated/image2.jpg"}
```

- `id`: 评测数据的唯一标识符。
- `prompt`: 生成图像的提示文本。
- `image_path`: 生成图像的路径。

`ssim`、`psnr`、`lpips`等全参考图像指标会比较`image_path`与参考图像。
使用时，需在每条JSONL记录中添加参考图像字段：

```json
{"id": 1, "prompt": "A red rose", "image_path": "/path/to/pred.jpg", "reference_image_path": "/path/to/ref.jpg"}
```

支持的参考图像字段名：`reference_image_path`、`target_image_path`、`ref_image_path`、`gt_image_path`、
`ground_truth_image_path`，或对应的非`_path`变体（如`reference_image`，用于内存中的图像对象）。
图像会转换为RGB并归一化到[0, 1]，因此默认`data_range=1.0`应保持不变，除非你明确要覆盖归一化后的取值范围。

#### 配置评测任务

`model_id` 用于标记这批图片的来源。示例只计算 PickScore；如果有参考图，可将 `metric_list` 改成 `['ssim', 'psnr']`，并为每条记录补全参考图路径。

```python
from evalscope import TaskConfig, run_task
from evalscope.constants import EvalType, ModelTask

task_cfg = TaskConfig(
    model_id='T2I-Model',
    model_task=ModelTask.IMAGE_GENERATION,
    eval_type=EvalType.TEXT2IMAGE,
    datasets=[
        'general_t2i'
    ],
    dataset_args={
        'general_t2i': {
            'metric_list': ['PickScore'],
            'dataset_id': 'my_images.jsonl',
        }
    }
)

run_task(task_cfg=task_cfg)
```

#### 输出结果

若使用上述两行数据，请确认 `general_t2i` 的报告有两条有效样本，并核对逐条评分中的图片路径。

### 自定义benchmark评测

要用自己的图片评测 EvalMuse，请从 [ModelScope](https://modelscope.cn/datasets/evalscope/T2V-Eval-Prompts/files) 下载 `eval_muse_format.jsonl`。保留每条记录的 `id`、`prompt` 和 `tags`，将 `image_path` 指向该提示词生成的图片。把修改后的清单放到运行目录，按下面的格式检查第一条记录。

```json
{"id":"EvalMuse_1","prompt":"cartoon die cut sticker of hotdog with white border on gray background","tags":["cartoon (attribute)","die cut sticker (object)","hotdog (food)","white (object)","border (object)","gray (color)","background (attribute)"], "image_path":"/path/to/generated/image1.jpg"}
{"id":"EvalMuse_2","prompt":"Fiat 124","tags":["Fiat 124 (object)"], "image_path":"/path/to/generated/image2.jpg"}
```

#### 配置评测任务

配置对应的评测任务，运行如下代码即可：

```python
from evalscope import TaskConfig, run_task
from evalscope.constants import EvalType, ModelTask

task_cfg = TaskConfig(
    model_id='T2I-Model',
    model_task=ModelTask.IMAGE_GENERATION,
    eval_type=EvalType.TEXT2IMAGE,
    datasets=[
        'evalmuse',
    ],
    limit=1,
    dataset_args={
        'evalmuse': {
            'dataset_id': 'eval_muse_format.jsonl',
        }
    }
)

run_task(task_cfg=task_cfg)
```

先用 `limit=1` 核对报告中的图片和标签对应的细项得分，确认使用的是自己的清单后再去掉限制。

如果 EvalMuse 无法为某张图片评分，逐条评分记录会保留错误，该图片不计入报告均值。实际测得的零分仍计入均值。

## 可视化

[启动仪表盘](../../get_started/visualization.md)后，在**评估**中打开报告，选择数据集并进入**样本详情**。将用户消息中的提示词与助手返回的图片逐项对照，再向下滚动查看得分。

下图是模拟样本。提示词要求红帆、蓝色湖面、远山和太阳，检查这些元素是否都出现在画面中。

![对照提示词检查帆船插画中的颜色和物体](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/t2i-zh.webp)

# 图片编辑评测

图片编辑评测回答两个问题：模型有没有按指令修改原图？编辑后的图片是否自然、清晰？下面用 GEdit-Bench 演示如何生成一张图并评分。如果已经有编辑结果，可直接跳到[自定义评测](#existing-images)。

## 支持的评测数据集

请参考[文档](../../get_started/supported_dataset/aigc.md#aigc评测集)，请根据`ImageEditing`标签进行查找。

## 安装依赖

安装评测依赖。示例使用百炼的视觉模型评分，请在当前终端设置密钥。

```bash
pip install -U 'evalscope[aigc,service]'
export DASHSCOPE_API_KEY='<your-api-key>'
```

```{warning}
两种方式都会把图片发送给裁判模型，可能产生费用。每条样本通常有两次请求。语义一致性评审会发送原图、编辑图和指令，感知质量评审只需编辑图和评分提示。请先确认图片和指令允许发送到该服务。
```

## 端到端评测

下面用 Qwen-Image-Edit 处理 `color_alter` 子集的一条中文指令。首次运行会下载权重和数据集。使用 bfloat16 时请为本地模型预留约 60 GB 显存，并把 `cuda:0` 改成要用的 GPU。`limit` 按子集生效，选中 11 个子集且设为 5 时，最多会生成 55 张图片。

```python
import os

from evalscope import TaskConfig, run_task
from evalscope.constants import EvalType, ModelTask

task_config = TaskConfig(
    model='Qwen/Qwen-Image-Edit', # 模型ID 或 本地路径
    model_args={
        'pipeline_cls': 'QwenImageEditPipeline',  #  在diffusers中的pipeline类
        'precision': 'bfloat16',  # 模型精度
        'device_map': 'cuda:0',
    },
    model_task=ModelTask.IMAGE_GENERATION,  # 模型任务类型
    eval_type=EvalType.IMAGE_EDITING,  # 评测任务类型
    generation_config={  # 推理参数
        'true_cfg_scale': 4.0,
        'num_inference_steps': 50,
        'negative_prompt': ' ',
    },
    datasets=['gedit'],  # 使用的benchmark
    dataset_args={
        'gedit': {
            'subset_list': ['color_alter'],
            'extra_params': {
                'language': 'cn', # 使用中文的指令
            }
        }
    },
    eval_batch_size=1,
    limit=1,
    judge={
        'strategy': 'auto',
        'models': {  # 需要配置一个VLM模型用于自动打分
            'model_id': 'qwen3.8-flash',
            'api_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
            'api_key': os.environ['DASHSCOPE_API_KEY'],
            'generation_config': {'temperature': 0.0, 'max_tokens': 4096},
        },
    },
)

run_task(task_config)
```

在 `outputs/<时间戳>/reports/` 查看评分，核对评测子集和有效样本数。`semantic_consistency` 衡量修改是否符合指令，`perceptual_similarity` 反映感知质量，两者都是 0 至 10 分，越高越好。每张图的 `normalized_score` 是这两项得分的几何平均值。例如两项分别为 4 和 9 时，综合得分为 6。

(existing-images)=
## 自定义评测

如果图片已由 ComfyUI 或其他服务生成，可以跳过本地编辑模型。仍需加载 GEdit-Bench 的原图和指令，并调用上面的视觉裁判。

### 数据格式

在 `outputs/example_edit.jsonl` 中每行写一条记录。请把示例 ID 换成 `color_alter` 子集中对应中文指令的 `key`，并填写实际图片路径。

```json
{"id": "replace_with_source_key", "image_path": "images/result.png"}
```

其中：
- `id` 为使用的评测基准中的样本唯一标识ID
- `image_path` 为生成图片的存储路径

相对图片路径以 JSONL 文件所在目录为基准解析。例如，`outputs/example_edit.jsonl` 中的 `"image_path": "images/result.png"` 指向 `outputs/images/result.png`。也支持绝对路径；清单字段名不同时，可通过 `extra_params.id_key` 和 `extra_params.image_key` 指定。

设置 `local_file` 后，只评测清单中有对应 ID 且符合所选语言的样本。空清单不选择任何样本；图片文件不存在时，会在加载清单阶段报错。

### 配置任务

使用如下脚本可以加载本地数据进行评测：

```python
import os

from evalscope import TaskConfig, run_task
from evalscope.constants import EvalType, ModelTask

task_config = TaskConfig(
    model_id='offline-model', # 无需配置model，只需提供自定义的ID
    model_task=ModelTask.IMAGE_GENERATION,  # 模型任务类型
    eval_type=EvalType.IMAGE_EDITING,  # 评测任务类型
    datasets=['gedit'],  # 使用的benchmark
    dataset_args={
        'gedit': {
            'subset_list': ['color_alter'], # 选取评测的子集
            'extra_params': {
                'language': 'cn', # 使用中文的指令
                'local_file': 'outputs/example_edit.jsonl' # 使用本地已经生成的图片
            }
        }
    },
    eval_batch_size=1,
    limit=1,
    judge={
        'strategy': 'auto',
        'models': {  # 需要配置一个VLM模型用于自动打分
            'model_id': 'qwen3.8-flash',
            'api_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
            'api_key': os.environ['DASHSCOPE_API_KEY'],
            'generation_config': {'temperature': 0.0, 'max_tokens': 4096},
        },
    },
)

run_task(task_config)
```

检查 `reviews/` 下逐条评分记录的图片路径是否指向自己的文件。如果选中的样本数为零，核对 ID、子集和语言。

## 可视化

EvalScope框架支持对评测结果进行可视化，用户可以通过以下命令生成可视化报告，方便对比模型的图像编辑效果：

```bash
evalscope service
```

使用文档请参考[可视化文档](../../get_started/visualization.md)。

示例如下：

![image](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/image_edit/scores.png)
*打分分布*

![image](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/image_edit/compare.png)
*效果对比*

# CLIP模型

如果要检查“用文字能否找到图片、用图片能否找到描述”，先跑图文检索。若想比较“先给图片写描述，再按文字检索”的效果，继续第二节。两步都使用下面的本地样本。

运行 `pip install 'evalscope[rag]'` 安装依赖。可在仓库根目录使用[自带的图片和查询](https://github.com/modelscope/evalscope/tree/main/custom_eval/multimodal)，也可以准备五张与示例描述对应的图片，按下方路径存放或改写 `image_path`。相对路径以运行脚本时的工作目录为准。

下面的示例将结果写到 `outputs/clip_demo`，重复运行会覆盖同名文件。需要保留结果时请指定新的 `work_dir`。

## 自定义图文检索数据集

### 1. 准备数据集
准备如下格式的`image_queries.jsonl`(文件名称固定)图文检索数据集：

```{code-block} json
:caption: custom_eval/multimodal/text-image-retrieval/image_queries.jsonl

{"image_path": "custom_eval/multimodal/images/dog.jpg", "query": ["dog"]}
{"image_path": "custom_eval/multimodal/images/AMNH.jpg", "query": ["building"]}
{"image_path": "custom_eval/multimodal/images/tokyo.jpg", "query": ["city", "tokyo"]}
{"image_path": "custom_eval/multimodal/images/tesla.jpg", "query": ["car", "tesla"]}
{"image_path": "custom_eval/multimodal/images/running.jpg", "query": ["man", "running"]}
```
其中：
- `image_path`: 图像路径，支持本地路径。
- `query`: 图文检索的文本描述，支持多个描述，例如 `["dog", "cat"]`。

### 2. 配置评测参数

```python
task_cfg = {
    "work_dir": "outputs/clip_demo",
    "no_timestamp": True,
    "eval_backend": "RAGEval",
    "eval_config": {
        "tool": "clip_benchmark",
        "eval": {
            "models": [
                {
                    "model_name": "AI-ModelScope/chinese-clip-vit-large-patch14-336px",
                }
            ],
            "dataset_name": ["custom"],
            "data_dir": "custom_eval/multimodal/text-image-retrieval",
            "split": "test",
            "batch_size": 128,
            "num_workers": 0,
            "verbose": True,
            "skip_existing": False,
            "limit": 5,
        },
    },
}
```
```{seealso}
[完整参数参考](../../user_guides/backend/rageval_backend/clip_benchmark.md#完整参数参考)
```
其中：
- `dataset_name`: 数据集名称，必须指定为`custom`。
- `data_dir`: 数据集目录，包含 `image_queries.jsonl`文件。

### 3. 运行评测任务

运行下面的代码，即可开始评测：
```python
from evalscope.run import run_task

run_task(task_cfg=task_cfg)
```

`image_retrieval_recall@5` 是每条描述能否在前五名找到对应图片的命中率，`text_retrieval_recall@5` 则检查每张图片能否找到至少一条对应描述。下面仅示意字段。示例只有五张图片，文字搜图必然覆盖全部候选。比较模型前请增加候选图片并调高或移除 `limit`。
```json
{"dataset": "custom", "model": "chinese-clip-vit-large-patch14-336px", "task": "zeroshot_retrieval", "metrics": {"image_retrieval_recall@5": 1.0, "text_retrieval_recall@5": 1.0}}
```

## 图文检索数据转文本检索数据
为方便评测不同的多模态检索方法，本框架支持通过多模态大模型，将图文检索问题转化为文本检索问题，再进行文本检索评测。

### 1. 准备数据集

支持输入的数据集包括[图文检索数据集](../../user_guides/backend/rageval_backend/clip_benchmark.md#支持的数据集)和上文自定义的图文检索数据集。

### 2. 配置评测参数
```python
import os

task_cfg = {
    "work_dir": "outputs/clip_demo",
    "no_timestamp": True,
    "eval_backend": "RAGEval",
    "eval_config": {
        "tool": "clip_benchmark",
        "eval": {
            "models": [
                {
                    "model_name": "internvl2-8b",
                    "api_base": "http://localhost:8008/v1",
                    "api_key": os.getenv("VLM_API_KEY", "EMPTY"),
                    "prompt": "用中文描述这张图片",
                }
            ],
            "dataset_name": ["custom"],
            "data_dir": "custom_eval/multimodal/text-image-retrieval",
            "split": "test",
            "task": "image_caption",
            "batch_size": 2,
            "num_workers": 0,
            "verbose": True,
            "skip_existing": False,
            "limit": 5,
        },
    },
}
```
这一步会把图片发送给支持图像输入的 OpenAI 兼容服务。请先启动本地服务，按实际部署修改以下配置。
- `models`列表中需配置多模态大模型：
    - `model_name`: 多模态大模型名称，例如 `internvl2-8b`。
    - `api_base`: 多模态大模型的API地址，例如 `http://localhost:8008/v1`。
    - `api_key`: 需要鉴权时，请设置环境变量 `VLM_API_KEY`。
    - `prompt`为多模态大模型输入的提示词，例如 `"用中文描述这张图片"`。
- `task`: 评测任务，必须指定为`image_caption`。

### 3. 运行转换任务
```python
from evalscope.run import run_task
run_task(task_cfg=task_cfg)
```

输出中的 `save_path` 指向 `retrieval_data` 目录。`corpus.jsonl` 保存每张图片生成的描述，`queries.jsonl` 保存原来的查询。`qrels/test.tsv` 记录对应关系，例如同一张图片的 `city` 和 `tokyo` 两条查询会指向同一篇描述。

### 4. 执行文本检索任务

文本检索评测需要 `qrels.jsonl`。接着运行以下代码，将制表符分隔的标注转成每行一条记录，并保留原来的文档和查询 ID。若更换模型，请把 `data_dir` 改为实际的 `save_path`。

```python
import csv
import json
from pathlib import Path

data_dir = Path('outputs/clip_demo/internvl2-8b/custom/retrieval_data')
with (data_dir / 'qrels' / 'test.tsv').open(encoding='utf-8') as src, \
        (data_dir / 'qrels.jsonl').open('w', encoding='utf-8') as dst:
    for row in csv.DictReader(src, delimiter='\t'):
        row['score'] = int(row['score'])
        dst.write(json.dumps(row) + '\n')
```

打开[自定义文本检索评测](embedding.md)，直接使用第二步的脚本，把 `custom_tasks` 中的 `data_path` 改成 `outputs/clip_demo/internvl2-8b/custom/retrieval_data`。示例的 5 张图片对应 5 篇描述、8 条查询和 8 条标注。检查首条命中率时，还要核对图片描述是否保留了查询线索。

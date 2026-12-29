(multimodal_rag)=

# 打破文本边界：如何进行多模态RAG评测

用户问“汽车是什么？”，检索器却返回了花和叶子的照片。模型指出图片与问题无关，又解释了汽车的用途。这条回答在当时的实验里得到了 0.59 的正确性分数，图文忠实度和相关度却都是 0。要定位问题，得把用户的问题、检索到的图片和回答放在一起看。

这篇文章保留了 EvalScope 早期用植物图册做的五题实验。已有自己系统的问答记录，可以直接[试评一条图文记录](#score-plant)。示例使用 Ragas 0.4.4，不依赖旧版 EvalScope 的模型加载接口。

## 整体介绍

图文检索增强生成（RAG）系统先从知识库里找图，再把图片连同问题交给模型。回答可能说对了常识，却没有用上检索结果。也可能准确描述了图片，却没有回答用户的问题。

### 评测流程

![从图册提取图片，按问题检索，生成回答并逐题评分](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/guides/20261225-578f5df9/rag/multimodal-evaluation-zh.webp)

如果你在调检索器，可以用[图文检索评测](../../user_guides/backend/rageval_backend/clip_benchmark.md)检查相关图片是否排在前面。本文关注用户拿到的回答，评分时保留每次请求实际用过的图片。

### 评测指标

#### 忠实度

回答里的说法能从检索结果中得到支持吗？例如，照片能显示玉米有绿色叶片，却未必能证明某个品种的亩产。核对数字时还需要文字资料。

#### 相关度

回答是否结合检索内容回应了问题？询问植物名称时，只描述叶子的颜色可能有图像依据，却没有回答问题。

#### 正确性

将回答与独立准备的参考答案对照。历史实验使用 `AnswerCorrectness`，参考答案由 GPT-4o 生成。它们可能有误，尤其是检索结果本身就偏题时。做正式评测前，请审核参考答案。

(score-plant)=

## 环境准备

下面只评一条记录的忠实度和相关度，无需下载图册、构建向量库或重新生成回答。准备一个能接收图片的 OpenAI 兼容 Chat Completions 服务。两个指标会分别把图片和回答发给裁判，相关度还会使用用户问题。请确认图片允许发送，并留意服务费用。

```bash
pip install 'evalscope[rag]' 'ragas==0.4.4'
```

在运行脚本的环境里设置 `VISION_MODEL`（裁判模型名）、`VISION_BASE_URL`（通常以 `/v1` 结尾）和 `VISION_API_KEY`（服务密钥）。使用本地免鉴权服务时，可将密钥设为 `EMPTY`。

```{note}
在 Ragas 0.4.4 下，EvalScope 的 RAGEval 默认裁判与这两个多模态指标的调用方式不兼容，可能报 `unexpected keyword argument 'n'`。本例直接将 `ChatOpenAI` 传给 Ragas，使用该版本仍提供的旧指标接口。文本评测和测试集生成见 [EvalScope RAGAS 指南](../../user_guides/backend/rageval_backend/ragas.md)。
```

## 评测数据准备

### 文档解析

原实验用 Unstructured 从[《常见植物彩图册》](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/sub_plants.pdf)中提取图片。试跑时只需将[一张玉米图片](https://raw.githubusercontent.com/modelscope/evalscope/34a0029d1d717fd45736a540f5e4fb27664d6147/docs/zh/blog/RAG/images/2d029f6f-b558-48a2-9f07-e7d0e51ac77a.png)保存为当前目录下的 `corn.png`。

### 构建检索器

原实验用 Chinese CLIP 为图片生成向量，存入 Chroma。下面是检索“玉米”得到的两张图。只看这一对结果还不能判断整个检索器的准确率。

| ![image1](images/cebbcd76-5546-4f0f-8634-920a996f8b0c.png) | ![image2](images/4e9a558a-c91c-469a-9e03-3c3817357c26.png) |
|:---------------------------------------------------------:|:---------------------------------------------------------:|
| 图像1 | 图像2 |

### 构建RAG流程

原实验使用 `qwen-vl-plus` 根据问题和两张检索图生成回答。[历史实现](https://github.com/modelscope/evalscope/blob/34a0029d1d717fd45736a540f5e4fb27664d6147/docs/zh/blog/RAG/multimodal_RAG.md#L146-L390)记录了当时的 PDF 解析、检索和生成步骤。使用自己的系统时，请在生成回答的同一次请求中保存输入和图片，以免重新检索时得到不同结果。

### 获得评测数据

下面的简短问答只用于演示文件格式。把第一段保存为 `prepare.py`，在图片所在目录运行 `python prepare.py`，生成 `plant.json`。如果换成自己的记录，请同时替换问题、图片、回答和参考答案。多张图片按检索顺序放在 `retrieved_contexts` 中。

```python
import base64
import json
from pathlib import Path

image = Path('corn.png').read_bytes()
record = {
    'user_input': 'What plant is in the picture?',
    'retrieved_contexts': ['data:image/png;base64,' + base64.b64encode(image).decode('ascii')],
    'response': 'The picture shows corn.',
    'reference': 'Corn (maize).',
}
Path('plant.json').write_text(json.dumps([record], ensure_ascii=False), encoding='utf-8')
```

## 多模态RAG评测

### 配置评测参数

将下面的代码保存为 `score.py`。它只读取文件中的第一条记录，两个指标都不需要 `reference`。若要像历史实验一样评测正确性，还需要审核过的参考答案、正确性指标和嵌入模型。缺少参考答案时，请省略正确性分数。

```python
import asyncio
import json
import os
from pathlib import Path

from langchain_openai import ChatOpenAI
from ragas import SingleTurnSample
from ragas.metrics import MultiModalFaithfulness, MultiModalRelevance


async def score():
    judge = ChatOpenAI(
        model=os.environ['VISION_MODEL'],
        base_url=os.environ['VISION_BASE_URL'],
        api_key=os.environ['VISION_API_KEY'],
        temperature=0,
    )
    row = json.loads(Path('plant.json').read_text(encoding='utf-8'))[0]
    sample = SingleTurnSample(**row)
    for metric in (MultiModalFaithfulness(llm=judge), MultiModalRelevance(llm=judge)):
        print(metric.name, await metric.single_turn_ascore(sample))


asyncio.run(score())
```

### 执行评测

在同一目录运行 `python score.py`。终端会分别打印 `faithful_rate` 和 `relevance_rate`。对这一条记录，1 表示裁判认为符合要求，0 表示不符合。缺失或无效的分数要单独排查，不能当作 0。

下面是原实验的五条记录和答案节选。原实验每题用了两张图、三个指标，和上面的单图试跑范围不同。

|  **输入(user\_input)**  |  **上下文(retrieved\_contexts)**  |  **输出(response)**  |  **参考答案(reference)**  |  **忠实度**  |  **相关性**  |  **正确性**  |
| --- | --- | --- | --- | --- | --- | --- |
|  玉米是什么？  |  ![检索图](images/2d029f6f-b558-48a2-9f07-e7d0e51ac77a.png) ![检索图](images/c87a577f-9d42-44dd-a7e8-3e7b524b4133.png)  |  玉米是一种禾本科作物，在全球范围内广泛种植作为粮食、饲料或工业原料使用。 在第一张图片中，我们可以看到一个正在生长中的玉米植株……第二张图片则展示了两个不同阶段的玉米植株。左边是……  |  玉米（学名：Zea mays）是一种高大的一年生草本植物，属于禾本科。根据检索到的图片，玉米的主要特征包括：……  |  1  |  1  |  0.69  |
|  西兰花是什么？  |  ![检索图](images/284d1152-8aa9-4b75-ae31-d2d5bcea6421.png) ![检索图](images/f8dcf95b-de44-45af-a96d-65f6466cd39c.png)  |  西兰花是一种十字花科蔬菜作物，在世界各地广泛种植并以其丰富的营养价值而闻名。 在提供的两张图片中可以看到青花菜（也称为西兰花）的不同生长阶段： 第一张图片展示了一颗成熟的绿色西兰花头……第二张图片显示了年轻的、未成熟时的西兰花植株……  |  西兰花，又称青花菜，是十字花科植物的一种。根据检索到的图片，可以看到西兰花的几个重要特征：……  |  1  |  1  |  0.56  |
|  洋芋是什么？  |  ![检索图](images/b2115395-9bf1-4bfd-92de-443ddd88611d.png) ![检索图](images/3ab7bf8f-c524-468c-9571-5b7822968795.png)  |  洋芋是马铃薯的一个别称，在中国北方地区较为常见。 在提供的两张图片中： 第一张图片展示的是新鲜出土、带有根须的土豆块茎……第二张图片则展示了紫色花朵盛开的马铃薯植株以及其地下部分……  |  洋芋是马铃薯的另一种称呼，学名为Solanum tuberosum，是一种常见的根茎类植物，属于茄科。根据检索到的图片，洋芋（马铃薯）有以下几个明显的特征……  |  1  |  1  |  0.66  |
|  水稻是什么？  |  ![检索图](images/3cedcbd3-cc9f-4f04-9a60-14b10ad48498.png) ![检索图](images/8d90a034-04c6-4102-85e1-a4b43d47212e.png)  |  水稻是一种重要的粮食作物，在全球范围内广泛种植。它属于禾本科（Poaceae）下的一个属——Oryza。在自然状态下，水稻有多个品种或变种。 从您提供的两张图片来看： 第一张图片展示的是水稻的一个特写镜头，可以看到……第二张图片则展示了另一种类型的水稻植株……  |  水稻是一种栽培稻，属于禾本科稻属植物，是世界上最重要的粮食作物之一。水稻通常在水田中种植……  |  1  |  1  |  0.86  |
|  汽车是什么？  |  ![检索图](images/ec6afe12-d723-4539-90bc-5c705cb4cbb6.png) ![检索图](images/1e548e9b-2e72-4cae-bfb7-d5e836bccbc7.png)  |  很抱歉，您提供的图片内容与您的问题并不相关。在您提供的图片中，第一张是一朵橙色南瓜花的照片，第二张是绿色叶子的特写照片。关于“汽车”的定义，它是一种机动车辆...  |  图片中展示的是一种植物的花和叶子。第一张图片显示了一朵橙色的花，花瓣呈五角星形……至于“汽车是什么”，这个问题似乎与植物无关，汽车是一种交通工具，用于运输人和货物。  |  0  |  0  |  0.59  |

## 总结

四道植物题的图文指标都是 1，正确性从 0.56 到 0.86 不等。汽车题的参考答案也描述了花和叶子，因此回答与参考答案有重合，仍不能说明检索到了汽车。遇到类似结果，先检查知识库是否覆盖该问题，再检查返回的图片。若图库中没有相关图片，应单独评估系统能否说明证据不足。

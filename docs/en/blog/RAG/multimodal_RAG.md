(multimodal_rag)=

# Evaluating multimodal RAG with a plant atlas

A user asked “What is a car?” and the retriever returned pictures of a flower and leaves. The model pointed out the mismatch and went on to describe a car. In the original experiment, the answer scored 0.59 for correctness but zero for both faithfulness and relevance. To understand the difference, look at the question, the actual images and the response together.

This article revisits a five-question EvalScope experiment. If you already have responses from your system, [score one example](#score-plant) with Ragas 0.4.4. You can skip the original indexing and generation steps.

## What the scores measure

A multimodal retrieval-augmented generation (RAG) system retrieves images and passes them to a model along with the question. The model may recall a fact without using the retrieved evidence. It can also describe a picture accurately and leave the question unanswered.

### Evaluation workflow

To measure whether relevant images rank highly, use the [image retrieval guide](../../user_guides/backend/rageval_backend/clip_benchmark.md). Here we evaluate the answer the user received, keeping the images that were actually available to the model.

### Metrics

#### Faithfulness

Can the retrieved material support the claims in the answer? A picture may show green corn leaves. A claim about yield per hectare would typically require additional evidence.

#### Relevance

Does the answer address the question in light of the retrieved context? Describing leaf color alone may be faithful to the image while failing to identify the plant.

#### Correctness

Compare the response with an independently prepared reference. The historical experiment used `AnswerCorrectness` with GPT-4o-generated references. Review references before relying on them, especially when retrieval returned unrelated images.

(score-plant)=

## Prepare the environment

This example scores one saved response for faithfulness and relevance. You need an OpenAI-compatible Chat Completions endpoint that accepts images. Both metrics send the image and response to the judge separately. Relevance also uses the question. Check that you can share this data and account for service charges.

```bash
pip install 'evalscope[rag]' 'ragas==0.4.4'
```

Set `VISION_MODEL` to the judge model name, `VISION_BASE_URL` to the service base URL (usually ending in `/v1`) and `VISION_API_KEY` to its key. For a local service without authentication, you can use `EMPTY` as the key.

```{note}
With Ragas 0.4.4, the default judge in EvalScope's RAGEval backend can fail on these two multimodal metrics with `unexpected keyword argument 'n'`. This version-specific example passes `ChatOpenAI` directly to the legacy Ragas metrics. See the [EvalScope RAGAS guide](../../user_guides/backend/rageval_backend/ragas.md) for text evaluation and test set generation.
```

## Prepare a record

The original experiment used Unstructured to extract pictures from a [plant atlas](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/sub_plants.pdf), Chinese CLIP to encode them and Chroma to retrieve two images per question. The generator was `qwen-vl-plus`. The [archived implementation in Chinese](https://github.com/modelscope/evalscope/blob/34a0029d1d717fd45736a540f5e4fb27664d6147/docs/zh/blog/RAG/multimodal_RAG.md#L146-L390) records the original process. For your own system, capture the images during generation. Repeating retrieval later may return a different set.

Save [one corn picture](https://raw.githubusercontent.com/modelscope/evalscope/34a0029d1d717fd45736a540f5e4fb27664d6147/docs/zh/blog/RAG/images/2d029f6f-b558-48a2-9f07-e7d0e51ac77a.png) as `corn.png` in the current directory. Save the following example as `prepare.py` and run `python prepare.py` there. This creates `plant.json` with an illustrative question and answer. When using your own records, replace the question, response, images and reference together. Keep the images in retrieval order in `retrieved_contexts`.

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

## Score the first record

Save the following as `score.py`. It reads only the first record. Neither metric uses `reference`. To evaluate correctness as in the historical experiment, you also need a reviewed reference, a correctness metric and an embedding model. Omit correctness if no reference is available.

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

Run `python score.py` from the same directory. It prints `faithful_rate` and `relevance_rate`. For this one example, 1 means the judge accepted the answer for that criterion and 0 means it did not. Investigate missing or invalid scores separately.

## Interpret the historical results

The [original records and images](https://github.com/modelscope/evalscope/blob/34a0029d1d717fd45736a540f5e4fb27664d6147/docs/zh/blog/RAG/multimodal_RAG.md#L483-L491) used two images per question and three metrics. The table summarizes the Chinese responses from that experiment. The single-image script above computes only the first two metrics.

| Question topic | Response summary | Faithfulness | Relevance | Correctness |
| --- | --- | ---: | ---: | ---: |
| Corn | Identifies the crop and describes different growth stages. | 1 | 1 | 0.69 |
| Broccoli | Describes the vegetable and its development. | 1 | 1 | 0.56 |
| Potato | Identifies the tubers and describes a flowering plant. | 1 | 1 | 0.66 |
| Rice | Describes rice as a cereal crop. | 1 | 1 | 0.86 |
| Car | Notes the mismatch, describes the flower and leaves, then defines a car. | 0 | 0 | 0.59 |

The car reference also describes a flower and leaves. Some overlap with that reference does not establish successful retrieval. Check whether the collection covers the question and which pictures came back. If no relevant image exists, evaluate whether the system tells the user that the evidence is missing.

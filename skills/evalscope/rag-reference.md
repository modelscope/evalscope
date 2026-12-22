# RAG and retrieval quality

Install `'evalscope[rag]'`. Use `RAGEval` for quality metrics. Use [perf](perf-reference.md) for embedding or reranking latency.

The JSON blocks below are **backend configurations**. Save one as `backend.json`. Check it without starting a model:

```bash
evalscope eval --eval-backend RAGEval --eval-config backend.json --dry-run
```

Remove `--dry-run` to execute. In Python, pass the same object as `eval_config` to
`TaskConfig(eval_backend='RAGEval', eval_config=config)` and call `run_task`.
Use an environment variable when supplying real API keys in Python. Avoid committing credentials in configuration files.

## MTEB

For retrieval, choose the task and corpus before selecting an encoder. The following small ModelScope run uses a local or downloadable model.

```json
{
  "tool": "MTEB",
  "models": [
    {"model_name_or_path": "AI-ModelScope/m3e-base", "encode_kwargs": {"batch_size": 32}}
  ],
  "eval": {"task_names": ["T2Retrieval"], "top_k": 10, "limits": 100, "overwrite_results": false}
}
```

- The keys are `models` and `eval.task_names`. A small `limits` value can reduce both query and candidate counts.
  Remove it for a full run and compare only equivalent corpora.
- For an embedding API, replace the encoder with a model entry containing `model_name`, `api_base`,
  `api_key` and, when required, `dimensions`. Set `encode_kwargs.batch_size` within provider limits.
- For two-stage retrieval, put the encoder first and append a second model with `is_cross_encoder: true`.
  Report the candidate depth (`top_k`) with the reranker score.

See [MTEB](https://evalscope.readthedocs.io/en/latest/user_guides/backend/rageval_backend/mteb.html) for task lists, custom data and API settings.

## RAGAS

Supply the RAG system’s own answers and retrieved passages. The input file is a JSON array of objects with
`user_input`, `response`, `retrieved_contexts` (a list of strings) and `reference` for metrics that require a reference.

```json
{
  "tool": "RAGAS",
  "eval": {
    "testset_file": "outputs/rag_predictions.json",
    "critic_llm": {"model_name": "qwen3.8-flash", "api_base": "http://127.0.0.1:8000/v1", "api_key": "EMPTY"},
    "embeddings": {"provider": "openai", "model_name_or_path": "embedding-model", "api_base": "http://127.0.0.1:8001/v1", "api_key": "EMPTY"},
    "metrics": ["Faithfulness", "ContextPrecision"],
    "raise_exceptions": true
  }
}
```

Replace the example endpoints and models. `EMPTY` assumes a local service without authentication.
The critic must support structured output. The configuration requires `embeddings` even for metrics that do not call it.
Use a working embedding service for `AnswerRelevancy` or `AnswerCorrectness`.

`Faithfulness` checks whether the retrieved passages support the answer. `ContextPrecision` checks their ranking.
If starting from source documents, use `testset_generation` with `docs`, `test_size`, `output_file`, `generator_llm`
and `embeddings`. Run the target pipeline on the generated questions before evaluating its answers.
See [RAGAS](https://evalscope.readthedocs.io/en/latest/user_guides/backend/rageval_backend/ragas.html).

## CLIP and captioning

```json
{
  "tool": "clip_benchmark",
  "eval": {
    "models": [{"model_name": "AI-ModelScope/chinese-clip-vit-large-patch14-336px"}],
    "dataset_name": ["muge"],
    "task": "zeroshot_retrieval",
    "split": "test",
    "batch_size": 2,
    "limit": 10
  }
}
```

Here `models` lives inside `eval`. Use `zeroshot_retrieval` for image/text retrieval or `zeroshot_classification`
for classification. For an API vision-language model, use `image_caption` with `api_base`, `model_name` and a prompt.
See [CLIP benchmark](https://evalscope.readthedocs.io/en/latest/user_guides/backend/rageval_backend/clip_benchmark.html) for supported datasets.

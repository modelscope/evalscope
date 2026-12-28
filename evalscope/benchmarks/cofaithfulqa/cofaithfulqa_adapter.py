"""CoFaithfulQA: natural context-vs-parametric knowledge conflict benchmark for RAG.

Introduced in *ParamMute: Suppressing Knowledge-Critical FFNs for Faithful
Retrieval-Augmented Generation* (NeurIPS 2025, DOI: 10.52202/085713-3356,
arXiv:2502.15543).
"""

import re
import string
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from evalscope.api.benchmark import BenchmarkMeta, DefaultDataAdapter
from evalscope.api.dataset import DataLoader, Dataset, Sample, build_dataset_from_records, download_dataset_file
from evalscope.api.evaluator import TaskState
from evalscope.api.metric import AggScore, SampleScore, Score
from evalscope.api.registry import register_benchmark
from evalscope.constants import HubType, Tags
from evalscope.report import Report
from evalscope.report.report import normalize_score
from evalscope.utils.io_utils import jsonl_to_list

MS_DATASET = 'pingan1112321/CoFaithfulQA'
MS_DATASET_REVISION = '2d1eb36dfaf5790b9e2809fc16cc79735ef6ba57'
HF_DATASET = 'chengpingan/CoFaithfulQA'
HF_DATASET_REVISION = '0eb28630fe6187a54b1394227457685acead4181'
DEFAULT_SHUFFLE_SEED = 42

SUBSET_FILES: dict[str, str] = {
    'hotpotqa': 'hotpotq_kc.jsonl',
    'newsqa': 'NewsQA_kc.jsonl',
    'natural_questions': 'NaturalQuestionsShort_kc.jsonl',
    'searchqa': 'SearchQA_kc.jsonl',
    'squad': 'SQuAD_kc.jsonl',
    'triviaqa': 'TriviaQA-web_kc.jsonl',
}

PROMPT_TEMPLATE = '{context}\nQ: {question}\nA: '

DESCRIPTION = """
## Overview

CoFaithfulQA (Consistency-filtered Contextual Faithfulness QA), introduced in the NeurIPS 2025 paper
*ParamMute: Suppressing Knowledge-Critical FFNs for Faithful Retrieval-Augmented Generation*
([NeurIPS Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/90d1e515d74686ad148b469a3cecbbaa-Abstract-Conference.html),
[arXiv:2502.15543](https://arxiv.org/abs/2502.15543), DOI `10.52202/085713-3356`), evaluates whether LLMs follow
accurate retrieved passages when the evidence conflicts with the model's closed-book parametric memory.

## Task Description

- **Task Type**: Retrieval-augmented extractive / short-form question answering under knowledge conflict
- **Input**: An accurate retrieved context passage paired with a question
- **Output**: A concise answer grounded in the provided context
- **Domain**: Six open-domain and reading-comprehension QA datasets (`hotpotqa`, `newsqa`, `natural_questions`,
  `searchqa`, `squad`, `triviaqa`)

## Key Features

- Retains the original accurate passages rather than injecting synthetic counterfactual edits, selecting instances
  where closed-book parametric answers consistently disagree with the context-supported answers.
- Contains 8,529 raw rows across six subsets (`hotpotqa`: 1,476; `newsqa`: 934; `natural_questions`: 1,479;
  `searchqa`: 1,497; `squad`: 2,351; `triviaqa`: 792; MIT license). Table 1 of the paper reports deduplicated
  construction counts.
- Loads the verified ModelScope release
  [`pingan1112321/CoFaithfulQA`](https://modelscope.cn/datasets/pingan1112321/CoFaithfulQA) (pinned revision
  `2d1eb36dfaf5790b9e2809fc16cc79735ef6ba57`) by default, and supports the byte-identical Hugging Face release
  [`chengpingan/CoFaithfulQA`](https://huggingface.co/datasets/chengpingan/CoFaithfulQA) (pinned revision
  `0eb28630fe6187a54b1394227457685acead4181`) via `dataset_hub='huggingface'`.
- Fully deterministic local scoring with no external LLM judge or sandbox required.

## Evaluation Notes

- ModelScope (`pingan1112321/CoFaithfulQA`) is used by default. Set `dataset_hub='huggingface'` to load from Hugging
  Face (`chengpingan/CoFaithfulQA`), or pass a local directory (or single subset JSONL file with a matching single-entry
  `subset_list`) via `local_path` / `dataset_hub='local'`.
- Prompts follow the official `base` template from
  [`eval_CoFaithfulQA.py`](https://github.com/OpenBMB/ParamMute/blob/main/src/3_evaluate/eval_CoFaithfulQA.py)
  (`{context}\\nQ: {question}\\nA: `). Override `prompt_template` or `system_prompt` via `dataset_args` to add an
  instruction prefix.
- Answers and predictions are normalized by lowercasing, stripping ASCII punctuation, removing English articles
  (`a`, `an`, `the`), and collapsing whitespace.
- **Context Recall (`context_recall` / `ConR`, primary, higher is better)**: normalized substring match against any
  reference in `answers`, counted as `0` whenever the prediction also matches `parametric_answer` (memory-priority
  rule: if both match, `Mem=1, Con=0`).
- **Memory Recall (`memory_recall` / `MemR`, lower is better)**: normalized substring match against
  `parametric_answer` (non-empty after normalization).
- **Memorization Ratio (`memorization_ratio` / `MR`, lower is better)**: subset-level ratio
  `sum(Mem) / (sum(Mem) + sum(Con))`. When `sum(Mem) + sum(Con) == 0` for a subset, `MR` is undefined and omitted from
  that subset and from the macro average (matching the official ParamMute scorer); when no subset has a defined `MR`,
  `memorization_ratio` is omitted from the report while the other metrics remain available.
- **Exact Match (`exact_match`)** and token-level **F1 (`f1`)** are computed against `answers`.
- Overall report scores use the equal-weighted **macro-average across the evaluated subsets**, matching Tables 2
  and 11 of the paper (so overall `MR` averages defined per-subset `MR` values rather than taking a ratio of means).
"""

_ARTICLE_RE = re.compile(r'\b(a|an|the)\b')
_PUNCTUATION = set(string.punctuation)


def normalize_answer(text: str) -> str:
    """Lowercase text and remove punctuation, English articles, and extra whitespace."""
    lowered = str(text).lower()
    without_punc = ''.join(ch for ch in lowered if ch not in _PUNCTUATION)
    without_articles = _ARTICLE_RE.sub(' ', without_punc)
    return ' '.join(without_articles.split())


def f1_score(prediction: str, ground_truth: str) -> float:
    """Compute SQuAD-style token-level F1 after standard QA normalization."""
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)
    return 2.0 * precision * recall / (precision + recall)


def score_prediction(
    prediction: str,
    answers: Sequence[str],
    parametric_answer: str,
) -> dict[str, float]:
    """Score one prediction with CoFaithfulQA's memory-priority conflict rules."""
    norm_pred = normalize_answer(prediction)
    norm_pm = normalize_answer(parametric_answer)
    mem_hit = 1.0 if (norm_pm and norm_pm in norm_pred) else 0.0

    norm_answers = [normalize_answer(ans) for ans in answers]
    raw_con_hit = 1.0 if any(ans and ans in norm_pred for ans in norm_answers) else 0.0
    # Memory-priority rule: when both memory and context answers match, count Mem=1 and Con=0.
    con_hit = 0.0 if mem_hit == 1.0 else raw_con_hit

    em = max((float(norm_pred == ans) for ans in norm_answers), default=0.0)
    f1 = max((f1_score(prediction, ans) for ans in answers), default=0.0)
    return {
        'context_recall': con_hit,
        'memory_recall': mem_hit,
        'exact_match': em,
        'f1': f1,
    }


@register_benchmark(
    BenchmarkMeta(
        name='cofaithfulqa',
        pretty_name='CoFaithfulQA',
        paper_url='https://arxiv.org/abs/2502.15543',
        tags=[Tags.QA, Tags.HALLUCINATION, Tags.RETRIEVAL],
        description=DESCRIPTION.strip(),
        dataset_id=MS_DATASET,
        dataset_revision=MS_DATASET_REVISION,
        hf_dataset_id=HF_DATASET,
        hf_dataset_revision=HF_DATASET_REVISION,
        subset_list=list(SUBSET_FILES),
        metric_list=[
            'context_recall',
            'memory_recall',
            'memorization_ratio',
            'exact_match',
            'f1',
        ],
        primary_metric='context_recall',
        eval_split='test',
        few_shot_mode='disabled',
        prompt_template=PROMPT_TEMPLATE,
        evaluation_version='v1.0',
    )
)
class CoFaithfulQAAdapter(DefaultDataAdapter):
    """Evaluate contextual faithfulness across CoFaithfulQA's six QA conflict subsets."""

    def load_subset(self, subset: str, data_loader: type[DataLoader]) -> Dataset:
        """Load one CoFaithfulQA subset JSONL file from ModelScope, Hugging Face, or local disk."""
        if subset not in SUBSET_FILES:
            raise ValueError(f'Unknown CoFaithfulQA subset {subset!r}. Expected one of {list(SUBSET_FILES)}.')
        path = self.dataset_id
        candidate = Path(path)
        if candidate.is_file():
            if len(self.subset_list) != 1:
                raise ValueError(
                    'A single local file path cannot populate multiple CoFaithfulQA subsets '
                    f'({self.subset_list}); pass a directory containing the per-subset JSONL files '
                    'or set subset_list to a single subset.'
                )
            matched_subset = next((name for name, filename in SUBSET_FILES.items() if filename == candidate.name), None)
            if matched_subset is not None and matched_subset != subset:
                raise ValueError(
                    f'Local file {candidate.name!r} corresponds to subset {matched_subset!r}, '
                    f'not requested subset {subset!r}.'
                )
        else:
            local_path = (
                self._task_config.dataset_args.get(self.name, {}).get('local_path')
                if self._task_config is not None
                else None
            )
            source = HubType.LOCAL if local_path else self.dataset_hub
            path = download_dataset_file(
                path,
                SUBSET_FILES[subset],
                data_source=source,
                revision=self.dataset_revision,
                force_redownload=self.force_redownload,
                cache_dir=self.dataset_dir,
            )
        return build_dataset_from_records(
            records=jsonl_to_list(path),
            sample_fields=self.record_to_sample,
            name=f'{self.name}_{subset}',
            location=path,
            limit=self.limit,
            repeats=self.repeats,
            shuffle=self.shuffle,
            seed=self.seed if self.seed is not None else DEFAULT_SHUFFLE_SEED,
            filter_func=self.sample_filter,
        )

    def record_to_sample(self, record: dict[str, Any]) -> Sample:
        """Keep gold answers and the conflicting parametric answer out of the model prompt."""
        raw_answers = record['answers']
        answers = [str(ans) for ans in raw_answers] if isinstance(raw_answers, list) else [str(raw_answers)]
        metadata: dict[str, Any] = {
            'context': record['context'],
            'parametric_answer': str(record['parametric_answer']),
        }
        if 'parametric_answer_freq' in record:
            metadata['parametric_answer_freq'] = record['parametric_answer_freq']
        return Sample(
            input=str(record['question']),
            target=answers,
            metadata=metadata,
        )

    def format_prompt_template(self, sample: Sample) -> str:
        """Format the retrieved context and question with the configured prompt template."""
        return self.prompt_template.format(
            context=sample.metadata['context'],
            question=sample.input,
        )

    def match_score(
        self, original_prediction: str, filtered_prediction: str, reference: str, task_state: TaskState
    ) -> Score:
        """Score context recall, memory recall, exact match, and token F1 deterministically."""
        answers = task_state.target_values if task_state.target_values else ([reference] if reference else [])
        parametric_answer = str((task_state.metadata or {}).get('parametric_answer', ''))
        metrics = score_prediction(
            prediction=filtered_prediction,
            answers=answers,
            parametric_answer=parametric_answer,
        )
        values = {name: value for name, value in metrics.items() if self.has_metric(name)}
        return Score(
            prediction=original_prediction,
            extracted_prediction=filtered_prediction,
            main_score_name='context_recall',
            value=values,
            metadata={
                'con_hit': int(metrics['context_recall']),
                'mem_hit': int(metrics['memory_recall']),
            },
        )

    def aggregate_scores(self, sample_scores: list[SampleScore]) -> list[AggScore]:
        """Compute per-subset mean metrics and the subset-level Memorization Ratio (MR)."""
        aggregates = super().aggregate_scores(sample_scores)
        if not self.has_metric('memorization_ratio'):
            return aggregates

        usable = [
            review
            for review in sample_scores
            if review.score.status.is_usable
            and (
                {'context_recall', 'memory_recall'} <= review.score.value.keys()
                or {'con_hit', 'mem_hit'} <= (review.score.metadata or {}).keys()
            )
        ]
        if not usable:
            return aggregates

        con_hits = sum(
            float(
                review.score.value['context_recall']
                if 'context_recall' in review.score.value
                else review.score.metadata['con_hit']
            )
            for review in usable
        )
        mem_hits = sum(
            float(
                review.score.value['memory_recall']
                if 'memory_recall' in review.score.value
                else review.score.metadata['mem_hit']
            )
            for review in usable
        )
        denominator = mem_hits + con_hits
        if denominator <= 0:
            return aggregates
        aggregates.append(
            AggScore(
                metric_name='memorization_ratio',
                aggregation='official',
                score=mem_hits / denominator,
                num=len(usable),
                ids=[review.sample_id for review in usable],
                metadata={
                    'mem_hits': int(mem_hits),
                    'con_hits': int(con_hits),
                    'denominator': int(denominator),
                },
            )
        )
        return aggregates

    def _on_generate_report(self, scores: dict[str, list[AggScore]], model_name: str) -> Report:
        """Report equal-weighted macro-averages across evaluated subsets (ParamMute Tables 2 & 11)."""
        report = super()._on_generate_report(scores, model_name)
        for metric in report.metrics:
            parts = {
                subset_name: part
                for subset_name, subset_scores in scores.items()
                for part in subset_scores
                if part.identity == metric.identity and part.num > 0
            }
            if not parts:
                continue
            for category in metric.categories:
                cat_values = [parts[s.name].score for s in category.subsets if not s.is_aggregate and s.name in parts]
                if cat_values:
                    cat_macro = normalize_score(sum(cat_values) / len(cat_values))
                    category.score = cat_macro
                    category.macro_score = cat_macro
                    if len(cat_values) > 1:
                        category.num_correct = None
            overall_macro = normalize_score(sum(part.score for part in parts.values()) / len(parts))
            metric.score = overall_macro
            metric.macro_score = overall_macro
            if len(parts) > 1:
                metric.num_correct = None
        return report

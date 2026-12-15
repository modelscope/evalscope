from typing import Any, Dict, List

from evalscope.api.benchmark import BenchmarkMeta, DefaultDataAdapter
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.messages import ChatMessageUser, ContentText
from evalscope.api.metric import AggScore, SampleScore, Score
from evalscope.api.registry import register_benchmark
from evalscope.constants import ScoreStatus, Tags
from evalscope.utils.import_utils import check_import
from evalscope.utils.logger import get_logger

logger = get_logger()

PROMPT_TEMPLATE = """
Translate the following {source_language} sentence into {target_language}:

{source_language}: {source_text}
{target_language}:
""".strip()

LANGUAGE_PAIRS = [
    'en-ar_eg',
    'en-ar_sa',
    'en-bg_bg',
    'en-bn_in',
    'en-ca_es',
    'en-cs_cz',
    'en-da_dk',
    'en-de_de',
    'en-el_gr',
    'en-es_mx',
    'en-et_ee',
    'en-fa_ir',
    'en-fi_fi',
    'en-fil_ph',
    'en-fr_ca',
    'en-fr_fr',
    'en-gu_in',
    'en-he_il',
    'en-hi_in',
    'en-hr_hr',
    'en-hu_hu',
    'en-id_id',
    'en-is_is',
    'en-it_it',
    'en-ja_jp',
    'en-kn_in',
    'en-ko_kr',
    'en-lt_lt',
    'en-lv_lv',
    'en-ml_in',
    'en-mr_in',
    'en-nl_nl',
    'en-no_no',
    'en-pa_in',
    'en-pl_pl',
    'en-pt_br',
    'en-pt_pt',
    'en-ro_ro',
    'en-ru_ru',
    'en-sk_sk',
    'en-sl_si',
    'en-sr_rs',
    'en-sv_se',
    'en-sw_ke',
    'en-sw_tz',
    'en-ta_in',
    'en-te_in',
    'en-th_th',
    'en-tr_tr',
    'en-uk_ua',
    'en-ur_pk',
    'en-vi_vn',
    'en-zh_cn',
    'en-zh_tw',
    'en-zu_za',
]

LANGUAGE_BY_CODE = {
    'ar_eg': 'arabic',
    'ar_sa': 'arabic',
    'bg_bg': 'bulgarian',
    'bn_bd': 'bengali',
    'bn_in': 'bengali',
    'ca_es': 'catalan',
    'cs_cz': 'czech',
    'da_dk': 'danish',
    'de_de': 'german',
    'el_gr': 'greek',
    'es_mx': 'spanish',
    'et_ee': 'estonian',
    'fa_ir': 'farsi',
    'fi_fi': 'finnish',
    'fil_ph': 'filipino',
    'fr_ca': 'french',
    'fr_fr': 'french',
    'gu_in': 'gujarati',
    'he_il': 'hebrew',
    'hi_in': 'hindi',
    'hr_hr': 'croatian',
    'hu_hu': 'hungarian',
    'id_id': 'indonesian',
    'is_is': 'icelandic',
    'it_it': 'italian',
    'ja_jp': 'japanese',
    'kn_in': 'kannada',
    'ko_kr': 'korean',
    'lt_lt': 'lithuanian',
    'lv_lv': 'latvian',
    'ml_in': 'malayalam',
    'mr_in': 'marathi',
    'nl_nl': 'dutch',
    'no_no': 'norwegian',
    'pa_in': 'punjabi',
    'pl_pl': 'polish',
    'pt_br': 'portuguese',
    'pt_pt': 'portuguese',
    'ro_ro': 'romanian',
    'ru_ru': 'russian',
    'sk_sk': 'slovak',
    'sl_si': 'slovenian',
    'sr_rs': 'serbian',
    'sv_se': 'swedish',
    'sw_ke': 'swahili',
    'sw_tz': 'swahili',
    'ta_in': 'tamil',
    'te_in': 'telugu',
    'th_th': 'thai',
    'tr_tr': 'turkish',
    'uk_ua': 'ukrainian',
    'ur_pk': 'urdu',
    'vi_vn': 'vietnamese',
    'zh_cn': 'mandarin',
    'zh_tw': 'mandarin',
    'zu_za': 'zulu',
    'en': 'english',
}


@register_benchmark(
    BenchmarkMeta(
        name='wmt24pp',
        evaluation_version='v1.3',
        pretty_name='WMT2024++',
        dataset_id='extraordinarylab/wmt24pp',
        hf_dataset_id='extraordinarylab/wmt24pp',
        tags=[Tags.MULTI_LINGUAL, Tags.MT],
        description="""
## Overview

WMT2024++ is a comprehensive machine translation benchmark based on the WMT 2024 news translation task. It supports 54 language pairs with English as the source language, enabling evaluation of translation quality across diverse target languages.

## Task Description

- **Task Type**: Machine Translation
- **Input**: Source text in English with translation prompt
- **Output**: Translated text in the target language
- **Language Pairs**: 54 pairs (English to 54 target languages)

## Key Features

- Extensive multilingual coverage (54 target languages)
- News domain text for real-world applicability
- Multiple evaluation metrics (BLEU, BERTScore, COMET)
- Standardized prompt template for consistent evaluation
- Supports batch scoring for efficiency

## Evaluation Notes

- Default configuration uses **0-shot** evaluation
- Metrics: **BLEU**, **BERTScore** (XLM-RoBERTa), **COMET** (wmt22-comet-da)
- Evaluates on **test** split
- Language-specific normalization applied
- COMET metric requires `unbabel-comet` package
- Subsets represent individual language pairs (e.g., `en-zh_cn`, `en-de_de`)
""",
        subset_list=LANGUAGE_PAIRS,
        eval_split='test',
        metric_list=[
            {'bleu': {}},
            {'bert_score': {'model_id_or_path': 'AI-ModelScope/xlm-roberta-large', 'model_type': 'xlm-roberta-large'}},
            {
                'comet': {
                    'model_id_or_path': 'evalscope/wmt22-comet-da',
                }
            },
        ],
        primary_metric='comet',
        few_shot_num=0,
        prompt_template=PROMPT_TEMPLATE,
    )
)
class WMT24PPAdapter(DefaultDataAdapter):
    def __init__(self, **kwargs: Any) -> None:
        """Initialize adapter and configure dataset subsets."""
        super().__init__(**kwargs)
        self.reformat_subset = True
        self.use_batch_scoring = True  # Enable batch scoring

        # Replace dict-style check with list[dict]-aware check
        if self.has_metric('comet'):
            check_import('comet', extra='wmt', raise_error=True, feature_name='COMETScore Metric')

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        """
        Convert a data record to a Sample object.
        """
        source_text = str(record['source'])
        target_text = str(record['target'])
        language_pair = str(record['language_pair'])
        source_language, target_language = language_pair.split('-')

        # Format the generation prompt with the text
        input_prompt = self.prompt_template.format(
            source_text=source_text,
            source_language=LANGUAGE_BY_CODE[source_language],
            target_language=LANGUAGE_BY_CODE[target_language],
        )

        # Create content list for the input
        content_list = [ContentText(text=input_prompt)]

        return Sample(
            input=[ChatMessageUser(content=content_list)],
            target=target_text,
            subset_key=language_pair,
            metadata={
                'source_text': source_text,
                'target_text': target_text,
                'source_language': source_language,
                'target_language': target_language,
            },
        )

    def match_score(
        self,
        original_prediction: str,
        filtered_prediction: str,
        reference: str,
        task_state: TaskState,
    ) -> Score:
        """Compute per-sample translation metrics."""
        score = Score(prediction=original_prediction, extracted_prediction=filtered_prediction)
        if self.has_metric('bleu'):
            self._score_bleu(score, filtered_prediction, reference)
        return score

    @staticmethod
    def _record_failure(score: Score, name: str, error: Exception) -> None:
        if score.metadata is None:
            score.metadata = {}
        score.metadata.setdefault('metric_errors', {})[name] = f'{type(error).__name__}: {error}'
        score.status = ScoreStatus.DEGRADED if score.value else ScoreStatus.EXCLUDED

    def _score_bleu(self, score: Score, prediction: str, reference: str) -> None:
        try:
            from evalscope.metrics.utils.functions import sentence_bleu_scores, tokenize_for_bleu

            hyp = tokenize_for_bleu(prediction)
            ref = tokenize_for_bleu(reference)
            stats = self._bleu_stats(hyp, ref)
            score.value.update(sentence_bleu_scores(hyp, ref))
            if score.metadata is None:
                score.metadata = {}
            score.metadata['bleu_stats'] = stats
        except Exception as exc:
            logger.warning(f'[WMT24PPAdapter] BLEU calculation failed: {exc}')
            self._record_failure(score, 'bleu', exc)

    @staticmethod
    def _bleu_stats(prediction: list[str], reference: list[str]) -> list[int]:
        from sacrebleu.metrics import BLEU

        segment = BLEU(tokenize='none', force=True).corpus_score([' '.join(prediction)], [[' '.join(reference)]])
        return [segment.sys_len, segment.ref_len, *segment.counts, *segment.totals]

    def aggregate_scores(self, sample_scores: List[SampleScore]) -> List[AggScore]:
        """Pool BLEU counts and apply one brevity penalty per language pair."""
        aggregates = super().aggregate_scores(sample_scores)
        bleu_metrics = [a for a in aggregates if a.metric_name == 'bleu' and a.aggregation == 'mean']
        if not bleu_metrics or self.aggregation != 'mean':
            return aggregates

        from sacrebleu.metrics import BLEU

        from evalscope.metrics.utils.functions import tokenize_for_bleu

        stats = []
        ids = []
        for review in sample_scores:
            if not review.score.status.is_usable or 'bleu-4' not in review.score.value:
                continue
            counts = (review.score.metadata or {}).get('bleu_stats')
            if counts is None:
                # Pre-v1.3 native reviews store both segments, but not their n-gram counts.
                counts = self._bleu_stats(
                    tokenize_for_bleu(review.score.extracted_prediction or ''),
                    tokenize_for_bleu(review.sample_metadata['target_text']),
                )
            stats.append(counts)
            ids.append(review.sample_id)
        if not stats:
            return [a for a in aggregates if a not in bleu_metrics]

        sys_len, ref_len, *ngrams = map(sum, zip(*stats, strict=True))
        for metric in bleu_metrics:
            bleu = BLEU.compute_bleu(
                ngrams[:4],
                ngrams[4:],
                sys_len,
                ref_len,
                smooth_method='exp',
                max_ngram_order=metric.dimensions['ngram'],
            )
            metric.score = min(1.0, bleu.score / 100)
            metric.aggregation = 'corpus'
            metric.num = len(ids)
            metric.ids = ids
            metric.num_correct = None
        return aggregates

    def batch_calculate_metrics(
        self, task_states: List[TaskState], sample_scores: List[SampleScore]
    ) -> List[SampleScore]:
        """Refine the preliminary scores in place so cached reviews retain per-metric failures."""
        if len(task_states) != len(sample_scores):
            raise ValueError('Batch scores length must match task states length.')
        predictions = [self.filter_prediction(state.output.completion, state) for state in task_states]
        self._refine_batch([s.score for s in sample_scores], predictions, [s.target for s in task_states], task_states)
        return sample_scores

    def batch_match_score(
        self,
        original_predictions: List[str],
        filtered_predictions: List[str],
        references: List[str],
        task_states: List[TaskState],
    ) -> List[Score]:
        """Compute all requested metrics for callers without preliminary scores."""
        scores = [
            Score(prediction=original, extracted_prediction=filtered)
            for original, filtered in zip(original_predictions, filtered_predictions, strict=True)
        ]
        self._refine_batch(scores, filtered_predictions, references, task_states)
        return scores

    def _refine_batch(
        self, scores: List[Score], predictions: List[str], references: List[str], task_states: List[TaskState]
    ) -> None:
        if not scores:
            return
        if self.has_metric('bleu'):
            for score, pred, ref in zip(scores, predictions, references, strict=True):
                if self.use_llm_judge:
                    # Judge recall can replace a preliminary BLEU value with its verdict.
                    for n in range(1, 5):
                        score.value.pop(f'bleu-{n}', None)
                if 'bleu-4' not in score.value and 'bleu' not in (score.metadata or {}).get('metric_errors', {}):
                    self._score_bleu(score, pred, ref)

        for metric in ('bert_score', 'comet'):
            if not self.has_metric(metric):
                continue
            try:
                if metric == 'bert_score':
                    from evalscope.metrics.nlp.metrics import BertScore

                    values = BertScore(**self.get_metric_args(metric)).apply(predictions, references)
                else:
                    from evalscope.metrics.nlp.metrics import COMETScore

                    data = [
                        {'src': st.metadata.get('source_text'), 'mt': pred, 'ref': ref}
                        for pred, ref, st in zip(predictions, references, task_states, strict=True)
                    ]
                    values = COMETScore(**self.get_metric_args(metric)).apply(data)
                if len(values) != len(scores):
                    raise ValueError(f'Expected {len(scores)} scores, received {len(values)}')
            except Exception as exc:
                logger.warning(f'[WMT24PPAdapter] {metric} batch calculation failed: {exc}')
                for score in scores:
                    self._record_failure(score, metric, exc)
            else:
                for score, value in zip(scores, values):
                    score.value[metric] = value

        for score in scores:
            if score.value and (not score.status.is_usable or (score.metadata or {}).get('metric_errors')):
                score.status = ScoreStatus.DEGRADED

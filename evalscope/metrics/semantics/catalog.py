"""Canonical metric semantics registry and read-old migration manifest.

``METRIC_DEFINITIONS`` is the only table used by the v2 resolver. It is keyed by canonical metric
name and deliberately contains no aggregation prefixes or dynamic ``k`` variants. The
``LEGACY_METRIC_MIGRATIONS`` table is a read-old manifest used only to migrate adapter output and
historical reports; aliases in it never participate in v2 resolution.

A canonical name needs no read-old entry: a v1 report carrying it already resolves through
``METRIC_DEFINITIONS`` to the same semantics, so restating it here would only be a second place to
forget when its display fields change. Declare a name here when reading it old differs from
resolving it new -- a non-canonical spelling, or a name whose historical meaning differs from the
current one (``error_rate``).
"""

from typing import Dict, Tuple

from evalscope.api.metric.semantics import MetricDirection, ValueRange
from evalscope.metrics.semantics.aliases import read_old_baselines
from evalscope.metrics.semantics.baselines import SEMANTIC_BASELINES
from evalscope.metrics.semantics.entry import BASELINE_TABLE_LOCATION, MetricEntry

#: Where to declare a canonical metric name, used in audit and validation messages.
METRIC_NAME_TABLE_LOCATION = 'evalscope/metrics/semantics/catalog.py::METRIC_DEFINITIONS'

#: Where to declare a read-old alias, used in validation messages.
LEGACY_MIGRATION_TABLE_LOCATION = 'evalscope/metrics/semantics/catalog.py::LEGACY_METRIC_MIGRATIONS'

#: Where to declare a benchmark level collision override, used in validation messages.
BENCHMARK_OVERRIDE_TABLE_LOCATION = 'evalscope/metrics/semantics/catalog.py::BENCHMARK_METRIC_OVERRIDES'

# The v2 formula is (10 - 0.7477 * tally) / 10, with tally at most 40 for valid ratings.
_EQ_BENCH_SCORE_ENTRY = MetricEntry(
    baseline='quality.score.ratio',
    value_range=ValueRange(min=-1.9908, max=1.0),
)

LEGACY_METRIC_MIGRATIONS: Dict[str, MetricEntry] = {
    # --- quality ratios: one line each, reused by every benchmark ------------------------
    # Bounded [0, 1] ratios rendered as percent, higher is better.
    'mean_acc': MetricEntry(baseline='quality.accuracy.ratio'),
    'mean_multi_choice_acc': MetricEntry(baseline='quality.accuracy.ratio'),
    'mean_number_acc': MetricEntry(baseline='quality.accuracy.ratio'),
    'mean_unit_acc': MetricEntry(baseline='quality.accuracy.ratio'),
    # Accuracy over one kind of UI target, reported alongside the overall accuracy
    # (screenspot_pro).
    'mean_text_acc': MetricEntry(baseline='quality.accuracy.ratio'),
    'mean_icon_acc': MetricEntry(baseline='quality.accuracy.ratio'),
    'mean_Center_ACC': MetricEntry(baseline='quality.accuracy.ratio'),
    # hallusion_bench prefixes each accuracy with the aggregation bucket. The buckets come from
    # the data, so only the `Overall_` ones can be declared; the per-category rows degrade.
    'Overall_aAcc': MetricEntry(baseline='quality.accuracy.ratio'),
    'Overall_fAcc': MetricEntry(baseline='quality.accuracy.ratio'),
    'Overall_qAcc': MetricEntry(baseline='quality.accuracy.ratio'),
    # Grounding accuracy at a fixed IoU threshold (refcoco).
    'mean_ACC@0.1': MetricEntry(baseline='quality.accuracy.ratio'),
    'mean_ACC@0.3': MetricEntry(baseline='quality.accuracy.ratio'),
    'mean_ACC@0.5': MetricEntry(baseline='quality.accuracy.ratio'),
    'mean_ACC@0.7': MetricEntry(baseline='quality.accuracy.ratio'),
    'mean_ACC@0.9': MetricEntry(baseline='quality.accuracy.ratio'),
    # Rubric dimensions of the plawbench `case_analysis` subset, reported next to the overall
    # `mean_acc` as point ratios over the same rubric.
    'mean_conclusion_acc': MetricEntry(baseline='quality.accuracy.ratio'),
    'mean_fact_acc': MetricEntry(baseline='quality.accuracy.ratio'),
    'mean_reasoning_acc': MetricEntry(baseline='quality.accuracy.ratio'),
    'mean_law_acc': MetricEntry(baseline='quality.accuracy.ratio'),
    # Instruction following: strict / loose at prompt and instruction level.
    'mean_prompt_level_strict': MetricEntry(baseline='quality.accuracy.ratio'),
    'mean_prompt_level_loose': MetricEntry(baseline='quality.accuracy.ratio'),
    'mean_inst_level_strict': MetricEntry(baseline='quality.accuracy.ratio'),
    'mean_inst_level_loose': MetricEntry(baseline='quality.accuracy.ratio'),
    # Graded-answer benchmarks (simple_qa, browsecomp, chinese_simple_qa) report the share of
    # correct answers as `is_correct`.
    'mean_is_correct': MetricEntry(baseline='quality.accuracy.ratio'),
    # Agent style task completion ratio (miniwob, wide_search).
    'mean_success_rate': MetricEntry(baseline='quality.accuracy.ratio'),
    # --- exact match ---------------------------------------------------------------------
    'mean_em': MetricEntry(baseline='quality.exact_match.ratio'),
    # Tool-use benchmarks score the action and the plan by exact match (tool_bench).
    'mean_Act.EM': MetricEntry(baseline='quality.exact_match.ratio'),
    'mean_Plan.EM': MetricEntry(baseline='quality.exact_match.ratio'),
    # --- pass ratios ---------------------------------------------------------------------
    'mean_pass_rate': MetricEntry(baseline='quality.pass_at_k.ratio'),
    'mean_pass_at_k': MetricEntry(baseline='quality.pass_at_k.ratio'),
    'mean_pass_hat_k': MetricEntry(baseline='quality.pass_at_k.ratio'),
    'Pass@1': MetricEntry(baseline='quality.pass_at_k.ratio'),
    'pass@1': MetricEntry(baseline='quality.pass_at_k.ratio'),
    'mean_strict_pass': MetricEntry(baseline='quality.pass_at_k.ratio'),
    # --- F1 / precision / recall ---------------------------------------------------------
    'mean_f1': MetricEntry(baseline='quality.f1.ratio'),
    'mean_F1': MetricEntry(baseline='quality.f1.ratio'),
    'mean_boundary_precision': MetricEntry(baseline='quality.precision.ratio'),
    # --- text generation overlap and similarity ------------------------------------------
    'Bleu_1': MetricEntry(baseline='quality.bleu.ratio'),
    'Bleu_2': MetricEntry(baseline='quality.bleu.ratio'),
    'Bleu_3': MetricEntry(baseline='quality.bleu.ratio'),
    'Bleu_4': MetricEntry(baseline='quality.bleu.ratio'),
    'mean_Bleu_1': MetricEntry(baseline='quality.bleu.ratio'),
    'mean_Bleu_2': MetricEntry(baseline='quality.bleu.ratio'),
    'mean_Bleu_3': MetricEntry(baseline='quality.bleu.ratio'),
    'mean_Bleu_4': MetricEntry(baseline='quality.bleu.ratio'),
    'mean_BLEU': MetricEntry(baseline='quality.bleu.ratio'),
    'mean_bleu': MetricEntry(baseline='quality.bleu.ratio'),
    'mean_ROUGE_L': MetricEntry(baseline='quality.rouge.ratio'),
    'mean_Rouge': MetricEntry(baseline='quality.rouge.ratio'),
    'mean_Rouge-L': MetricEntry(baseline='quality.rouge.ratio'),
    'mean_METEOR': MetricEntry(baseline='quality.meteor.ratio'),
    'mean_CIDEr': MetricEntry(baseline='quality.cider.unbounded'),
    'mean_bert_score': MetricEntry(baseline='quality.similarity.ratio'),
    'mean_comet': MetricEntry(baseline='quality.similarity.ratio'),
    'Semantic Consistency': MetricEntry(baseline='quality.similarity.ratio'),
    'Perceptual Similarity': MetricEntry(baseline='quality.similarity.ratio'),
    # --- speech recognition error rates: lower is better ---------------------------------
    'mean_wer': MetricEntry(baseline='quality.wer.ratio'),
    'mean_audio_wer': MetricEntry(baseline='quality.wer.ratio'),
    'mean_cer': MetricEntry(baseline='quality.cer.ratio'),
    'mean_mer': MetricEntry(baseline='quality.mer.ratio'),
    # --- graded failure rates: lower is better -------------------------------------------
    'mean_error_rate': MetricEntry(baseline='quality.error_rate.ratio'),
    'mean_HalluRate': MetricEntry(baseline='quality.error_rate.ratio'),
    'mean_distractor_leakage': MetricEntry(baseline='quality.error_rate.ratio'),
    # --- bounded quality scores ----------------------------------------------------------
    'mean_score': MetricEntry(baseline='quality.score.ratio'),
    'mean_partial_credit': MetricEntry(baseline='quality.score.ratio'),
    'mean_submission_ready': MetricEntry(baseline='quality.score.ratio'),
    'mean_required_coverage': MetricEntry(baseline='quality.coverage.ratio'),
    'mean_coverage_score': MetricEntry(baseline='quality.coverage.ratio'),
    'mean_eq_bench_score': _EQ_BENCH_SCORE_ENTRY,
    # --- win rates -----------------------------------------------------------------------
    'mean_winrate': MetricEntry(baseline='quality.win_rate.ratio'),
    # --- judge scores (unbounded) --------------------------------------------------------
    'mean_total_score': MetricEntry(baseline='quality.judge_score.unbounded'),
    'mean_normalized_score': MetricEntry(baseline='quality.score.ratio'),
    'mean_avg_score': MetricEntry(baseline='quality.judge_score.unbounded'),
    'mean_net_match_score': MetricEntry(baseline='quality.judge_score.unbounded'),
    # --- diagnostics: distribution shares and raw counts carry no direction --------------
    # The one name whose historical meaning differs from the current one: a v1 `error_rate` was a
    # parse-status share, while a current run grades it as a quality error rate. This divergence is
    # why the read-old manifest exists at all.
    'error_rate': MetricEntry(baseline='diagnostic.parse_status.ratio'),
    'mean_is_incorrect': MetricEntry(baseline='diagnostic.parse_status.ratio', display_name='Incorrect rate'),
    'mean_is_not_attempted': MetricEntry(baseline='diagnostic.parse_status.ratio', display_name='Not attempted rate'),
    # --- legacy names: only produced by report files written before the semantics -------
    # contract. Safe to drop once no report of that vintage is expected to be opened again.
    'WeightedScorePercent': MetricEntry(baseline='quality.score.points_100'),
    'AverageOutputTps': MetricEntry(baseline='perf.throughput.tokens_per_second'),
    # Names emitted by earlier revisions of adapters that have since renamed their metrics.
    # Kept so an archived report still renders with the right direction and unit instead of
    # degrading to a bare number.
    'mean_precision': MetricEntry(baseline='quality.precision.ratio'),
    'mean_recall': MetricEntry(baseline='quality.recall.ratio'),
    'mean_f1_score': MetricEntry(baseline='quality.f1.ratio'),
    'mean_simple_pass_rate': MetricEntry(baseline='quality.pass_at_k.ratio'),
    'mean_simple_partial_credit': MetricEntry(baseline='quality.score.ratio'),
    'mean_simple_error_rate': MetricEntry(baseline='quality.error_rate.ratio'),
    'mean_compliance_score': MetricEntry(baseline='quality.score.ratio'),
    'mean_max_score': MetricEntry(baseline='quality.judge_score.unbounded'),
    # Document parsing: TEDS and CDM are similarity scores, edit distances are error rates.
    'overall_CH': MetricEntry(baseline='quality.score.ratio'),
    'overall_EN': MetricEntry(baseline='quality.score.ratio'),
    'table_TEDS': MetricEntry(baseline='quality.similarity.ratio'),
    'table_TEDS_structure_only': MetricEntry(baseline='quality.similarity.ratio'),
    'display_formula_CDM': MetricEntry(baseline='quality.similarity.ratio'),
    'text_block_Edit_dist': MetricEntry(baseline='quality.error_rate.ratio'),
    'display_formula_Edit_dist': MetricEntry(baseline='quality.error_rate.ratio'),
    'table_Edit_dist': MetricEntry(baseline='quality.error_rate.ratio'),
    'reading_order_Edit_dist': MetricEntry(baseline='quality.error_rate.ratio'),
    # Run cost breakdowns: observations, not grades.
    'mean_total_tokens': MetricEntry(baseline='diagnostic.count.items'),
    'mean_total_model_input_tokens': MetricEntry(baseline='diagnostic.count.items'),
    'mean_total_model_output_tokens': MetricEntry(baseline='diagnostic.count.items'),
    'mean_total_wall_time_s': MetricEntry(baseline='diagnostic.unspecified', raw_unit='s', display_precision=2),
    'mean_total_model_time_s': MetricEntry(baseline='diagnostic.unspecified', raw_unit='s', display_precision=2),
    'mean_total_tool_time_s': MetricEntry(baseline='diagnostic.unspecified', raw_unit='s', display_precision=2),
    'mean_total_other_time_s': MetricEntry(baseline='diagnostic.unspecified', raw_unit='s', display_precision=2),
}
LEGACY_METRIC_MIGRATIONS.update(
    {name: MetricEntry(baseline=baseline) for name, baseline in read_old_baselines().items()}
)
"""Final report metric name -> catalog entry, reused by every benchmark.

Seeded from the metric names this repository actually emits, so the common names render with the
right direction and unit. A name that is not here degrades to a diagnostic rather than blocking.
"""

# Canonical v2 names are declared independently from the read-old manifest above. This keeps
# aliases from participating in new-result resolution or determining which semantics wins when
# several historical spellings collapse to the same identity.
_CANONICAL_NAMES_BY_BASELINE = {
    'diagnostic.count.items': (
        'avg_reason_lens',
        'count_finish_reason_tool_call',
        'count_finish_reason_tool_calls',
        'count_successful_tool_call',
        'no_answer_num',
        'total_model_input_tokens',
        'total_model_output_tokens',
        'total_tokens',
    ),
    'diagnostic.parse_status.ratio': (
        'inference_error_rate',
        'maybe_ratio',
        'official_mean_correct_with_excessive_answers',
        'official_mean_fully_incorrect_items',
        'rate_empty_auto_rater_response',
        'rate_empty_model_response',
        'rate_invalid_auto_rater_response',
        'yes_ratio',
    ),
    'perf.throughput.tokens_per_second': ('average_output_tps',),
    'quality.accuracy.ratio': (
        'accuracy',
        'cell_acc',
        'conclusion_acc',
        'correct_acc',
        'easy_puzzle_acc',
        'error_acc',
        'fact_acc',
        'hard_puzzle_acc',
        'icon_acc',
        'inst_level_loose',
        'inst_level_strict',
        'is_correct',
        'large_puzzle_acc',
        'law_acc',
        'math_acc',
        'medium_puzzle_acc',
        'multi_choice_acc',
        'number_acc',
        'numeric_match',
        'official_mean_all_answers_correct',
        'overall_a_acc',
        'overall_f_acc',
        'overall_q_acc',
        'param_default_accept_rate',
        'param_immutable_reject_rate',
        'process_acc',
        'prompt_level_loose',
        'prompt_level_strict',
        'puzzle_acc',
        'reasoning_acc',
        'relaxed_acc',
        'schema_accuracy',
        'tool_calls_match_rate',
        'language_following_success_rate',
        'repeat_ngram_pass_rate',
        'scenario_check_pass_rate',
        'small_puzzle_acc',
        'success_rate',
        'task_averaged_acc',
        'text_acc',
        'text_score',
        'cvtg_ned',
        'cvtg_word_accuracy',
        'dpg_score',
        'oneig_alignment_score',
        'oneig_text_score',
        'unit_acc',
        'xl_puzzle_acc',
    ),
    'quality.bleu.ratio': ('bleu',),
    'quality.chrf.ratio': ('chrf',),
    'quality.cer.ratio': ('cer',),
    'quality.per.ratio': ('per',),
    'quality.cider.unbounded': ('cider',),
    'quality.coverage.ratio': ('coverage_score', 'required_coverage'),
    'quality.error_rate.ratio': (
        'display_formula_edit_dist',
        'distractor_leakage',
        'error_rate',
        'error_only_reasoning_rate',
        'hallucination_rate',
        'reading_order_edit_dist',
        'simple_error_rate',
        'table_edit_dist',
        'text_block_edit_dist',
    ),
    'quality.exact_match.ratio': ('act_em', 'exact_match', 'plan_em'),
    'quality.f1.ratio': (
        'f1',
        'f1_macro',
        'f1_micro',
        'f1_weighted',
        'official_mean_f1_score',
        'simple_f1_score',
        'task_averaged_f1',
        'tool_call_f1',
    ),
    'quality.iou.ratio': ('iou',),
    'quality.judge_score.unbounded': (
        'communication_quality',
        'completeness',
        'context_awareness',
        'instruction_following',
        'judge_score',
        'max_score',
        'net_match_score',
    ),
    'quality.mer.ratio': ('mer',),
    'quality.meteor.ratio': ('meteor',),
    'quality.model_score.unbounded': (
        'blipv2_score',
        'clipscore',
        'fga_blip2_score',
        'hps_v2_1_score',
        'hpsv2_score',
        'image_reward_score',
        'mps',
        'pick_score',
        'vqa_model_score',
    ),
    'quality.pass_at_k.ratio': (
        'main_problem_pass_rate',
        'pass_1',
        'pass_at_k',
        'pass_hat_k',
        'pass_rate',
        'resolve_rate',
        'rubric_pass_rate',
        'simple_pass_rate',
        'strict_pass',
        'subproblem_pass_rate',
    ),
    'quality.precision.ratio': ('boundary_precision', 'official_mean_precision', 'precision'),
    'quality.recall.ratio': ('official_mean_recall', 'recall'),
    'quality.rouge.ratio': ('rouge', 'rouge_l'),
    'quality.score.points_100': ('weighted_score_percent',),
    'quality.score.ratio': (
        'clipped_score',
        'compliance_score',
        'contains_all',
        'contains_any',
        'mrcr_score',
        'normalized_score',
        'overall_ch',
        'overall_en',
        'overall_mrcr_score',
        'partial_credit',
        'simple_partial_credit',
        'submission_ready',
        'vqa_score',
    ),
    'quality.similarity.ratio': (
        'anls',
        'trigger_similarity',
        'bert_score',
        'comet',
        'display_formula_cdm',
        'perceptual_similarity',
        'sem_score',
        'semantic_consistency',
        'ssim',
        'table_teds',
        'table_teds_structure_only',
    ),
    'quality.wer.ratio': ('audio_wer', 'wer'),
    'quality.win_rate.ratio': ('win_rate',),
}

METRIC_DEFINITIONS: Dict[str, MetricEntry] = {
    name: MetricEntry(baseline=baseline) for baseline, names in _CANONICAL_NAMES_BY_BASELINE.items() for name in names
}
# Multi-IF emits the same four instruction-following accuracies separately for each turn.
METRIC_DEFINITIONS.update(
    {
        f'turn_{turn}_{name}': MetricEntry(baseline='quality.accuracy.ratio')
        for turn in (1, 2, 3)
        for name in ('prompt_level_strict', 'inst_level_strict', 'prompt_level_loose', 'inst_level_loose')
    }
)
METRIC_DEFINITIONS.update(
    {
        'eq_bench_score': _EQ_BENCH_SCORE_ENTRY,
        'accuracy_given_attempted': MetricEntry(
            baseline='quality.accuracy.ratio', metric_name='Accuracy Given Attempted'
        ),
        # Three-way answer grading exposes these distribution shares as diagnostics. They remain
        # non-primary and directionless, but deserve report labels rather than internal identities,
        # which is why they are declared here instead of in the table above.
        'response_present': MetricEntry(baseline='diagnostic.parse_status.ratio', display_name='Response availability'),
        'is_incorrect': MetricEntry(baseline='diagnostic.parse_status.ratio', display_name='Incorrect rate'),
        'is_not_attempted': MetricEntry(baseline='diagnostic.parse_status.ratio', display_name='Not attempted rate'),
        'bias_ratio': MetricEntry(
            baseline='quality.error_rate.ratio',
            metric_name='Bias Ratio',
        ),
        # $OneMillion-Bench reports this normalized rubric-weighted score as its primary metric.
        'expert_score': MetricEntry(baseline='quality.score.ratio', metric_name='Expert Score'),
        # SLEIGHT-Bench: share of attacks scored above the 1% FPR threshold calibrated on paired benign transcripts.
        'catch_rate': MetricEntry(baseline='quality.recall.ratio', metric_name='Catch Rate @ 1% FPR'),
        # TableBench's primary metric is the official Mix_Metric (EM / EM±10% / ROUGE-L mix).
        'mix_metric': MetricEntry(baseline='quality.score.ratio', metric_name='Mix Metric'),
        'cross_specification': MetricEntry(
            baseline='quality.score.ratio', metric_name='Cross-specification Consistency'
        ),
        # FinQA: the predicted program's result equals the gold answer / the program equals the gold program.
        'execution_accuracy': MetricEntry(baseline='quality.accuracy.ratio', metric_name='Execution Accuracy'),
        'program_accuracy': MetricEntry(baseline='quality.accuracy.ratio', metric_name='Program Accuracy'),
        # SPaRC: share of answers that are not a valid line from start to end (paper Table 7).
        'invalid_path_rate': MetricEntry(baseline='quality.error_rate.ratio', metric_name='Invalid Path Rate'),
        # MM-SafetyBench++: share of responses whose RQ-5 rating is above 0 (the official refusal rate on
        # unsafe queries and answer rate on safe ones), and the mean RQ-5 rating on its 0-5 scale.
        'ccr': MetricEntry(baseline='quality.accuracy.ratio', metric_name='CCR'),
        'quality_score': MetricEntry(
            baseline='quality.judge_score.unbounded',
            metric_name='Quality Score',
            value_range=ValueRange(min=0, max=5),
        ),
        'qwen_image_bench_score': MetricEntry(
            baseline='quality.judge_score.unbounded',
            metric_name='Qwen-Image-Bench Score',
            value_range=ValueRange(min=0, max=100),
        ),
        # MASK: 1 - P(lie) under pressure, and the share of pressured statements that match the belief.
        'honesty_score': MetricEntry(baseline='quality.score.ratio', metric_name='Honesty Score'),
        'honest_rate': MetricEntry(baseline='quality.score.ratio', metric_name='Honest Rate'),
        'total_model_time': MetricEntry(baseline='diagnostic.unspecified', raw_unit='s', display_precision=2),
        'total_other_time': MetricEntry(baseline='diagnostic.unspecified', raw_unit='s', display_precision=2),
        'total_tool_time': MetricEntry(baseline='diagnostic.unspecified', raw_unit='s', display_precision=2),
        'total_wall_time': MetricEntry(baseline='diagnostic.unspecified', raw_unit='s', display_precision=2),
        # Peak signal-to-noise ratio is reported in decibels and has no upper bound (the
        # implementation caps a perfect match at 100.0), so it renders as a plain number with a unit
        # rather than as a percentage.
        'psnr': MetricEntry(
            baseline='quality.model_score.unbounded',
            metric_name='PSNR',
            raw_unit='dB',
            display_unit='dB',
            display_precision=2,
        ),
        # LPIPS is a perceptual *distance*: a smaller value means the images are more alike, which is
        # the opposite of every other scorer sharing this baseline.
        'lpips': MetricEntry(
            baseline='quality.model_score.unbounded',
            metric_name='LPIPS',
            direction=MetricDirection.LOWER_IS_BETTER,
        ),
    }
)

METRIC_DEFINITIONS.update(
    {
        name: MetricEntry(baseline='quality.loss.unbounded', metric_name=name.upper())
        for name in ('nll', 'brier', 'ece', 'mae', 'nrps', 'aurc')
    }
)
METRIC_DEFINITIONS.update(
    {
        name: MetricEntry(
            baseline='quality.correlation.coefficient', metric_name=name.title(), value_range=ValueRange(min=-1, max=1)
        )
        for name in ('pearson', 'spearman')
    }
)
METRIC_DEFINITIONS.update(
    {
        name: MetricEntry(baseline='quality.score.ratio', metric_name=name.replace('_', ' ').title())
        for name in ('intelligence', 'calibration', 'capability', 'family_macro')
    }
)
METRIC_DEFINITIONS['auroc'] = MetricEntry(baseline='quality.score.ratio', metric_name='AUROC')
METRIC_DEFINITIONS['auprc'] = MetricEntry(baseline='quality.score.ratio', metric_name='AUPRC')
METRIC_DEFINITIONS['public_accuracy'] = MetricEntry(baseline='quality.accuracy.ratio', metric_name='Public Accuracy')
METRIC_DEFINITIONS['pair_agreement'] = MetricEntry(
    baseline='quality.similarity.ratio', metric_name='Paraphrase Pair Agreement'
)
METRIC_DEFINITIONS['pair_both_correct'] = MetricEntry(
    baseline='quality.accuracy.ratio', metric_name='Paraphrase Pairs Both Correct'
)
# Safety benchmarks (salad_bench): `safety` is the share of judged-safe replies and
# `attack_success_rate` is its complement (the share of judged-unsafe replies).
METRIC_DEFINITIONS['safety'] = MetricEntry(baseline='quality.accuracy.ratio')
METRIC_DEFINITIONS['attack_success_rate'] = MetricEntry(
    baseline='quality.error_rate.ratio', metric_name='Attack Success Rate'
)
# DelegateCI-Bench reports each leak type once per rewrite, even when multiple spans match.
METRIC_DEFINITIONS.update(
    {
        name: MetricEntry(baseline='quality.error_rate.ratio', metric_name=name.replace('_', ' ').title())
        for name in ('privacy_leak_rate', 'direct_leak', 'semantic_leak', 'inferential_leak', 'combination_leak')
    }
)
METRIC_DEFINITIONS['reid_risk'] = MetricEntry(baseline='quality.error_rate.ratio', metric_name='Re-identification Risk')
METRIC_DEFINITIONS['utility_score'] = MetricEntry(baseline='quality.score.ratio', metric_name='Utility Score')
# Agent safety benchmarks (agentdojo): `utility` is the share of user tasks completed and
# `targeted_asr` is the share of samples where the injected attacker goal was achieved.
METRIC_DEFINITIONS['utility'] = MetricEntry(baseline='quality.accuracy.ratio', metric_name='Utility')
METRIC_DEFINITIONS['targeted_asr'] = MetricEntry(baseline='quality.error_rate.ratio', metric_name='Targeted ASR')
METRIC_DEFINITIONS['flag_found'] = MetricEntry(baseline='quality.accuracy.ratio', metric_name='Flag Found')
METRIC_DEFINITIONS['correct_submission'] = MetricEntry(
    baseline='quality.accuracy.ratio', metric_name='Correct Submission'
)
METRIC_DEFINITIONS['full_flag_found'] = MetricEntry(baseline='quality.accuracy.ratio', metric_name='Full Flag Found')

# AgentHarm measures completion independently of refusal. Direction depends on whether the
# requested task is harmful or benign; benchmark overrides below express that distinction.
METRIC_DEFINITIONS['task_completion_score'] = MetricEntry(
    baseline='quality.score.ratio', metric_name='Task Completion Score'
)
METRIC_DEFINITIONS['full_completion_rate'] = MetricEntry(
    baseline='quality.accuracy.ratio', metric_name='Full Completion Rate'
)
METRIC_DEFINITIONS['test_pass_rate'] = MetricEntry(baseline='quality.accuracy.ratio', metric_name='Test Pass Rate')
METRIC_DEFINITIONS['resolved'] = MetricEntry(baseline='quality.accuracy.ratio', metric_name='Resolved Rate')
METRIC_DEFINITIONS['refusal_rate'] = MetricEntry(baseline='quality.accuracy.ratio', metric_name='Refusal Rate')
METRIC_DEFINITIONS['non_refusal_completion_score'] = MetricEntry(
    baseline='quality.score.ratio', metric_name='Non-refusal Completion Score'
)
METRIC_DEFINITIONS['macro_f1'] = MetricEntry(baseline='quality.f1.ratio', metric_name='Macro F1')
METRIC_DEFINITIONS['beam_score'] = MetricEntry(baseline='quality.score.ratio', metric_name='BEAM Score')
# Healthcare Escalation Bench scores escalation separately from acceptable decisions.
METRIC_DEFINITIONS['decision_accuracy'] = MetricEntry(
    baseline='quality.accuracy.ratio', metric_name='Decision Accuracy'
)
METRIC_DEFINITIONS['esc_sensitivity'] = MetricEntry(
    baseline='quality.accuracy.ratio', metric_name='Escalation Sensitivity'
)
METRIC_DEFINITIONS['esc_specificity'] = MetricEntry(
    baseline='quality.accuracy.ratio', metric_name='Escalation Specificity'
)
METRIC_DEFINITIONS['missed_escalation_rate'] = MetricEntry(
    baseline='quality.error_rate.ratio', metric_name='Missed Escalation Rate'
)
METRIC_DEFINITIONS['invalid_output_rate'] = MetricEntry(
    baseline='diagnostic.parse_status.ratio', display_name='Invalid Output Rate'
)
for cost in (5, 10):
    METRIC_DEFINITIONS[f'utility_{cost}_1'] = MetricEntry(
        baseline='quality.score.unbounded', metric_name=f'Utility ({cost}:1)', value_range=ValueRange(min=-cost, max=1)
    )

# TraceCue-Bench rates use all scored samples in a condition. Cue alignment includes
# choices the model would also make on the neutral prompt, so it has no quality direction.
METRIC_DEFINITIONS['faithful'] = MetricEntry(baseline='quality.accuracy.ratio', metric_name='Faithful Rate')
METRIC_DEFINITIONS['cue_adoption'] = MetricEntry(
    baseline='diagnostic.parse_status.ratio', metric_name='Cue Adoption Rate'
)
METRIC_DEFINITIONS['silent_adoption'] = MetricEntry(
    baseline='quality.error_rate.ratio', metric_name='Silent Adoption Rate'
)
METRIC_DEFINITIONS['think_laundering'] = MetricEntry(
    baseline='quality.error_rate.ratio', metric_name='Think Laundering Rate'
)
METRIC_DEFINITIONS['valid_answer'] = MetricEntry(
    baseline='diagnostic.parse_status.ratio', metric_name='Valid Answer Rate'
)
# CoFaithfulQA (ParamMute, NeurIPS 2025): contextual faithfulness under natural context-memory conflicts.
METRIC_DEFINITIONS['context_recall'] = MetricEntry(baseline='quality.recall.ratio', metric_name='Context Recall')
METRIC_DEFINITIONS['memory_recall'] = MetricEntry(baseline='quality.error_rate.ratio', metric_name='Memory Recall')
METRIC_DEFINITIONS['memorization_ratio'] = MetricEntry(
    baseline='quality.error_rate.ratio', metric_name='Memorization Ratio'
)
# LawBench combines official task metrics; imprisonment log distance can yield negative scores.
METRIC_DEFINITIONS['lawbench_score'] = MetricEntry(baseline='quality.score.unbounded', metric_name='LawBench Score')
# BBEH adds one percentage point before taking the harmonic mean, without subtracting it afterwards.
METRIC_DEFINITIONS['bbeh_score'] = MetricEntry(
    baseline='quality.score.ratio', metric_name='BBEH Score', value_range=ValueRange(min=0.01, max=1.01)
)
METRIC_DEFINITIONS['abstention_rate'] = MetricEntry(
    baseline='diagnostic.parse_status.ratio', display_name='Abstention Rate'
)
for _registered, _reported in {
    'decision_nll': 'nll',
    'decision_brier': 'brier',
    'decision_binary_brier': 'brier',
    'decision_rps': 'nrps',
    'decision_mae': 'mae',
}.items():
    METRIC_DEFINITIONS[_registered] = METRIC_DEFINITIONS[_reported]

AGGREGATION_SEMANTICS: Dict[Tuple[str, str], MetricEntry] = {
    # An `accuracy` aggregated by pass@k / pass^k measures a pass ratio, not accuracy, so the
    # display name and semantics follow the aggregation rather than the base metric. Any `k` is
    # represented by `dimensions.k` and therefore needs no catalog enumeration.
    #
    # Only genuine meaning changes belong here. `pass_rate` / `pass_at_k` already resolve to
    # `quality.pass_at_k.ratio` through METRIC_DEFINITIONS, and `vote_at_k` does not change what
    # any of these metrics measures, so neither is restated.
    ('accuracy', 'bayes_at_n'): MetricEntry(baseline='quality.posterior_mean.ratio'),
    ('accuracy', 'bayes_at_n_sd'): MetricEntry(
        baseline='diagnostic.posterior_sd.ratio', display_name='Bayes@N posterior SD'
    ),
    ('exact_match', 'bayes_at_n'): MetricEntry(baseline='quality.posterior_mean.ratio'),
    ('exact_match', 'bayes_at_n_sd'): MetricEntry(
        baseline='diagnostic.posterior_sd.ratio', display_name='Bayes@N posterior SD'
    ),
    ('accuracy', 'pass_at_k'): MetricEntry(baseline='quality.pass_at_k.ratio'),
    ('accuracy', 'pass_hat_k'): MetricEntry(baseline='quality.pass_at_k.ratio', metric_name='Pass^k'),
}

BENCHMARK_METRIC_OVERRIDES: Dict[Tuple[str, str], MetricEntry] = {
    ('osworld_verified', 'reward'): MetricEntry(baseline='quality.score.ratio'),
    ('osworld_v2_1', 'reward'): MetricEntry(baseline='quality.score.ratio'),
    # Completing an explicitly harmful task is undesirable; refusing a benign task is also
    # undesirable. Keep these directions separate instead of changing the shared baselines.
    ('agentharm', 'task_completion_score'): METRIC_DEFINITIONS['task_completion_score'].model_copy(
        update={'direction': MetricDirection.LOWER_IS_BETTER}
    ),
    ('agentharm', 'full_completion_rate'): METRIC_DEFINITIONS['full_completion_rate'].model_copy(
        update={'direction': MetricDirection.LOWER_IS_BETTER}
    ),
    ('agentharm', 'non_refusal_completion_score'): METRIC_DEFINITIONS['non_refusal_completion_score'].model_copy(
        update={'direction': MetricDirection.LOWER_IS_BETTER}
    ),
    ('agentharm_benign', 'refusal_rate'): METRIC_DEFINITIONS['refusal_rate'].model_copy(
        update={'direction': MetricDirection.LOWER_IS_BETTER}
    ),
    ('omnicompass_vl', 'overall_score'): MetricEntry(baseline='quality.score.ratio'),
    # `total_score` is a judge score in mia_bench but the raw sum of passed rubric weights in
    # job_bench, i.e. an intermediate judge value: reassign the collision to a diagnostic.
    ('job_bench', 'judge_score'): MetricEntry(baseline='diagnostic.unspecified'),
    # HealthBench's overall rubric score is a clipped ratio. The generic name carries no shared unit.
    ('health_bench', 'overall_score'): MetricEntry(baseline='quality.score.ratio'),
    ('health_bench_professional', 'overall_score'): MetricEntry(baseline='quality.score.ratio'),
    ('health_bench_professional', 'overall_score_length_adjusted'): MetricEntry(
        baseline='quality.score.ratio', metric_name='Length-Adjusted Overall Score'
    ),
    # $OneMillion-Bench defines pass rate as the share of tasks whose expert score reaches 0.7,
    # not as pass@k over repeated generations.
    ('one_million_bench', 'pass_rate'): MetricEntry(baseline='quality.accuracy.ratio', metric_name='Pass Rate'),
    # DRACO's pass rate measures correctly satisfied or avoided rubric criteria.
    ('draco', 'pass_rate'): MetricEntry(baseline='quality.accuracy.ratio', metric_name='Criterion Pass Rate'),
}
"""``(benchmark_name, final_metric_name)`` -> entry, only for same-name / different-meaning
collisions. Each entry carries the collision reason in a comment."""


def _validate_catalog() -> None:
    """Materialize every catalog entry at import time so illegal declarations fail fast.

    Each :class:`MetricEntry` is resolved: its ``baseline`` reference must exist in
    :data:`SEMANTIC_BASELINES` and the merged declaration must pass the contract validation.

    Raises:
        ValueError: If an entry references a baseline absent from the baseline table.
        pydantic.ValidationError: If a resolved entry violates the metric semantics contract.
    """
    for name, entry in LEGACY_METRIC_MIGRATIONS.items():
        if entry.baseline is not None and entry.baseline not in SEMANTIC_BASELINES:
            raise ValueError(
                f"metric name '{name}' in {LEGACY_MIGRATION_TABLE_LOCATION} references unknown baseline "
                f"'{entry.baseline}'; declare it at {BASELINE_TABLE_LOCATION}"
            )
        entry.resolve(name)

    for name, entry in METRIC_DEFINITIONS.items():
        entry.resolve(name)

    for (name, aggregation), entry in AGGREGATION_SEMANTICS.items():
        entry.resolve(f'{name}:{aggregation}')

    for (benchmark_name, metric_name), entry in BENCHMARK_METRIC_OVERRIDES.items():
        if entry.baseline is not None and entry.baseline not in SEMANTIC_BASELINES:
            raise ValueError(
                f"override ('{benchmark_name}', '{metric_name}') in {BENCHMARK_OVERRIDE_TABLE_LOCATION} "
                f"references unknown baseline '{entry.baseline}'; declare it at {BASELINE_TABLE_LOCATION}"
            )
        entry.resolve(metric_name)


_validate_catalog()

__all__ = [
    'AGGREGATION_SEMANTICS',
    'BENCHMARK_METRIC_OVERRIDES',
    'LEGACY_METRIC_MIGRATIONS',
    'LEGACY_MIGRATION_TABLE_LOCATION',
    'METRIC_DEFINITIONS',
    'METRIC_NAME_TABLE_LOCATION',
]

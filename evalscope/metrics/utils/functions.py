# Copyright (c) Alibaba, Inc. and its affiliates.
# Copyright (c) EleutherAI. and its affiliates.
# Copyright (c) OpenAI. and its affiliates.

import itertools
import math
from collections import defaultdict
from typing import Dict, List, Union

import editdistance
import numpy as np


def ece(pairs: list[tuple[float, float]], bins: int = 10) -> float:
    """计算等宽分箱的预期校准误差，空分箱不贡献误差。"""
    groups = defaultdict(list)
    for probability, outcome in pairs:
        groups[min(int(probability * bins), bins - 1)].append((probability, outcome))
    return sum(abs(sum(p - y for p, y in values)) for values in groups.values()) / len(pairs)


def average_ranks(values: list[float]) -> list[float]:
    """计算从 1 开始的平均秩，保留并列值，用于 AUROC 和 Spearman 相关系数。"""
    by_value = defaultdict(list)
    for index, value in enumerate(values):
        by_value[value].append(index)
    result = [0.0] * len(values)
    seen = 0
    for value in sorted(by_value):
        indices = by_value[value]
        rank = seen + (len(indices) + 1) / 2
        for index in indices:
            result[index] = rank
        seen += len(indices)
    return result


def auroc(scores: list[float], labels: list[int]) -> float:
    """使用并列平均秩计算二元 ROC AUC（Mann-Whitney U），1 表示正类。"""
    if len(scores) != len(labels) or not scores:
        raise ValueError('AUROC requires equally sized, non-empty scores and labels.')
    if any(label not in (0, 1) for label in labels) or not all(math.isfinite(score) for score in scores):
        raise ValueError('AUROC requires binary labels and finite scores.')
    positives = sum(labels)
    if not 0 < positives < len(labels):
        raise ValueError('AUROC requires both label classes.')
    ranks = average_ranks(scores)
    return (sum(rank for rank, label in zip(ranks, labels) if label) - positives * (positives + 1) / 2) / (
        positives * (len(labels) - positives)
    )


def normalize_text(text: str) -> str:
    """Normalize text by lowering case and stripping whitespace."""
    return text.strip().lower()


def mean(arr: list):
    if not arr:
        return 0.0

    if isinstance(arr[0], list):
        arr = [item for sublist in arr for item in sublist]
    return sum(arr) / len(arr)


def simple_f1_score(scores: tuple) -> float:
    score1 = scores[0]
    score2 = scores[1]
    score1 = np.mean(score1) if len(score1) > 0 else 0.0
    score2 = np.mean(score2) if len(score2) > 0 else 0.0

    if score1 == 0 and score2 == 0:
        return 0.0
    else:
        return 2 * score1 * score2 / (score1 + score2)


def micro_mean(items):
    try:
        return sum([item.score * item.num for item in items]) / sum([item.num for item in items])
    except ZeroDivisionError:
        return 0.0


def macro_mean(items):
    try:
        return sum([item.score for item in items]) / len(items)
    except ZeroDivisionError:
        return 0.0


def tokenize_for_bleu(text: str) -> list[str]:
    """Tokenize a segment using the same language rule for sentence and corpus BLEU."""
    import jieba
    from nltk import word_tokenize

    return list(jieba.cut(text)) if any('\u4e00' <= char <= '\u9fa5' for char in text) else word_tokenize(text)


def bleu_ngram_one_sample(predict: str, reference: str) -> dict[str, float]:
    """Calculate cumulative sentence BLEU-1 through BLEU-4."""
    return sentence_bleu_scores(tokenize_for_bleu(predict), tokenize_for_bleu(reference))


def sentence_bleu_scores(predict: list[str], reference_tokens: list[str]) -> dict[str, float]:
    """Score a tokenized translation against a single tokenized reference."""
    from nltk.translate.bleu_score import sentence_bleu

    reference = [reference_tokens]
    result = dict()
    result['bleu-1'] = sentence_bleu(reference, predict, weights=(1, 0, 0, 0))
    result['bleu-2'] = sentence_bleu(reference, predict, weights=(0.5, 0.5))
    result['bleu-3'] = sentence_bleu(reference, predict, weights=(1 / 3, 1 / 3, 1 / 3))
    result['bleu-4'] = sentence_bleu(reference, predict, weights=(0.25, 0.25, 0.25, 0.25))

    return result


def exact_match(gold: str, pred: str) -> float:
    if not pred:
        return 0

    return 1 if gold.strip() == pred.strip() else 0


def calculate_pass_at_k(
    num_samples: Union[int, List[int], np.ndarray],
    num_correct: Union[List[int], np.ndarray],
    k: int = 1,
) -> np.ndarray:
    """
    Estimates pass@k of each problem and returns them in an array.
    Examples:
        >>> import numpy as np
        >>> from typing import Union
        >>> total = np.array([5, 5, 5])
        >>> correct = np.array([2, 4, 2])
        >>> calculate_pass_at_k(total, correct, 1)
        result: "array([0.4, 0.8, 0.4])"
    """

    def estimator(n: int, c: int, k: int) -> float:
        """
        Calculates 1 - comb(n - c, k) / comb(n, k).
        """
        if not 1 <= k <= n:
            raise ValueError(f'pass@k requires 1 <= k <= num_samples, got k={k} and num_samples={n}.')
        if not 0 <= c <= n:
            raise ValueError(
                f'pass@k requires 0 <= num_correct <= num_samples, got num_correct={c} and num_samples={n}.'
            )
        if n - c < k:
            return 1.0
        return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))

    if isinstance(num_samples, int):
        num_samples_it = itertools.repeat(num_samples, len(num_correct))
    else:
        assert len(num_samples) == len(num_correct)
        num_samples_it = iter(num_samples)

    return np.array([estimator(int(n), int(c), k) for n, c in zip(num_samples_it, num_correct)])


def calculate_pass_hat_k(num_trials: int, success_count: int, k: int) -> float:
    """
    Compute the pass^k metric for the given number of trials, success count, and k.
    from https://arxiv.org/pdf/2406.12045
    Args:
        num_trials: The number of trials.
        success_count: The number of successful trials.
        k: The number of trials to consider.
    Returns:
        The pass^k metric.
    """
    if num_trials < k:
        raise ValueError(f'Number of trials {num_trials} is less than k {k}.')
    return math.comb(success_count, k) / math.comb(num_trials, k)


def levenshtein_distance(s1: Union[str, List[str]], s2: Union[str, List[str]]) -> int:
    """Compute Levenshtein distance using the editdistance library.

    Supports both strings and token sequences (lists).
    """
    return editdistance.eval(s1, s2)

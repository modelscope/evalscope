# Copyright (c) Alibaba, Inc. and its affiliates.
"""GenEval 2 Soft-TIFA scoring core, mirroring the official evaluator (arXiv:2512.16853).

The official implementation (facebookresearch/GenEval2 ``evaluation.py``) asks the VQA model
one atomic question per image, takes the probability mass the model assigns to the accepted
answer variants as the soft score, and aggregates per prompt with a geometric mean (GM) or an
arithmetic mean (AM). Per-skill atomic scores are pooled corpus-level with the arithmetic mean.
"""

_NUMBER_WORDS = {
    'one': '1',
    'two': '2',
    'three': '3',
    'four': '4',
    'five': '5',
    'six': '6',
    'seven': '7',
    'eight': '8',
    'nine': '9',
    'ten': '10',
}

_YES_VARIANTS = ['Yes', 'yes', ' yes', ' Yes']


def return_numeric_string(number: str) -> str:
    """Convert the official count word to a digit string; unknown words map to 'other'."""
    return _NUMBER_WORDS.get(number, 'other')


def answer_variants(question: str, answer: str) -> list[str]:
    """Accepted answer variants, in the official evaluation order.

    Count questions accept the exact answer plus its capitalized/spaced forms and the
    numeric word form; every other question accepts the 'Yes' variants.
    """
    if question.startswith('How many'):
        numeric = return_numeric_string(answer)
        return [
            answer,
            answer.capitalize(),
            f' {answer}',
            f' {answer.capitalize()}',
            numeric,
            f' {numeric}',
        ]
    return _YES_VARIANTS


def prompt_score(soft_scores: list[float], aggregation: str = 'gm') -> float:
    """Aggregate the per-question soft scores of one image.

    'gm' (the official Soft-TIFA GM) penalizes any single weak atom; 'am' is the plain mean.
    An empty question list scores 0.0.
    """
    if not soft_scores:
        return 0.0
    if aggregation == 'gm':
        product = 1.0
        for value in soft_scores:
            product *= value
        return product ** (1 / len(soft_scores))
    if aggregation == 'am':
        return sum(soft_scores) / len(soft_scores)
    raise ValueError(f"Unknown Soft-TIFA aggregation: {aggregation}. Use 'gm' or 'am'.")


def skill_counts(skills: list[str], soft_scores: list[float]) -> dict[str, dict[str, float]]:
    """Corpus-level counts per skill: {'numerator': summed probabilities, 'denominator': atoms}.

    Mirrors the official per-skill atomic analysis, which pools all atoms of a skill across
    images and reports their arithmetic mean.
    """
    counts: dict[str, dict[str, float]] = {}
    for skill, score in zip(skills, soft_scores):
        entry = counts.setdefault(skill, {'numerator': 0.0, 'denominator': 0.0})
        entry['numerator'] += score
        entry['denominator'] += 1
    return counts

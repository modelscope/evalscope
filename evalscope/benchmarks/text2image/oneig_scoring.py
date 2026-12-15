# Copyright (c) Alibaba, Inc. and its affiliates.
"""OneIG-Bench Text scoring for one image per prompt."""

import re
from collections import Counter

from evalscope.metrics.utils import levenshtein_distance

_CJK = re.compile(r'[\u4e00-\u9fff]')
_NON_TEXT = re.compile(r'[^\u4e00-\u9fa5a-zA-Z0-9\sàâäéèêëîïôöùûüçÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ]')


def _normalize(text: str) -> str:
    cleaned = _NON_TEXT.sub('', text)
    return ('' if _CJK.search(cleaned) else ' ').join(cleaned.split())


def text_counts(reference: str, transcript: str) -> dict[str, float]:
    """Compare the full reference against one whole-image transcription."""
    expected = _normalize(reference)
    actual = _normalize(transcript.replace('addCriterion', '').replace('No text recognized.', ''))
    expected_units, actual_units = (expected, actual) if _CJK.search(expected) else (expected.split(), actual.split())
    distance = levenshtein_distance(expected, actual)
    return {
        'edit_distance': distance,
        'exact_matches': float(distance == 0),
        'matched_units': sum((Counter(expected_units) & Counter(actual_units)).values()),
        'reference_units': len(expected_units),
    }


def text_score(counts: dict[str, float], num_images: int, language: str) -> float:
    """Calculate the official composite from pooled edit distance, completion, and accuracy."""
    max_distance = {'en': 100, 'zh': 50}[language]
    distance = min(max_distance, counts['edit_distance'] / num_images)
    completion = counts['exact_matches'] / num_images
    accuracy = counts['matched_units'] / counts['reference_units'] if counts['reference_units'] else 0.0
    return 1 - distance * (1 - completion) * (1 - accuracy) / max_distance

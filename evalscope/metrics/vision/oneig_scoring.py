# Copyright (c) Alibaba, Inc. and its affiliates.
"""Pure scoring functions for OneIG-Bench (SJTU/StepFun, arXiv:2506.07977).

Mirrors the official evaluator scripts:

- Alignment (``scripts/alignment/alignment_score.py``): every atomic question is answered
  by a VLM judge; the answer scores 1.0 only when it is exactly ``'Yes'`` (capitalized,
  the official template asks for ``'Yes' or 'No' only``). A question whose parent is
  adjusted to 0 is forced to 0. The per-prompt score is the mean of adjusted scores and
  the official overall score is the mean of per-prompt scores.
- Text (``scripts/text/text_score.py``): the image text is transcribed and compared with
  the ground-truth fragments after ``preprocess_string`` cleaning (legal characters only;
  Chinese drops all whitespace, English collapses whitespace; case is preserved). Three
  quantities are computed over all fragments: the mean Levenshtein edit distance (ED),
  the completion ratio (fragments with ED == 0 over all fragments, CR) and the word
  accuracy (matched tokens over ground-truth tokens, WAC). The official composite is
  ``1 - min(MAX_ED, ED) * (1 - CR) * (1 - WAC) / MAX_ED`` with MAX_ED 100 (English) and
  50 (Chinese).
"""

import re

ALIGNMENT_ACCEPT = 'Yes'
"""The official alignment judge replies 'Yes' or 'No' and the matcher compares exactly."""

TEXT_MAX_EDIT_DISTANCE = {'en': 100.0, 'zh': 50.0}


def detect_language_safe(text: str) -> str:
    """Language for the Text composite: zh when the text contains CJK, else en."""
    return 'zh' if re.search(r'[一-龥]', text or '') else 'en'


def alignment_counts(questions: list, answers: dict) -> tuple:
    """Official alignment score for one prompt: ``(score, yes_sum, question_count)``.

    ``questions`` is the normalized question list (qid/question/dependency) and
    ``answers`` maps qid -> judge reply. Mirrors the official flow: exact 'Yes' match,
    then dependency propagation, then the mean over all questions.
    """
    total = len(questions)
    if not total:
        return 0.0, 0, 0
    raw = {q['qid']: float(answers.get(q['qid'], '') == ALIGNMENT_ACCEPT) for q in questions}
    adjusted = dict(raw)
    for q in questions:
        if any(adjusted.get(pid, 1.0) == 0.0 for pid in q['dependency']):
            adjusted[q['qid']] = 0.0
    yes_sum = sum(adjusted.values())
    return yes_sum / total, yes_sum, total


# Same legal-character whitelist as the official preprocess_string.
_LEGAL_CHARS = re.compile(r'[一-龥a-zA-Z0-9\sàâäéèêëîïôöùûüçÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ]')
_HALLUCINATION_KEYWORDS = ('addCriterion', 'No text recognized.', 'No text recognized')


def preprocess_string(text: str) -> str:
    """Official cleaning: keep legal characters; Chinese drops all whitespace, English
    collapses whitespace. Case is preserved (the official matcher is case-sensitive)."""
    cleaned = ''.join(_LEGAL_CHARS.findall(text or ''))
    if re.search(r'[一-龥]', cleaned):
        return ''.join(cleaned.split())
    return re.sub(r'\s+', ' ', cleaned).strip()


def clean_ocr_hallucinations(text: str) -> str:
    """Remove the official hallucination keywords from an OCR reply."""
    result = text or ''
    for keyword in _HALLUCINATION_KEYWORDS:
        result = result.replace(f'\n{keyword}', '').replace(f'{keyword}\n', '').replace(keyword, '')
    return result


def levenshtein(a: str, b: str) -> int:
    """Plain Levenshtein distance."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def text_fragment_counts(gt_fragments: list, ocr_fragments: list, max_edit_distance: float) -> dict:
    """Official Text quantities over the cleaned fragment pairs.

    Returns the corpus accumulators for one image: ``{'ed': (ed_sum, fragments),
    'cr': (matches, fragments), 'wac': (matched_tokens, gt_tokens)}``. Fragments are
    matched pairwise by position; a missing OCR fragment scores its full ground truth
    as edit distance (the official flow always yields one OCR per fragment).
    """
    from collections import Counter

    ed_sum = 0.0
    cr_matches = 0
    wac_matched = 0
    wac_gt = 0
    pair_count = max(len(gt_fragments), len(ocr_fragments))
    if pair_count == 0:
        return {}
    for index in range(pair_count):
        gt_raw = gt_fragments[index] if index < len(gt_fragments) else ''
        ocr_raw = ocr_fragments[index] if index < len(ocr_fragments) else ''
        gt_text = preprocess_string(gt_raw)
        ocr_text = preprocess_string(clean_ocr_hallucinations(ocr_raw))
        gt_has_cjk = bool(re.search(r'[一-龥]', gt_text))
        if gt_has_cjk:
            gt_tokens = list(gt_text)
            ocr_tokens = list(ocr_text)
        else:
            gt_tokens = gt_text.split()
            ocr_tokens = ocr_text.split()
        distance = levenshtein(gt_text, ocr_text)
        ed_sum += distance
        if distance == 0:
            cr_matches += 1
        if gt_tokens:
            gt_counter = Counter(gt_tokens)
            ocr_counter = Counter(ocr_tokens)
            wac_matched += sum((gt_counter & ocr_counter).values())
            wac_gt += len(gt_tokens)
    return {
        'ed': (ed_sum, pair_count),
        'cr': (cr_matches, pair_count),
        'wac': (wac_matched, wac_gt),
        'max_edit_distance': max_edit_distance,
    }


def text_composite_score(ed_mean: float, cr: float, wac: float, max_edit_distance: float) -> float:
    """Official composite: ``1 - min(MAX_ED, ED) * (1 - CR) * (1 - WAC) / MAX_ED``."""
    penalty = min(max_edit_distance, ed_mean) * (1 - cr) * (1 - wac) / max_edit_distance
    return 1 - penalty

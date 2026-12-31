"""WER must not divide by zero when a reference has no tokens after normalization."""

from evalscope.metrics.utils.text_normalizer.wer import normalize_text, wer


def test_wer_empty_reference_counts_insertions() -> None:
    refs = [normalize_text('', 'en')]
    hyps = [normalize_text('hello world', 'en')]
    assert wer(refs, hyps, 'en') == 2.0


def test_wer_empty_reference_and_prediction() -> None:
    assert wer([''], [''], 'en') == 0.0


def test_wer_punctuation_only_reference() -> None:
    assert wer([normalize_text('!!!', 'en')], [normalize_text('hello', 'en')], 'en') == 1.0

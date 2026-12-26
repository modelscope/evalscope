"""Cantonese WER text is normalized as Chinese, the way the Mandarin language code already is."""

import pytest

from evalscope.metrics.utils.text_normalizer.wer import normalize_text, word_errors


@pytest.mark.parametrize(
    ('text', 'expected'),
    [
        # The transcript is converted to simplified Chinese before normalization.
        ('香港特別行政區政府', '香港特别行政区政府'),
        # Digits and measures are read out, as they are for Mandarin.
        ('2024年', '二零二四年'),
        ('13個新成員', '十三个新成员'),
    ],
)
def test_cantonese_text_is_normalized_as_chinese(text: str, expected: str) -> None:
    assert normalize_text(text, 'yue_hant') == expected


@pytest.mark.parametrize('language', ['cmn_hans', 'yue_hant'])
def test_chinese_languages_score_written_numbers_alike(language: str) -> None:
    # Both language codes are scored over characters, so both must read numbers the same way.
    reference = normalize_text('2024年有13個新成員加入', language)
    hypothesis = normalize_text('二零二四年有十三個新成員加入', language)
    assert word_errors([reference], [hypothesis], language) == (0, 14)


@pytest.mark.parametrize('reference', ['13個新成員', '1 3 個 新 成 員', '13 個 新 成 員'])
def test_spaced_cantonese_numbers_are_read_whole(reference: str) -> None:
    # FLEURS transcriptions put spaces between characters, as the Mandarin path already handles.
    assert normalize_text(reference, 'yue_hant') == '十三个新成员'
    hypothesis = normalize_text('十三個新成員', 'yue_hant')
    assert word_errors([normalize_text(reference, 'yue_hant')], [hypothesis], 'yue_hant') == (0, 6)

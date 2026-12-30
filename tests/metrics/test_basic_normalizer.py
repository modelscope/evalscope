"""The basic WER normalizer keeps combining marks inside words, so Indic words are not split at their vowel signs."""

import pytest

from evalscope.metrics.utils.text_normalizer.wer import normalize_text, word_errors


@pytest.mark.parametrize(
    ('language', 'text', 'expected'),
    [
        ('hi', 'मेरी किताब मेज पर है।', 'मेरी किताब मेज पर है '),
        ('ta', 'நான் பள்ளிக்கு செல்கிறேன்', 'நான் பள்ளிக்கு செல்கிறேன்'),
        # Bengali writes a virama after a zero-width joiner in this word.
        ('bn', 'র‍্যাব', 'র‍্যাব'),
        # No precomposed letter exists for a dotted o with a grave accent.
        ('yo', 'ọ̀rọ̀', 'ọ̀rọ̀'),
        ('ar', 'ذَهَبَ الوَلَدُ أيضًا', 'ذهب الولد أيضا'),
        ('fa', 'مثلاً این', 'مثلا این'),
        ('fr', 'un café à Noël', 'un café à noël'),
        # Marks that belong to an emoji go with it.
        ('fr', 'oui ❤️ 1️⃣ non', 'oui 1 non'),
    ],
)
def test_normalizer_keeps_marks_inside_words(language: str, text: str, expected: str) -> None:
    assert normalize_text(text, language) == expected


@pytest.mark.parametrize(
    ('language', 'reference', 'hypothesis', 'expected'),
    [
        # A wrong vowel sign is one wrong word out of five.
        ('hi', 'मेरी किताब मेज पर है', 'मेरा किताब मेज पर है', (1, 5)),
        ('ta', 'நான் பள்ளிக்கு செல்கிறேன்', 'நான் பள்ளிக்கு செல்கிறான்', (1, 3)),
        # Diacritics are optional in Arabic script, so leaving them out is not an error.
        ('ar', 'ذَهَبَ الوَلَدُ إِلَى المَدْرَسَةِ', 'ذهب الولد إلى المدرسة', (0, 4)),
        ('ar', 'ذهب الولد إلى المدرسة', 'ذهب البنت إلى المدرسة', (1, 4)),
        ('ur', 'فوراً آؤ', 'فورا آؤ', (0, 2)),
    ],
)
def test_word_errors_count_whole_words(
    language: str, reference: str, hypothesis: str, expected: tuple[int, int]
) -> None:
    references = [normalize_text(reference, language)]
    hypotheses = [normalize_text(hypothesis, language)]
    assert word_errors(references, hypotheses, language) == expected

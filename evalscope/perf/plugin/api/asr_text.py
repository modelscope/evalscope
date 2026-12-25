"""Reference word or character units for optional ASR quality assessment."""

import re


def normalized_units(text: str, language: str) -> list[str]:
    """Return whitespace-separated English words or Chinese characters for WER."""
    if language == 'en':
        return text.split()  # Preserve case and punctuation; compare words as sent.
    if language == 'zh':
        return re.findall(r'[\u4e00-\u9fff]', text)
    raise ValueError(f'Unsupported ASR language {language}')

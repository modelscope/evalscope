import re
from collections.abc import Sequence

_WRAPPER_OPEN = r'(?:\\(?:boxed|mathbf|mathrm|text)\s*\{|[\*\$(\[{]|\\(?!(?:boxed|mathbf|mathrm|text)\s*\{))*'
_WRAPPER_CLOSE = r'(?:\\[\}\)\]]|[\}\$\)\]\*])*'
_LEADING_CLOSE = r'(?:\\[\}\)\]]|[\}\)\]:])(?:\\[\}\)\]]|[\}\$\)\]\*:\.])*'


def safe_regex_search(pattern, text, flags=0):
    try:
        return re.search(pattern, text, flags)
    except Exception as e:
        print(f'Regex match error: {str(e)}')
        return None


def _last_regex_match(pattern, text, flags=0):
    try:
        matches = list(re.finditer(pattern, text, flags))
        return matches[-1] if matches else None
    except Exception as e:
        print(f'Regex match error: {str(e)}')
        return None


def extract_option_labels(text, options='ABCDEFGHIJ'):
    if not isinstance(text, str) or not isinstance(options, str):
        return 'error'

    text = text.rstrip()
    if not text:
        return None
    last_line = text.split('\n')[-1]

    if options and all('A' <= ch <= 'Z' for ch in options.upper()):
        option_str = options.upper()
    else:
        count = min(len(options), 26)
        option_str = ''.join([chr(65 + i) for i in range(count)]) if count else 'ABCDEFGHIJ'

    explicit_patterns = [
        # e.g. "The final answer to this question is: A."
        #      "The best option is $\boxed{B}$:"
        #      "The correct answer is (C)."
        rf'[Tt]he\s+(?:\w+\s+)?(?:answer|option)(?:\w+\s+)?(?:\s+to\s+this\s+\w+)?\s+is?:?\s*{_WRAPPER_OPEN}\s*(?!(?-i:a\s+[a-z]))([{option_str}]){_WRAPPER_CLOSE}(?:[\s:,\.\*)]|$)',
        # e.g. "ANSWER: A"
        #      "Answer: $\boxed{B}$."
        #      "ANSWER: (C):"
        rf'(?i:Answer)[\*\s]*:\s*{_WRAPPER_OPEN}\s*(?!(?-i:a\s+[a-z]))([{option_str}]){_WRAPPER_CLOSE}(?:[\s:,\.\*)]|$)',
    ]
    # e.g. "A", "$\boxed{B}$", "\(\boxed{C}\)", "(C).", "[D]:"
    standalone_pattern = rf'^[^\w\r\n]*{_WRAPPER_OPEN}\s*([{option_str}]){_WRAPPER_CLOSE}[\s:\.\*)]*$'
    # e.g. "C) 4 stereoisomers", "(C) 4 stereoisomers", "A: ..."
    leading_option_pattern = rf'^[^\w\r\n]*{_WRAPPER_OPEN}\s*((?-i:[{option_str}]))\s*{_LEADING_CLOSE}(?:\s|$)'

    for pattern in explicit_patterns + [standalone_pattern, leading_option_pattern]:
        match = _last_regex_match(pattern, last_line, re.IGNORECASE)
        if match:
            return match.group(1).upper()

    for pattern in explicit_patterns:
        match = _last_regex_match(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).upper()

    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        for pattern in (standalone_pattern, leading_option_pattern):
            match = safe_regex_search(pattern, stripped, re.IGNORECASE)
            if match:
                return match.group(1).upper()

    return None


def extract_option_content(text, options_content=None):
    if not isinstance(text, str) or not isinstance(options_content, Sequence) or isinstance(options_content, str):
        return 'error'

    valid_options = [opt for opt in options_content if isinstance(opt, str) and opt != '']
    if not valid_options:
        return None

    sorted_options = sorted(dict.fromkeys(valid_options), key=len, reverse=True)
    escaped_options_content_str = '|'.join(re.escape(opt) for opt in sorted_options)

    text = text.rstrip()
    if not text:
        return None
    last_line = text.split('\n')[-1]

    explicit_patterns = [
        rf'[Tt]he\s+(?:\w+\s+)?(?:answer|option)(?:\w+\s+)?(?:\s+to\s+this\s+\w+)?\s+is:?\s*{_WRAPPER_OPEN}\s*({escaped_options_content_str}){_WRAPPER_CLOSE}(?:[\s:,\*)]|\.(?!\d)|$)',
        rf'(?i:Answer)[\*\s]*:?\s*{_WRAPPER_OPEN}\s*({escaped_options_content_str}){_WRAPPER_CLOSE}(?:[\s:,\*)]|\.(?!\d)|$)',
    ]
    standalone_pattern = (
        rf'^[^\w\r\n]*{_WRAPPER_OPEN}\s*({escaped_options_content_str}){_WRAPPER_CLOSE}(?:[\s:\*)]|\.(?!\d))*$'
    )

    for pattern in explicit_patterns + [standalone_pattern]:
        match = _last_regex_match(pattern, last_line)
        if match:
            return match.group(1)

    for pattern in explicit_patterns:
        match = _last_regex_match(pattern, text)
        if match:
            return match.group(1)

    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        match = safe_regex_search(standalone_pattern, stripped)
        if match:
            return match.group(1)

    return None

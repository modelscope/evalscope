import ast
import keyword
import re
import textwrap

from evalscope.api.evaluator import TaskState

_PYTHON_LANG_RE = re.compile(r'(?:python(?:3(?:\.\d+)?)?|py3?)\Z', re.IGNORECASE)
_INLINE_PYTHON_PREFIX_RE = re.compile(r'^(?:python(?:3(?:\.\d+)?)?|py3?)[ \t]+(.+)', re.IGNORECASE | re.DOTALL)
_SINGLE_LANG_RE = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_+#.-]*\Z')
_FENCE_META_RE = re.compile(
    r'(?:\{[^}\r\n]*\}|(?:title|filename|file|hl_lines|linenums|linenos)'
    r'(?:=(?:"[^"\r\n]*"|\'[^\'\r\n]*\'|\S+))?'
    r'(?:[ \t]+(?:title|filename|file|hl_lines|linenums|linenos)'
    r'(?:=(?:"[^"\r\n]*"|\'[^\'\r\n]*\'|\S+))?)*)\Z',
    re.IGNORECASE,
)
_CLEAN_LINE_OPEN_RE = re.compile(
    r'^[ \t]*(?P<ticks>`{3,})[ \t]*(?P<lang>(?:[A-Za-z0-9_][A-Za-z0-9_+#.-]*)?)[ \t]*\r?\n',
    re.MULTILINE,
)
_OPEN_FENCE_RE = re.compile(
    r'^(?P<prefix>[^\r\n`]*?)(?P<ticks>`{3,})(?P<info>[^\r\n`]*)\r?\n',
    re.MULTILINE,
)
_START_FENCE_RE = re.compile(r'^\s*(?P<ticks>`{3,})(?!`)(?P<body>.*?)(?:(?P=ticks)|$)', re.DOTALL)


def _parses_as_python(code: str) -> bool:
    if not code:
        return False
    try:
        ast.parse(code)
        return True
    except (SyntaxError, ValueError):
        return False


def _legacy_extract(block: str) -> str:
    if '```' in block:
        fence = '```python' if '```python' in block else '```'
        block = block.split(fence, 1)[1].split('```', 1)[0]
    return block.strip()


def _normalize_extracted(code: str) -> str:
    stripped = code.strip()
    if not stripped or _parses_as_python(stripped):
        return stripped
    dedented = textwrap.dedent(code).strip()
    return dedented if _parses_as_python(dedented) else stripped


def _classify_info(info: str, at_line_start: bool) -> tuple[str, str] | None:
    stripped = info.strip(' \t')
    if not stripped:
        return ('', '')

    parts = stripped.split(None, 1)
    first = parts[0]
    rest = parts[1] if len(parts) > 1 else ''

    if not rest:
        if _SINGLE_LANG_RE.match(first) and not keyword.iskeyword(first):
            return (first, '')
        return ('', info + '\n') if at_line_start else None

    if _PYTHON_LANG_RE.match(first):
        if _FENCE_META_RE.match(rest):
            return (first, '')
        return (first, rest + '\n')

    if at_line_start and _SINGLE_LANG_RE.match(first) and not keyword.iskeyword(first) and _FENCE_META_RE.match(rest):
        return (first, '')

    if at_line_start:
        return ('', info + '\n')

    return None


def _scan_fenced_blocks(text: str) -> list[tuple[str, str]]:
    """Scan markdown fenced code blocks sequentially from top to bottom as ``(lang, code)`` pairs."""
    blocks: list[tuple[str, str]] = []
    pos = 0
    while m := _OPEN_FENCE_RE.search(text, pos):
        at_line_start = not m.group('prefix').strip(' \t')
        ticks = m.group('ticks')
        info = m.group('info')
        line_end = m.end()

        classified = _classify_info(info, at_line_start)
        if classified is None:
            pos = line_end
            continue
        lang, first_line_code = classified
        has_extra = len(info.strip(' \t').split(None, 1)) > 1 and not first_line_code

        rest = text[line_end:]
        n = len(ticks)

        close = re.search(rf'^[ \t]*`{{{n},}}[ \t]*(?:\r?\n|$)', rest, re.MULTILINE)
        if close is None:
            close = re.search(
                rf'`{{{n},}}[ \t]*(?:\r?\n|$)|^[ \t]*`{{{n},}}(?![ \t]*[A-Za-z0-9_])[^\r\n]*(?:\r?\n|$)',
                rest,
                re.MULTILINE,
            )

        raw_body = rest[: close.start()] if close is not None else rest
        if not at_line_start:
            if (close is None and not _PYTHON_LANG_RE.match(lang)) or _CLEAN_LINE_OPEN_RE.search(raw_body):
                pos = line_end
                continue
        elif (has_extra or first_line_code) and _CLEAN_LINE_OPEN_RE.search(raw_body):
            pos = line_end
            continue

        full_body = first_line_code + raw_body
        if close is not None:
            blocks.append((lang, full_body))
            pos = line_end + close.end()
        else:
            blocks.append((lang, full_body))
            break
    return blocks


def extract_code(block: str) -> str:
    """
    Extract the Python code from a response: the content of its first markdown code block.

    As in the SciCode harness (``extract_python_script`` in ``src/scicode/gen/models.py``), the first
    Python-fenced block (``python``, ``Python``, ``py``, ``python3``, etc.) is used, or else the first
    unlabelled ````` ``` ````` block, and a response without fences is used whole.
    Text outside the block is not Python, and every later subproblem's script includes this code.

    Parameters:
    -----------
    block: str
        A model response, usually a Python code block with markdown-style code fences.

    Returns:
    --------
    str
        The extracted code with the code fences, surrounding text and whitespace removed.

    """
    if '```' not in block:
        return _normalize_extracted(block)

    result: str | None = None
    blocks = _scan_fenced_blocks(block)
    if blocks:
        pool = [(lang, code) for lang, code in blocks if code.strip()] or blocks
        for predicate in (
            lambda lang: bool(_PYTHON_LANG_RE.match(lang)),
            lambda lang: lang == '',
            lambda _lang: True,
        ):
            for lang, code in pool:
                if predicate(lang):
                    result = _normalize_extracted(code)
                    break
            if result is not None:
                break
    elif m := _START_FENCE_RE.match(block):
        raw_body = m.group('body')
        body = raw_body.strip()
        if not body or _PYTHON_LANG_RE.match(body):
            result = _normalize_extracted(block[m.end() :])
        elif prefixed := _INLINE_PYTHON_PREFIX_RE.match(body):
            result = _normalize_extracted(prefixed.group(1))
        else:
            result = _normalize_extracted(raw_body)
    else:
        result = _normalize_extracted(block)

    assert result is not None
    if not _parses_as_python(result):
        legacy = _legacy_extract(block)
        if _parses_as_python(legacy):
            return legacy
    return result


def get_generated_code(state: TaskState) -> list[str]:
    """
    Extract the code generated by the assistant in response to each subproblem posed.

    Parameters:
    -----------
        state: TaskState

    Returns:
    -------
        list[str]
            Each element is the model's solution to a subproblem, preserving subproblem order.

    Raises:
    -------
    AssertionError
        If the number of assistant messages does not match the number of subproblems in the task metadata.

    """
    assistant_messages = [extract_code(message.text) for message in state.messages if message.role == 'assistant']
    assert len(assistant_messages) == len(state.metadata['sub_steps'])
    return assistant_messages


def subproblem_str_to_int(num: str) -> int:
    """
    Extract the subproblem number from a SciCode problem identifier string.

    SciCode subproblem numbers follow the format <main_problem_no>.<subproblem_no>, where both parts are
    stored as strings. This function converts the subproblem number to an integer.

    Parameters:
    -----------
    num: str
        A string representing the problem identifier, formatted as <main_problem_no>.<subproblem_no>.

    Returns:
    -------
    int
        The subproblem number as an integer.

    Example:
    -------
    >>> subproblem_str_to_int("77.1")
    1

    """
    return int(num.split('.')[1])

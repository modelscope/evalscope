# flake8: noqa: E501
import re
from typing import List, Optional, Union

from evalscope.api.evaluator import Choices, Target, TaskState

MULTI_CHOICE_ANSWER_PARSER_VERSION = 'v1.3'

FEW_SHOT_TEMPLATE = r"""Here are some examples of how to answer similar questions:

{fewshot}

""".lstrip()

SINGLE_ANSWER_TEMPLATE = r"""
Answer the following multiple choice question. The entire content of your response should be of the following format: 'ANSWER: [LETTER]' (without quotes) where [LETTER] is one of {letters}.

{question}

{choices}
""".strip()

SINGLE_ANSWER_TEMPLATE_COT = r"""
Answer the following multiple choice question. The last line of your response should be of the following format: 'ANSWER: [LETTER]' (without quotes) where [LETTER] is one of {letters}. Think step by step before answering.

{question}

{choices}
""".strip()

MULTIPLE_ANSWER_TEMPLATE = r"""
Answer the following multiple choice question where multiple answers may be correct. The entire content of your response should be of the following format: 'ANSWER: [LETTERS]' (without quotes) where [LETTERS] is one or more of {letters}.

{question}

{choices}
""".strip()

MULTIPLE_ANSWER_TEMPLATE_COT = r"""
Answer the following multiple choice question where multiple answers may be correct. The last line of your response should be of the following format: 'ANSWER: [LETTERS]' (without quotes) where [LETTERS] is one or more of {letters}. Think step by step before answering.

{question}

{choices}
""".strip()

CHINESE_FEW_SHOT_TEMPLATE = r"""以下是一些示例问题：

{fewshot}

""".lstrip()

CHINESE_SINGLE_ANSWER_TEMPLATE = r"""回答下面的单项选择题，请选出其中的正确答案。你的回答的全部内容应该是这样的格式："答案：[LETTER]"（不带引号），其中 [LETTER] 是 {letters} 中的一个。

问题：{question}
选项：
{choices}
""".lstrip()

CHINESE_SINGLE_ANSWER_TEMPLATE_COT = r"""回答下面的单项选择题，请选出其中的正确答案。你的回答的最后一行应该是这样的格式："答案：[LETTER]"（不带引号），其中 [LETTER] 是 {letters} 中的一个。请在回答前进行一步步思考。

问题：{question}
选项：
{choices}
""".lstrip()

CHINESE_MULTIPLE_ANSWER_TEMPLATE = r"""回答下面的多项选择题，请选出其中的所有正确答案。你的回答的全部内容应该是这样的格式："答案：[LETTERS]"（不带引号），其中 [LETTERS] 是 {letters} 中的一个或多个。
问题：{question}
选项：
{choices}
""".lstrip()

CHINESE_MULTIPLE_ANSWER_TEMPLATE_COT = r"""回答下面的多项选择题，请选出其中的所有正确答案。你的回答的最后一行应该是这样的格式："答案：[LETTERS]"（不带引号），其中 [LETTERS] 是 {letters} 中的一个或多个。请在回答前进行一步步思考。

问题：{question}
选项：
{choices}
""".lstrip()


def unshuffle_choices(choices: Choices) -> Choices:
    # `sorted` returns `list[Choice]`, but for consistency we wrap this back
    # into a `Choices` object
    return Choices(sorted(choices, key=lambda choice: choice.original_position))


def answer_options(choices: Union[Choices, List[str]]) -> str:
    r"""
    Returns the `choices` formatted as a multiple choice question, e.g.:

    ["choice 1", "choice 2", "choice 3"] ->
        "A) choice 1\nB) choice 2\nC) choice 3"
    """
    if isinstance(choices, list):
        choices = Choices(choices)

    indexes = list(range(len(choices)))

    return '\n'.join([f'{answer_character(i)}) {choices[j].value}' for i, j in enumerate(indexes)])


def format_letter_choices(choices: Union[Choices, List[str]]) -> str:
    """
    Returns the `choices` formatted as a letter list, e.g.:

    ["choice 1", "choice 2", "choice 3"] ->
        "A,B,C"
    """
    if isinstance(choices, list):
        choices = Choices(choices)

    indexes = list(range(len(choices)))

    return ','.join([f'{answer_character(i)}' for i in indexes])


def prompt(question: str, choices: Union[Choices, List[str]], template: str, fewshot: Optional[str] = None) -> str:
    if isinstance(choices, list):
        choices = Choices(choices)

    choices_text = answer_options(choices)
    letters = format_letter_choices(choices)
    if not fewshot:
        return template.format(
            choices=choices_text,
            letters=letters,
            question=question,
        )
    else:
        return template.format(
            choices=choices_text,
            letters=letters,
            question=question,
            fewshot=fewshot,
        )


def format_example(
    question: str,
    choices: Choices,
    answer: Target,
) -> str:
    """Format a single example for few-shot learning.

    Args:
        question (str): The question text.
        choices (list[str]): The list of choices.
        answer (list[str]): The correct answers.

    Returns:
        str: Formatted example string.
    """
    choices_text = answer_options(choices)
    return f'{question}\n{choices_text}\nANSWER: {answer.compact()}'


# The answer marker itself.  Locating markers separately from the label keeps a greedy label
# pattern from swallowing the next marker, which would hide it from the scan below.  Emphasis may
# close before the colon ('**Answer**: B'), as the simple-evals parser accepts by stripping '**'.
_ANSWER_MARKER_RE = re.compile(r'(?i)ANSWER\s*\**\s*:\s*\**\s*')
_ANSWER_MARKER_ZH_RE = re.compile(r'答案\s*\**\s*[:：]\s*\**\s*')

# After A-Z, answer_character uses numeric labels such as 10 and 51.
_OPTION_LABEL = r'(?:[A-Za-z]|\d+)'
_SINGLE_BRACKETED_LABEL_RE = re.compile(
    rf'[\(\[（【]\s*((?P<first_label>{_OPTION_LABEL})(?:\s*[,，/、]\s*{_OPTION_LABEL})*)\s*[\)\]）】]'
)

# Accept multi-select forms such as '[AD]', '[A D]', and '[A,D]'.
# Use one separator class to avoid ambiguous whitespace matching and exponential backtracking.
_MULTI_BRACKETED_LABEL_RE = re.compile(r'[\(\[（【]\s*([A-Za-z\d](?:[\s,，/、]*[A-Za-z\d])*)\s*[\)\]）】]')

# Math typesetting a model may wrap the label in: '$B$', '\\(B\\)', '\\boxed{B}', '$\\boxed{\\text{B}}$'.
_LATEX_LABEL_PREFIX_RE = re.compile(r'(?:(?:\$+|\\\(|\\(?:boxed|fbox|text|textbf|mathbf|mathrm)\s*\{)\s*)*')

_PLAIN_LABEL_RE = re.compile(r'([A-Za-z\d][A-Za-z\d ,，/、]*)')
_PLAIN_LABEL_ZH_RE = re.compile(r'([A-Za-z0-9][A-Za-z0-9 ,，/、]*)')

_LABEL_TOKEN_RE = re.compile(r'[A-Za-z\d]+')

# Words and punctuation a model may place between labels when listing several of them ('A, B', 'A and B').
_LABEL_CONNECTORS = {'and', 'or'}
_LABEL_CONNECTOR_RE = re.compile(r'\s+(?:and|or)\s+', re.IGNORECASE)
_LABEL_SEPARATORS = frozenset(',，/、')
_CJK_RE = re.compile(r'[\u4e00-\u9fff]')
_DOTTED_ABBREV_TAIL_RE = re.compile(r'^\.\s*([a-z])\.')
_DOTTED_ABBREV_PAIRS = frozenset({('a', 'm'), ('c', 'f'), ('e', 'g'), ('i', 'e'), ('p', 'm'), ('p', 's'), ('q', 'e')})
_SUBTRACTION_TAIL_RE = re.compile(r'^-\s*(?:\d|[A-Za-z]\s*=)')
_LATIN_ABBREV_PAIRS = frozenset({'cf', 'eg', 'et', 'ie', 'vs'})
_LOWERCASE_PROSE_WORDS = frozenset(
    {
        'ace',
        'add',
        'age',
        'ago',
        'ah',
        'aid',
        'aim',
        'air',
        'almost',
        'am',
        'an',
        'and',
        'any',
        'are',
        'art',
        'as',
        'at',
        'bad',
        'bed',
        'beg',
        'below',
        'best',
        'big',
        'bit',
        'box',
        'boy',
        'buy',
        'by',
        'cab',
        'can',
        'car',
        'cat',
        'dab',
        'dad',
        'day',
        'die',
        'dig',
        'do',
        'dog',
        'dry',
        'ear',
        'eat',
        'eh',
        'empty',
        'end',
        'etc',
        'ex',
        'far',
        'fed',
        'few',
        'fig',
        'first',
        'fit',
        'fix',
        'fly',
        'for',
        'fox',
        'fun',
        'get',
        'go',
        'god',
        'got',
        'ha',
        'had',
        'has',
        'hat',
        'he',
        'her',
        'hi',
        'hid',
        'him',
        'his',
        'hit',
        'ho',
        'hot',
        'how',
        'ice',
        'id',
        'if',
        'in',
        'is',
        'it',
        'its',
        'job',
        'joy',
        'key',
        'kid',
        'know',
        'law',
        'lay',
        'led',
        'leg',
        'let',
        'lie',
        'lot',
        'low',
        'ma',
        'man',
        'map',
        'may',
        'me',
        'men',
        'most',
        'my',
        'new',
        'no',
        'nor',
        'not',
        'now',
        'of',
        'oh',
        'oil',
        'ok',
        'old',
        'on',
        'one',
        'or',
        'our',
        'out',
        'own',
        'ox',
        'pa',
        'pay',
        'per',
        'pi',
        'put',
        'ran',
        'raw',
        're',
        'red',
        'rid',
        'row',
        'run',
        'sad',
        'sat',
        'saw',
        'say',
        'sea',
        'set',
        'she',
        'sit',
        'six',
        'sky',
        'so',
        'son',
        'sum',
        'sun',
        'tax',
        'tea',
        'ten',
        'the',
        'tie',
        'tip',
        'to',
        'top',
        'try',
        'two',
        'up',
        'us',
        'use',
        'via',
        'war',
        'was',
        'way',
        'we',
        'who',
        'why',
        'win',
        'won',
        'yes',
        'yet',
        'you',
    }
)
_JUSTIFICATION_STARTERS = frozenset(
    {
        'applies',
        'are',
        'because',
        'fits',
        'hence',
        'is',
        'matches',
        'since',
        'therefore',
        'thus',
    }
)
_LIST_CAUSAL_STARTERS = frozenset({'because', 'hence', 'since', 'therefore', 'thus'})
_LIST_PREDICATE_STARTERS = frozenset({'all', 'apply', 'are', 'both', 'fit', 'match', 'were'})
_DANGLING_CONNECTOR_FOLLOWERS = frozenset({'no', 'none', 'not', 'nothing', 'only', 'that'})
_NEGATION_WORDS = frozenset(
    {
        'cannot',
        'contradict',
        'contradicts',
        'distractor',
        'distractors',
        'eliminated',
        'error',
        'excluded',
        'fail',
        'fails',
        'false',
        'impossible',
        'inaccurate',
        'incorrect',
        'invalid',
        'mismatch',
        'mistake',
        'neither',
        'never',
        'no',
        'none',
        'nor',
        'not',
        'opposite',
        'rejected',
        'ruled',
        'untrue',
        'violate',
        'violates',
        'wrong',
    }
)
_CJK_NEGATIONS = ('错', '不', '非', '误', '假', '干扰', '排除')


# A closing emphasis run and any punctuation a model put after it: '45**.' or '45*,'.  That punctuation
# sits outside the answer, so it goes with the markers; unbolded values keep theirs ('ANSWER: 3.5.').
_CLOSING_EMPHASIS_RE = re.compile(r'\*+[\s.,;:!?)\]]*$')


def extract_answer_line(text: str) -> Optional[str]:
    """Text after the last 'ANSWER:' marker carrying a value, up to its line end, without bold markers.

    The marker is matched like the multiple-choice parser does, in any case and inside or around
    markdown bold ('**ANSWER: 45**', 'ANSWER: **45**', '**Answer**: 45', 'Answer: 45').  Punctuation
    after a closing bold run is dropped with it ('**ANSWER: 45**.' -> '45'); unbolded values keep theirs
    ('ANSWER: 3.5.').
    Returns None without a marker carrying a value.
    """
    markers = list(_ANSWER_MARKER_RE.finditer(text or ''))
    for marker in reversed(markers):
        value = text[marker.end() :].split('\n', 1)[0].strip()
        has_opening_emphasis = marker.group(0).rstrip().endswith('*') or text[: marker.start()].endswith('*')
        if has_opening_emphasis:
            value = _CLOSING_EMPHASIS_RE.sub('', value)
        value = value.strip('*').strip()
        # An echoed prompt placeholder must not hide an earlier real answer.
        if value and not value.upper().startswith(('[LETTER]', '[ANSWER]')):
            return value
    return None


def _fallback_parse_answer(completion: str, allowed_options: set[str]) -> Optional[set[str]]:
    stripped = completion.strip()
    if stripped.isascii():
        stripped = stripped.upper()
    if stripped in allowed_options:
        return {stripped}
    return None


def _is_label_word(word: str, allowed_options: set[str]) -> bool:
    return word in allowed_options or set(word).issubset(allowed_options)


def _is_lowercase_label_word(
    word: str,
    allowed_options: set[str],
    multiple_correct: bool,
    bracketed: bool = False,
) -> bool:
    if not (word.isascii() and word.islower()):
        return False
    upper = word.upper()
    if upper in allowed_options:
        return True
    if not multiple_correct or word in _LOWERCASE_PROSE_WORDS:
        return False
    if len(set(upper)) != len(upper) or not set(upper).issubset(allowed_options):
        return False
    return bracketed or len(upper) == 2 or all(a < b for a, b in zip(upper, upper[1:]))


def _has_english_negation(clause: str) -> bool:
    first_sentence = re.split(r'[。；！？.;!?\r\n]', clause, maxsplit=1)[0]
    return any(m.group(0).lower() in _NEGATION_WORDS for m in _LABEL_TOKEN_RE.finditer(first_sentence))


def _has_cjk_negation(clause: str) -> bool:
    cjk_clause = re.split(r'[，。；！？,.;!?\r\n]', clause, maxsplit=1)[0]
    if cjk_clause.startswith(('因为', '由于', '都', '均', '全')):
        return False
    return any(neg in cjk_clause for neg in _CJK_NEGATIONS)


def _after_has_negation(clause: str) -> bool:
    return _has_english_negation(clause) or _has_cjk_negation(clause)


def _closes_lowercase_capture(word: str, capture_tail: str, after_capture: str, *, is_first_token: bool) -> bool:
    """Whether the boundary stopping a plain-label capture closes a trailing lower-case label.

    `_PLAIN_LABEL_RE` stops at the first character outside `[A-Za-z0-9 ,，/、]`, which can be a
    real label closer (line end, clause punctuation, closing emphasis or math wrapper, CJK prose)
    or mid-expression punctuation inside a justification (`B, e.g. ...`, `B, e. g. ...`, `B, c=3`).
    """
    if any(sep in capture_tail for sep in _LABEL_SEPARATORS):
        return True
    if not after_capture or after_capture[0] in '\r\n\t':
        return True
    ch = after_capture[0]
    if ch in '。；！？!?}$':
        return True
    if is_first_token and ch in ')]）】':
        return True
    if after_capture.startswith((r'\)', '</', '<|')):
        return True
    if ch in '([（【' and (' ' in capture_tail or ch in '（【'):
        inner = re.split(r'[\)\]）】\r\n]', after_capture[1:], maxsplit=1)[0]
        return is_first_token or not _after_has_negation(inner)
    if ch == '：':
        return is_first_token or not _after_has_negation(after_capture[1:])
    if ch == '*':
        rest = after_capture.lstrip('*')
        return not rest or not rest[0].isalnum()
    if ch == '.':
        abbrev = _DOTTED_ABBREV_TAIL_RE.match(after_capture)
        if abbrev and (word, abbrev.group(1)) in _DOTTED_ABBREV_PAIRS:
            return False
        if not is_first_token and len(after_capture) > 1 and after_capture[1].isalnum():
            return False
        return True
    if ch == ';':
        return len(after_capture) == 1 or not after_capture[1].isalnum()
    if ch == ':':
        if len(after_capture) > 1 and after_capture[1].isalnum():
            return False
        if not is_first_token and ' ' in capture_tail:
            return False
        return is_first_token or not _after_has_negation(after_capture[1:])
    if ch in '–—':
        return is_first_token or not _after_has_negation(after_capture[1:])
    if ch == '-' and ' ' in capture_tail and after_capture.startswith('- '):
        if is_first_token:
            return True
        return not _SUBTRACTION_TAIL_RE.match(after_capture) and not _after_has_negation(after_capture[1:])
    if _CJK_RE.match(ch):
        return is_first_token or not _has_cjk_negation(after_capture)
    return False


def _label_prefix(
    capture: str,
    allowed_options: set[str],
    bracketed: bool = False,
    multiple_correct: bool = False,
    after_capture: str = '',
    in_brackets: bool = False,
) -> str:
    """Leading part of a capture that holds nothing but labels of the current sample.

    Models routinely justify the choice in the same breath ('ANSWER: B, not C'), and a
    capture rejected as a whole loses the label with the prose: the reply then reaches
    `_fallback_parse_answer`, which only accepts an unambiguous single-letter output
    and otherwise reports no answer.  A connector between two labels ('A and B', 'A or B')
    separates list items and is stepped over; a connector anywhere else ends the answer.
    Lower-case labels count before space-separated justifications or when closed by a
    wrapper, punctuation, another label or a real line/clause end, while English prose,
    distractor clauses and mid-token truncations ('a dog', 'B, c is wrong', 'B, e.g. ...',
    'B, c=3', 'bad') are not read as extra labels.
    """
    tokens = list(_LABEL_TOKEN_RE.finditer(capture))
    valid = [False] * len(tokens)
    after_has_neg: Optional[bool] = None
    capture_has_neg = False
    for i in range(len(tokens) - 1, -1, -1):
        if i + 1 < len(tokens):
            gap = capture[tokens[i].end() : tokens[i + 1].start()]
            next_lower = tokens[i + 1].group(0).lower()
            if any(c in gap for c in '\r\n') or next_lower in _LIST_CAUSAL_STARTERS:
                capture_has_neg = False
                after_has_neg = False
            elif any(sep in gap for sep in _LABEL_SEPARATORS) and next_lower in _NEGATION_WORDS:
                capture_has_neg = False
                after_has_neg = False
            else:
                capture_has_neg = capture_has_neg or next_lower in _NEGATION_WORDS
        word = tokens[i].group(0)
        if _is_label_word(word, allowed_options):
            valid[i] = True
            continue
        if not _is_lowercase_label_word(word, allowed_options, multiple_correct, bracketed=in_brackets):
            continue
        if not in_brackets and i > 0 and word in _LATIN_ABBREV_PAIRS:
            continue
        prev_has_sep = i == 0 or any(
            sep in capture[tokens[i - 1].end() : tokens[i].start()] for sep in _LABEL_SEPARATORS
        )
        if i + 1 == len(tokens):
            next_has_sep = _closes_lowercase_capture(
                word,
                capture[tokens[i].end() :],
                after_capture,
                is_first_token=i == 0,
            )
        else:
            next_has_sep = any(sep in capture[tokens[i].end() : tokens[i + 1].start()] for sep in _LABEL_SEPARATORS)
        if len(word) > 1:
            if prev_has_sep and next_has_sep:
                valid[i] = True
            elif i == 0 and i + 1 < len(tokens):
                next_word = tokens[1].group(0).lower()
                if next_word in _LIST_PREDICATE_STARTERS and after_has_neg is None:
                    after_has_neg = _after_has_negation(after_capture)
                valid[i] = next_word in _LIST_CAUSAL_STARTERS or (
                    next_word in _LIST_PREDICATE_STARTERS and not (capture_has_neg or bool(after_has_neg))
                )
        elif bracketed or next_has_sep:
            valid[i] = True
        elif i + 1 < len(tokens):
            next_raw = tokens[i + 1].group(0)
            next_word = next_raw.lower()
            if i > 0 and after_has_neg is None:
                after_has_neg = _after_has_negation(after_capture)
            clause_has_neg = capture_has_neg or bool(after_has_neg)
            next_is_valid_label = (
                valid[i + 1]
                and not (word in {'a', 'i'} and not next_raw[0].islower())
                and (i == 0 or not clause_has_neg)
            )
            if next_word in _LABEL_CONNECTORS:
                after_conn = tokens[i + 2].group(0).lower() if i + 2 < len(tokens) else ''
                connector_joins_label = i + 2 < len(tokens) and valid[i + 2] and (i == 0 or not clause_has_neg)
                if i == 0:
                    dangling_ok = (
                        word not in {'a', 'i'}
                        or (word == 'a' and (next_word == 'and' or after_conn not in {'', 'an'}))
                        or (word == 'i' and after_conn in _DANGLING_CONNECTOR_FOLLOWERS)
                    )
                else:
                    dangling_ok = after_conn in _DANGLING_CONNECTOR_FOLLOWERS
                valid[i] = connector_joins_label or dangling_ok
            else:
                if i == 0:
                    cjk_numeric_value = (
                        word == 'a'
                        and next_raw.isdigit()
                        and not valid[1]
                        and bool(_CJK_RE.search(after_capture.split('\n', 1)[0]))
                    )
                    precedes_justification = (
                        word not in {'a', 'i'} or next_word in _JUSTIFICATION_STARTERS or cjk_numeric_value
                    )
                else:
                    precedes_justification = next_word in _LIST_CAUSAL_STARTERS or (
                        next_word in _LIST_PREDICATE_STARTERS and not clause_has_neg
                    )
                valid[i] = next_is_valid_label or precedes_justification

    end = 0
    for i, token in enumerate(tokens):
        if valid[i]:
            end = token.end()
            continue
        # Skip a connector only when another label follows it, so prose such as
        # 'B, not C' or 'B and that is why' cannot swallow later labels.
        follows_label = end > 0
        precedes_label = i + 1 < len(tokens) and valid[i + 1]
        if follows_label and precedes_label and token.group(0).lower() in _LABEL_CONNECTORS:
            continue
        break
    return capture[:end]


def _labels_after_marker(
    tail: str,
    plain_label_re: re.Pattern,
    allowed_options: set[str],
    bracketed_label_re: re.Pattern = _SINGLE_BRACKETED_LABEL_RE,
    multiple_correct: bool = False,
) -> str:
    """Labels the text after one answer marker starts with, past any math wrapper; '' without one."""
    tail = tail[_LATEX_LABEL_PREFIX_RE.match(tail).end() :]
    for label_re in (bracketed_label_re, plain_label_re):
        label = label_re.match(tail)
        if label is None:
            continue
        # Check the whole first label before _label_prefix can treat its digits as separate choices.
        first_label = label['first_label'].upper() if label_re is _SINGLE_BRACKETED_LABEL_RE else None
        if first_label is not None and first_label not in allowed_options:
            continue
        is_bracketed = label_re is not plain_label_re
        prefix = _label_prefix(
            label.group(1),
            allowed_options,
            bracketed=label_re is _SINGLE_BRACKETED_LABEL_RE,
            multiple_correct=multiple_correct,
            after_capture='' if is_bracketed else tail[label.end() :],
            in_brackets=is_bracketed,
        )
        if prefix:
            return prefix
    return ''


def _last_labelled_answer(
    text: str,
    marker_re: re.Pattern,
    plain_label_re: re.Pattern,
    allowed_options: set[str],
    bracketed_label_re: re.Pattern = _SINGLE_BRACKETED_LABEL_RE,
    multiple_correct: bool = False,
) -> Optional[str]:
    """Label of the last answer marker that is actually followed by one.

    Reasoning models restate the required format and revise themselves mid-thought, so an
    earlier marker may carry an echoed placeholder or a choice the model went on to reject.
    """
    for marker in reversed(list(marker_re.finditer(text))):
        prefix = _labels_after_marker(
            text[marker.end() :],
            plain_label_re,
            allowed_options,
            bracketed_label_re,
            multiple_correct=multiple_correct,
        )
        if prefix:
            return prefix
    return None


def parse_single_choice(text: str, allowed_options: set[str]) -> Optional[str]:
    """The one option label on the last 'ANSWER:' line, or None.

    For adapters whose options are part of the question text rather than `Sample.choices`.  Only the
    last marker carrying a value is read (see `extract_answer_line`), with the wrapper and label
    handling of `parse_answers`; when that line holds no single label the result is None, never an
    answer from an earlier marker the model went on to replace.  A line listing several labels
    ('C, D', 'A and B') is not a single choice.  A lower-case label counts before a space-separated
    justification or when punctuation, a wrapper or the line end closes it ('(b) because ...',
    'b because it fits', 'b, not c', '\\boxed{b}', 'b'); prose such as 'a dog' does not.
    Adapters that score with it should set `answer_parser_version = MULTI_CHOICE_ANSWER_PARSER_VERSION`.
    """
    line = extract_answer_line(text or '')
    if line is None:
        return None
    matched = _labels_after_marker(line, _PLAIN_LABEL_RE, allowed_options).strip().rstrip('.').upper()
    return matched if matched in allowed_options else None


def parse_answers(state: TaskState, multiple_correct: bool = False, completion: Optional[str] = None) -> set[str]:
    """
    Convenience function for extracting answers from the state output.

    The generated response must be in the format 'ANSWER: <answers>',
    otherwise we can't extract what the model thinks is "true". We can be a
    bit flexible whether these are "AB" vs "A,B" vs "A B".

    However, if the answer isn't in the expected format the model has
    failed in the task so we'll ultimately just mark it as incorrect

    Args:
        state: The task state holding the model output and the available choices.
        multiple_correct: Whether more than one choice may be correct.
        completion: Text to parse answers from. Defaults to the raw model completion;
            callers inside `extract_answer` should pass the filtered prediction so that
            configured filters (e.g. `remove_until`) actually take effect.
    """
    text = state.output.completion if completion is None else completion

    allowed_options = set(answer_character(i) for i in range(len(state.choices)))

    matched = _last_labelled_answer(
        text,
        _ANSWER_MARKER_RE,
        _PLAIN_LABEL_RE,
        allowed_options,
        bracketed_label_re=_MULTI_BRACKETED_LABEL_RE if multiple_correct else _SINGLE_BRACKETED_LABEL_RE,
        multiple_correct=multiple_correct,
    )

    if matched is None:
        return _fallback_parse_answer(text, allowed_options) or set()

    # Strip trailing period / full stop and normalize ASCII option letters to upper case.
    matched = matched.strip().rstrip('.').upper()

    if multiple_correct:
        # Match must contain only the allowed choices
        # (may be separated by commas, slashes, spaces, the words 'and'/'or', or nothing at all)

        matched = _LABEL_CONNECTOR_RE.sub(',', matched)

        matched = matched.replace(' ', '')

        # The label patterns also accept full-width separators, which the split below would
        # otherwise keep inside the label and turn a valid multi-select answer into no answer.
        matched = matched.replace('，', ',').replace('、', ',').replace('/', ',')

        split_comma = set(matched.split(','))
        if split_comma.issubset(allowed_options):
            answers = split_comma
            return answers

        # 'AB,CD' also lists the labels one by one; split it into single characters.
        split_nothing = set(matched.replace(',', ''))
        if split_nothing.issubset(allowed_options):
            answers = split_nothing
            return answers

    else:
        # Match must contain a single letter in the allowed choices
        if matched in allowed_options:
            answers = {matched}
            return answers

    return set()


def parse_answers_zh(state: TaskState, multiple_correct: bool = False, completion: Optional[str] = None) -> set[str]:
    """
    Convenience function for extracting answers from the state output in Chinese format.

    The generated response must be in the format '答案：选项',
    otherwise we can't extract what the model thinks is "true". We can be a
    bit flexible whether these are "AB" vs "A,B" vs "A B".

    Args:
        state: The task state holding the model output and the available choices.
        multiple_correct: Whether more than one choice may be correct.
        completion: Text to parse answers from. Defaults to the raw model completion;
            callers inside `extract_answer` should pass the filtered prediction so that
            configured filters (e.g. `remove_until`) actually take effect.
    """
    text = state.output.completion if completion is None else completion

    allowed_options = set(answer_character(i) for i in range(len(state.choices)))

    matched = _last_labelled_answer(
        text,
        _ANSWER_MARKER_ZH_RE,
        _PLAIN_LABEL_ZH_RE,
        allowed_options,
        bracketed_label_re=_MULTI_BRACKETED_LABEL_RE if multiple_correct else _SINGLE_BRACKETED_LABEL_RE,
        multiple_correct=multiple_correct,
    )

    if matched is None:
        return _fallback_parse_answer(text, allowed_options) or set()

    matched = matched.strip().rstrip('。.').upper()

    if multiple_correct:
        # Handle comma-separated or continuous letters. Mirror the English path: an ideographic
        # comma or a slash between labels is a separator, so normalize them to a plain comma
        # before splitting. Without this, a multi-select answer such as '答案：A、C' or '答案：A/C'
        # kept only its first label and was scored as wrong.
        matched = _LABEL_CONNECTOR_RE.sub(',', matched)
        matched = matched.replace(' 和 ', '').replace(' ', '')
        matched = matched.replace('，', ',').replace('、', ',').replace('/', ',')
        split_comma = set(matched.split(','))
        if split_comma.issubset(allowed_options):
            return split_comma
        split_nothing = set(matched.replace(',', ''))
        return split_nothing if split_nothing.issubset(allowed_options) else set()
    else:
        # Single answer
        return {matched} if matched in allowed_options else set()


def set_choices_based_on_generated_response(state: TaskState, answers: set[str]) -> None:
    true_answers = [answer_index(letter) for letter in answers]

    for i in range(len(state.choices)):
        if i in true_answers:
            state.choices.mark_choice(i, True)
        else:
            state.choices.mark_choice(i, False)


def valid_template(template: str) -> bool:
    """Check if a template has the required capture groups for a multiple choice question"""
    return bool(re.search(r'\{question\}', template) and re.search(r'\{choices\}', template))


class MultipleChoiceTemplate:
    """
    Templates for multiple choice questions.
    """

    SINGLE_ANSWER = SINGLE_ANSWER_TEMPLATE
    SINGLE_ANSWER_COT = SINGLE_ANSWER_TEMPLATE_COT
    MULTIPLE_ANSWER = MULTIPLE_ANSWER_TEMPLATE
    MULTIPLE_ANSWER_COT = MULTIPLE_ANSWER_TEMPLATE_COT
    CHINESE_FEW_SHOT_TEMPLATE = CHINESE_FEW_SHOT_TEMPLATE
    CHINESE_SINGLE_ANSWER_TEMPLATE = CHINESE_SINGLE_ANSWER_TEMPLATE
    CHINESE_SINGLE_ANSWER_TEMPLATE_COT = CHINESE_SINGLE_ANSWER_TEMPLATE_COT
    CHINESE_MULTIPLE_ANSWER_TEMPLATE = CHINESE_MULTIPLE_ANSWER_TEMPLATE
    CHINESE_MULTIPLE_ANSWER_TEMPLATE_COT = CHINESE_MULTIPLE_ANSWER_TEMPLATE_COT


def answer_character(index: int) -> str:
    r"""
    Helper to go from array index to char, for example:

        0 -> 'A', 1 -> 'B', etc
    """
    if index < 26:
        return chr(ord('A') + index)
    else:
        return str(index - 25)


def answer_index(char: str) -> int:
    r"""
    Helper to go from char to array index, for example:

        'A' -> 0, 'B' -> 1, etc
    """
    if char.isalpha() or char == ',' or char == ' ':
        return ord(char.upper()) - ord('A')
    elif char.isnumeric():
        return 25 + int(char)
    else:
        raise ValueError(f'Unepxected multiple choice answer: {char} (must be a letter or number)')

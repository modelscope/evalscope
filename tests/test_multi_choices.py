import subprocess
import sys
import textwrap
from typing import Optional

import pytest

from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.utils.multi_choices import (
    MULTI_CHOICE_ANSWER_PARSER_VERSION,
    extract_answer_line,
    parse_answers,
    parse_answers_zh,
    parse_single_choice,
)

CHOICES = ['first', 'second', 'third', 'fourth']

THINKING_COMPLETION = (
    'We need answer physics. The last line should be of the format ANSWER: [LETTER].\n\n'
    'Energy conservation gives option B.\n\nNeed answer.</think>ANSWER: B'
)


def _make_state(completion: str) -> TaskState:
    sample = Sample(input='question', choices=list(CHOICES), target='B')
    return TaskState(
        model='mock',
        sample=sample,
        output=ModelOutput.from_content(model='mock', content=completion),
    )


def test_parse_answers_plain() -> None:
    assert parse_answers(_make_state('ANSWER: B')) == {'B'}


@pytest.mark.parametrize(
    ('answers', 'expected'),
    [
        (['10'], {'10'}),
        (['[9]'], {'9'}),
        (['[10]'], {'10'}),
        (['(51)'], {'51'}),
        (['【51】'], {'51'}),
        (['[52]'], set()),
        (['[1,0]'], {'1'}),
        (['[10,0]'], {'10'}),
        (['[LETTER]'], set()),
        (['[9]', '[52]'], {'9'}),
        (['B', '[A,C]'], set()),
    ],
)
def test_banking77_numeric_single_choice_labels(answers: list[str], expected: set[str]) -> None:
    adapter = get_benchmark('banking77', TaskConfig())
    sample = adapter.record_to_sample({'text': 'Wrong exchange rate for a cash withdrawal.', 'label': 76})
    state = TaskState(model='mock', sample=sample)
    for marker, parser in [('ANSWER: ', parse_answers), ('答案：', parse_answers_zh)]:
        completion = '\n'.join(marker + answer for answer in answers)
        assert parser(state, completion=completion) == expected


@pytest.mark.parametrize(('answer', 'expected'), [('[A, x]', 'A'), ('[A, Z]', 'A'), ('[B, 1]', 'B')])
def test_single_choice_bracketed_label_before_invalid_option(answer: str, expected: str) -> None:
    assert parse_answers(_make_state(f'ANSWER: {answer}')) == {expected}
    assert parse_answers_zh(_make_state(f'答案：{answer}')) == {expected}


def test_parse_answers_trailing_period_and_lowercase_keyword() -> None:
    assert parse_answers(_make_state('Some reasoning.\nANSWER: C.')) == {'C'}
    assert parse_answers(_make_state('Some reasoning.\nanswer: D')) == {'D'}


def test_parse_answers_multiple_correct() -> None:
    assert parse_answers(_make_state('reasoning\nANSWER: A,B'), multiple_correct=True) == {'A', 'B'}
    assert parse_answers(_make_state('reasoning\nANSWER: AB'), multiple_correct=True) == {'A', 'B'}


def test_parse_answers_multiple_correct_connector_words() -> None:
    """'A and B' / 'A or B' list two labels; the connector must not truncate the answer.

    Regression test: the connector used to end the label prefix, so only its first label
    was scored and the multi-select answer was marked wrong.
    """
    assert parse_answers(_make_state('reasoning\nANSWER: A and B'), multiple_correct=True) == {'A', 'B'}
    assert parse_answers(_make_state('reasoning\nANSWER: B or C'), multiple_correct=True) == {'B', 'C'}
    assert parse_answers(_make_state('reasoning\nANSWER: A and B and D'), multiple_correct=True) == {'A', 'B', 'D'}
    assert parse_answers(_make_state('reasoning\nANSWER: A, B and C'), multiple_correct=True) == {'A', 'B', 'C'}
    assert parse_answers(_make_state('reasoning\nANSWER: A AND B'), multiple_correct=True) == {'A', 'B'}
    assert parse_answers(_make_state('reasoning\nANSWER: B Or C'), multiple_correct=True) == {'B', 'C'}


def test_parse_answers_multiple_correct_slash_and_ideographic_comma() -> None:
    """A slash or an ideographic comma between labels is a separator, not the end of them."""
    assert parse_answers(_make_state('reasoning\nANSWER: A/B'), multiple_correct=True) == {'A', 'B'}
    assert parse_answers(_make_state('reasoning\nANSWER: A/B/C'), multiple_correct=True) == {'A', 'B', 'C'}
    assert parse_answers(_make_state('reasoning\nANSWER: A、B'), multiple_correct=True) == {'A', 'B'}
    assert parse_answers(_make_state('reasoning\nANSWER: (A/B)'), multiple_correct=True) == {'A', 'B'}


def test_parse_answers_multiple_correct_full_width_comma() -> None:
    """A full-width comma between labels separates them in the unbracketed form too.

    Regression test: the bracketed pattern and the Chinese parser already read ``，`` as a
    separator, and the splitting below normalizes it to a plain comma, but the plain-label
    pattern stopped at it. 'ANSWER: A，C' therefore kept only its first label and a correct
    multi-select answer was scored as wrong.
    """
    assert parse_answers(_make_state('reasoning\nANSWER: A，C'), multiple_correct=True) == {'A', 'C'}
    assert parse_answers(_make_state('reasoning\nANSWER: A，B，D'), multiple_correct=True) == {'A', 'B', 'D'}
    assert parse_answers(_make_state('reasoning\nANSWER: A， B'), multiple_correct=True) == {'A', 'B'}
    # A full-width comma now scores exactly like its ASCII spelling.
    assert parse_answers(_make_state('reasoning\nANSWER: A，C')) == parse_answers(
        _make_state('reasoning\nANSWER: A,C')
    )


def test_parse_answers_connector_joins_labels_only() -> None:
    """A connector is stepped over only when another label follows it.

    Otherwise prose naming extra labels ('B, not C', 'A and then B is right') would be
    swallowed into the answer.
    """
    assert parse_answers(_make_state('reasoning\nANSWER: B, not C'), multiple_correct=True) == {'B'}
    assert parse_answers(_make_state('reasoning\nANSWER: B and not C'), multiple_correct=True) == {'B'}
    assert parse_answers(_make_state('reasoning\nANSWER: A and then B is right'), multiple_correct=True) == {'A'}
    assert parse_answers(_make_state('reasoning\nANSWER: A and'), multiple_correct=True) == {'A'}
    assert parse_answers(_make_state('reasoning\nANSWER: A and no others'), multiple_correct=True) == {'A'}


def test_parse_answers_ignores_echoed_prompt_placeholder() -> None:
    """The model may restate the required format before giving the real answer.

    The echoed `ANSWER: [LETTER]` placeholder must not shadow the actual answer,
    even when the answer is not at the start of a line (e.g. it directly follows
    an unpaired `</think>` tag emitted by reasoning models).
    """
    assert parse_answers(_make_state(THINKING_COMPLETION)) == {'B'}


def test_parse_answers_bracketed_letter() -> None:
    assert parse_answers(_make_state('reasoning\nANSWER: [B]')) == {'B'}


TRAILING_SENTENCE = '\nLet me know if you need more.'

WRAPPED_ANSWER_LINES = [
    'ANSWER: B',
    'ANSWER: (B)',
    'ANSWER: [B]',
    'ANSWER: **B**',
    'ANSWER: (B) 300',
    '### Final Answer: **(B) 300**',
]


def test_parse_answers_wrapped_label_does_not_depend_on_trailing_text() -> None:
    """A wrapped label must be parsed, not guessed from the last capital in the reply.

    Regression test: these forms used to reach `_fallback_parse_answer`, which returns the
    last upper-case character of the whole reply. They therefore appeared to work whenever the
    chosen label happened to be that character, and silently broke as soon as any prose
    followed - scoring a correct answer as a miss.
    """
    for answer_line in WRAPPED_ANSWER_LINES:
        assert parse_answers(_make_state(f'reasoning\n{answer_line}')) == {'B'}, answer_line
        assert parse_answers(_make_state(f'reasoning\n{answer_line}{TRAILING_SENTENCE}')) == {'B'}, answer_line


def test_parse_answers_wrapped_multiple_answers() -> None:
    assert parse_answers(_make_state('reasoning\nANSWER: (A, C)'), multiple_correct=True) == {'A', 'C'}


def test_parse_answers_wrapped_multiple_answers_full_width_comma() -> None:
    """The bracketed pattern accepts a full-width comma, so the splitting must too.

    Otherwise the label is captured but never split, and a valid multi-select answer is
    recorded as no answer at all.
    """
    assert parse_answers(_make_state('reasoning\nANSWER: (A，C)'), multiple_correct=True) == {'A', 'C'}
    assert parse_answers_zh(_make_state('推理过程\n答案：（A，C）'), multiple_correct=True) == {'A', 'C'}


def test_parse_answers_zh_multiple_correct_slash_and_ideographic_comma() -> None:
    """An unbracketed slash or ideographic comma between labels is a separator, not the end.

    Mirrors ``test_parse_answers_multiple_correct_slash_and_ideographic_comma`` for the Chinese
    parser. The plain-label pattern used to stop at ``、`` / ``/``, so a multi-select answer such
    as ``答案：A、C`` kept only its first label and was scored as wrong.
    """
    assert parse_answers_zh(_make_state('推理过程\n答案：A、C'), multiple_correct=True) == {'A', 'C'}
    assert parse_answers_zh(_make_state('推理过程\n答案：A/C'), multiple_correct=True) == {'A', 'C'}
    assert parse_answers_zh(_make_state('推理过程\n答案：A、B、D'), multiple_correct=True) == {'A', 'B', 'D'}
    assert parse_answers_zh(_make_state('推理过程\n答案：A，C'), multiple_correct=True) == {'A', 'C'}


def test_parse_answers_zh_multiple_correct_space_separated() -> None:
    """A space between labels ('A, C', 'A C') does not end a Chinese multi-select answer.

    The English plain-label pattern already allows spaces; the Chinese one stopped at the
    first space, so '答案：A, C' was read as 'A' and a correct answer was scored as wrong.
    """
    assert parse_answers_zh(_make_state('推理过程\n答案：A, C'), multiple_correct=True) == {'A', 'C'}
    assert parse_answers_zh(_make_state('推理过程\n答案：A C'), multiple_correct=True) == {'A', 'C'}
    assert parse_answers_zh(_make_state('推理过程\n答案：A, B, D'), multiple_correct=True) == {'A', 'B', 'D'}
    # Prose after the labels still ends the answer.
    assert parse_answers_zh(_make_state('推理过程\n答案：A, C 是正确的'), multiple_correct=True) == {'A', 'C'}
    assert parse_answers_zh(_make_state('推理过程\n答案：B because C is wrong')) == {'B'}


def test_parse_answers_ignores_bracketed_prose() -> None:
    """Only label-shaped bracket contents may be read as an answer."""
    assert parse_answers(_make_state('ANSWER: (see the diagram above)')).isdisjoint(set('ABCD'))


def test_fallback_rejects_letters_outside_the_choice_set() -> None:
    """A guessed letter that is not one of the sample's labels must not be reported.

    It cannot be the model's choice, so recording it invents an answer that never existed;
    reporting nothing scores the same and leaves the review file diagnosable.
    """
    assert parse_answers(_make_state('the shape is Z-like')) == set()


def test_parse_answers_zh_wrapped_label() -> None:
    """The Chinese parser accepts half- and full-width wrappers around the label."""
    for answer_line in ['答案：(B)', '答案：（B）', '答案：**B**', '答案：（B）36 千克']:
        assert parse_answers_zh(_make_state(f'推理过程\n{answer_line}')) == {'B'}, answer_line
        # A trailing English sentence would otherwise hand the fallback an unrelated capital
        assert parse_answers_zh(_make_state(f'推理过程\n{answer_line}\nNote: hope this helps.')) == {'B'}, answer_line


def test_parse_answers_bracketed_labels_without_separator() -> None:
    """Joined labels such as '[AD]' are read as multiple choices."""
    for answer_line in ['答案：[AD]', '答案：[BD]', '答案：[ABD]', '答案：[BCD]', '答案：[AC]', '答案：[ABCD]']:
        expected = set(answer_line.split('[')[1].split(']')[0])
        assert parse_answers_zh(_make_state(f'推理过程\n{answer_line}'), multiple_correct=True) == expected, answer_line
    assert parse_answers(_make_state('reasoning\nANSWER: [AD]'), multiple_correct=True) == {'A', 'D'}


def test_parse_answers_bracketed_labels_with_separator_or_space() -> None:
    """Comma and space separators are accepted inside brackets."""
    assert parse_answers_zh(_make_state('推理过程\n答案：[A,D]'), multiple_correct=True) == {'A', 'D'}
    assert parse_answers_zh(_make_state('推理过程\n答案：[A D]'), multiple_correct=True) == {'A', 'D'}
    assert parse_answers_zh(_make_state('推理过程\n答案：（A，C）'), multiple_correct=True) == {'A', 'C'}


def test_parse_answers_single_choice_bracket_unchanged() -> None:
    """Single-answer extraction still accepts a bracketed label."""
    assert parse_answers_zh(_make_state('推理过程\n答案：[A]')) == {'A'}
    assert parse_answers(_make_state('reasoning\nANSWER: [A]')) == {'A'}


def test_parse_answers_bracketed_non_labels_are_not_answers() -> None:
    """Bracket contents must use the sample's option labels."""
    assert parse_answers_zh(_make_state('推理过程\n答案：[注]'), multiple_correct=True) == set()
    assert parse_answers_zh(_make_state('推理过程\n答案：[1]'), multiple_correct=True) == set()
    assert parse_answers_zh(_make_state('推理过程\n答案：[see the diagram above]'), multiple_correct=True) == set()


def _parse_in_child_process(contents: list[str]) -> None:
    """Isolate parsing so a regex regression cannot hang the test runner."""
    script = textwrap.dedent(
        f'''
        from evalscope.api.dataset import Sample
        from evalscope.api.evaluator import TaskState
        from evalscope.api.model import ModelOutput
        from evalscope.utils.multi_choices import parse_answers, parse_answers_zh

        for parse in (parse_answers, parse_answers_zh):
            for content in {contents!r}:
                state = TaskState(
                    model='mock',
                    sample=Sample(input='question', choices=['a', 'b', 'c', 'd'], target='A'),
                    output=ModelOutput.from_content(model='mock', content=content),
                )
                assert parse(state, multiple_correct=True) == set(), (parse.__name__, content)
        '''
    )
    completed = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=15)
    assert completed.returncode == 0, completed.stderr


def test_parse_answers_repeated_labels_with_invalid_suffix() -> None:
    """Malformed repeated labels return promptly without a fallback guess."""
    _parse_in_child_process(['ANSWER: ' + '[' + 'A ' * 40 + '!]', '答案：' + '[' + 'A ' * 40 + '!]'])


def test_parse_answers_repeated_labels_without_closing_bracket() -> None:
    """Repeated labels without a closing bracket must not stall or produce a guess."""
    _parse_in_child_process(['ANSWER: ' + '[' + 'A ' * 40, '答案：' + '[' + 'A ' * 40])


def test_parse_answers_placeholder_only_yields_no_valid_option() -> None:
    completion = 'The last line of your response should be ANSWER: [LETTER] and nothing else.'
    assert parse_answers(_make_state(completion)).isdisjoint({'A', 'B', 'C', 'D'})


def test_parse_answers_keeps_last_valid_label() -> None:
    """Reasoning models may emit several `ANSWER:` markers (format restatements,
    hedges like `Final answer: ANSWER: X`, or a letter leaked into the chain of
    thought) before the real answer.  The LAST marker whose capture is a valid
    label is the model's final choice, not the first one.
    """
    # `Final answer: ANSWER: D` makes the first marker capture the word `ANSWER`;
    # the actual label `D` only appears in the final marker.
    assert parse_answers(_make_state('Final answer: ANSWER: D</think>ANSWER: D')) == {'D'}
    # A wrong letter inside the reasoning must not shadow the final answer.
    assert parse_answers(_make_state('ANSWER: A is wrong.</think>ANSWER: B')) == {'B'}
    # Placeholder restated in the reasoning, real answer at the end.
    assert parse_answers(_make_state("format 'ANSWER: [LETTER]'. So B.</think>ANSWER: B")) == {'B'}
    # Chinese counterpart.
    assert parse_answers_zh(_make_state('推理：答案：A 不对。</think>答案：B')) == {'B'}


def test_parse_answers_last_marker_wins_in_every_label_form() -> None:
    """The last-marker rule must not depend on the form the label is written in.

    A per-form cascade (bare label first, wrapped label second) answers a revised
    reply with the discarded choice whenever the two markers use different forms.
    """
    assert parse_answers(_make_state('ANSWER: A\nANSWER: B')) == {'B'}
    assert parse_answers(_make_state('ANSWER: (A)</think>ANSWER: (B)')) == {'B'}
    assert parse_answers(_make_state('ANSWER: A\nreasoning\nANSWER: (B) 300')) == {'B'}
    assert parse_answers_zh(_make_state('答案：(A)</think>答案：（B）')) == {'B'}


def test_parse_answers_finds_a_marker_that_follows_prose_on_one_line() -> None:
    """Regression test: a greedy label pattern used to run past the next `ANSWER:`.

    The second marker was then never examined, so a revision stated on the same line
    was scored as the discarded choice, or lost to the last-capital fallback.
    """
    assert parse_answers(_make_state('ANSWER: A is not right, ANSWER: B. Hope this helps.')) == {'B'}
    assert parse_answers(_make_state('I first said ANSWER: A but ANSWER: C is correct.')) == {'C'}
    assert parse_answers(_make_state('ANSWER: A,B then ANSWER: C,D'), multiple_correct=True) == {'C', 'D'}
    assert parse_answers_zh(_make_state('先写答案：A，再改为答案：C。')) == {'C'}


def test_parse_answers_skips_a_trailing_marker_without_a_label() -> None:
    """A placeholder echoed after the real answer must not discard it."""
    assert parse_answers(_make_state('ANSWER: B</think>ANSWER: [LETTER]')) == {'B'}


JUSTIFIED_ANSWERS = [
    'ANSWER: B because it fits',
    'ANSWER: B is the correct choice',
    'ANSWER: B second option',
    'ANSWER: B - energy is conserved',
    'ANSWER: B; energy is conserved',
    'ANSWER: B because Energy is conserved',
    'ANSWER: B is correct per Newton',
    'ANSWER: B because option A is wrong',
    'ANSWER: B, not C',
    'ANSWER: B is correct, D is a distractor',
]


def test_parse_answers_reads_a_label_that_is_justified_in_the_same_breath() -> None:
    """A label must be read from its own token, not from the whole trailing sentence.

    Regression test: the capture used to be validated as a whole, so the label was
    discarded together with the justification and the reply fell through to the
    last-capital fallback - which answers with whichever distractor the justification
    happens to name last.
    """
    for completion in JUSTIFIED_ANSWERS:
        assert parse_answers(_make_state(completion)) == {'B'}, completion


def test_parse_answers_zh_reads_a_label_that_is_justified_in_the_same_breath() -> None:
    for completion in ['答案：B，因为能量守恒', '答案：B，因为A是错的', '答案：B是正确的，D是干扰项']:
        assert parse_answers_zh(_make_state(completion)) == {'B'}, completion


def test_parse_answers_still_rejects_prose_that_names_no_label() -> None:
    """Reading a label prefix must not turn an unparseable reply into an answer."""
    assert parse_answers(_make_state('ANSWER: None of the above')) == set()
    assert parse_answers(_make_state('ANSWER: A B C D are all plausible')) == set()
    assert parse_answers_zh(_make_state('答案：无法确定')) == set()


def test_completion_argument_overrides_raw_model_output() -> None:
    """An explicit `completion` must be parsed instead of the raw model output.

    Asserted with a `completion` that resolves differently from the raw output, so the
    argument cannot appear to be honoured while the raw text is what actually got parsed.
    """
    state = _make_state('If I answer ANSWER: A that is wrong.</think>ANSWER: B')
    assert parse_answers(state) == {'B'}
    assert parse_answers(state, completion='ANSWER: A') == {'A'}

    zh_state = _make_state('如果答案：A 就错了。</think>答案：B')
    assert parse_answers_zh(zh_state) == {'B'}
    assert parse_answers_zh(zh_state, completion='答案：A') == {'A'}


def test_configured_filter_reaches_multi_choice_extraction() -> None:
    """A configured filter must affect the extracted answer, not just be computed.

    Regression test: `MultiChoiceAdapter.extract_answer` used to discard the filtered
    prediction and re-read the raw completion, which silently disabled every filter
    (e.g. `remove_until` for stripping reasoning) for all multi-choice benchmarks.
    """
    adapter = get_benchmark(
        'gpqa_diamond',
        TaskConfig(
            datasets=['gpqa_diamond'],
            dataset_args={'gpqa_diamond': {
                'filters': {
                    'remove_until': '</think>'
                }
            }},
        ),
    )
    state = _make_state('If I answer ANSWER: A that is wrong.</think>ANSWER: B')

    assert adapter.filter_ensemble is not None
    assert adapter.filter_prediction(state.output.completion, state) == 'B'


@pytest.mark.parametrize('label', ['$B$', '$\\boxed{B}$', '\\boxed{B}', '\\(\\text{B}\\)', '$\\boxed{\\text{B}}$'])
def test_parse_answers_math_wrapped_label_with_trailing_text(label: str) -> None:
    # Without the label, the last capital of the trailing sentence ('I') was taken instead.
    assert parse_answers(_make_state(f'reasoning\nANSWER: {label}\n\nI hope this helps.')) == {'B'}
    assert parse_answers_zh(_make_state(f'推理\n答案：{label}\n\nHope this helps.')) == {'B'}


@pytest.mark.parametrize(
    'text',
    ['ANSWER: 45', '**ANSWER: 45**', 'ANSWER: **45**', '**ANSWER:** 45', 'Answer: 45', 'reasoning\nANSWER: 12\nfix\nANSWER: 45'],
)
def test_extract_answer_line(text: str) -> None:
    assert extract_answer_line(text) == '45'


def test_extract_answer_line_without_marker() -> None:
    assert extract_answer_line('The value is 45.') is None


@pytest.mark.parametrize(
    'text, expected',
    [
        ('**ANSWER: 45**.', '45'),
        ('**ANSWER: 45**,', '45'),
        ('**ANSWER: 45**)', '45'),
        ('ANSWER: **45**.', '45'),
        ('**ANSWER: 3.5**.', '3.5'),
        ('**ANSWER: Paris**!', 'Paris'),
        ('ANSWER: *45*.', '45'),
        # Unbolded values keep their punctuation and literal asterisks.
        ('ANSWER: 45.', '45.'),
        ('ANSWER: 2*3', '2*3'),
        ('ANSWER: 2**3', '2**3'),
        ('ANSWER: x ** y', 'x ** y'),
        ('ANSWER: Pa**ris', 'Pa**ris'),
        ('ANSWER: char*.', 'char*.'),
        ('ANSWER: 2**.', '2**.'),
    ],
)
def test_extract_answer_line_drops_punctuation_after_closing_bold(text: str, expected: str) -> None:
    # The closing '**' used to survive when punctuation followed it: '**ANSWER: 45**.' -> '45**.' (#2027).
    assert extract_answer_line(text) == expected


@pytest.mark.parametrize('text', ['**Answer**: 45', '**ANSWER**: **45**', '**Final Answer**: 45', '*Answer*: 45'])
def test_extract_answer_line_reads_a_bold_answer_key(text: str) -> None:
    # The bold run closes before the colon, so the marker was not found and no answer was read.
    assert extract_answer_line(text) == '45'


@pytest.mark.parametrize(
    'reply', ['**Answer**: (B) Second', '**Answer**: B. The second option.', '**Answer**: B\n\nNote: A is wrong.']
)
def test_parse_answers_reads_a_bold_answer_key(reply: str) -> None:
    # Without the marker the reply fell back to its last capital letter ('S', 'T', 'N'; none is an option).
    assert parse_answers(_make_state(f'reasoning\n{reply}')) == {'B'}


def test_parse_answers_zh_reads_a_bold_answer_key() -> None:
    assert parse_answers_zh(_make_state('推理\n**答案**：B。Note: A is wrong.')) == {'B'}


@pytest.mark.parametrize(
    'text',
    [
        'ANSWER: 45\n**Answer**: [LETTER]',
        'ANSWER: 45\n**Answer**: [ANSWER]',
        'ANSWER: 45\n**Answer**: ',
        'ANSWER: 45\nUse **Answer**: [LETTER] as the format.',
        'ANSWER: 45\nANSWER: [LETTER]',
    ],
)
def test_extract_answer_line_ignores_trailing_placeholder_or_empty_marker(text: str) -> None:
    assert extract_answer_line(text) == '45'


@pytest.mark.parametrize(
    'text, expected',
    [('**Answer**: 2*3', '2*3'), ('**Answer**: 2**3', '2**3'), ('**Answer**: Pa**ris', 'Pa**ris')],
)
def test_bold_answer_key_preserves_literal_asterisks(text: str, expected: str) -> None:
    assert extract_answer_line(text) == expected


def test_bold_placeholder_does_not_hide_an_earlier_choice() -> None:
    assert parse_answers(_make_state('ANSWER: A\n**Answer**: [LETTER]')) == {'A'}


@pytest.mark.parametrize(
    'name', ['a_okvqa', 'ai2d', 'cmmu', 'drivel_multilabel', 'math_verse', 'math_vista', 'math_vision', 'mmmu']
)
def test_direct_parser_consumers_declare_scoped_version(name: str) -> None:
    assert MULTI_CHOICE_ANSWER_PARSER_VERSION == 'v1.3'
    adapter = get_benchmark(name, TaskConfig(datasets=[name]))
    assert adapter.answer_parser_version == MULTI_CHOICE_ANSWER_PARSER_VERSION


@pytest.mark.parametrize(
    'text, expected',
    [
        ('Work.\nANSWER: C. A prime number', 'C'),
        ('Work.\nANSWER: c. A prime number', 'C'),
        ('ANSWER: (D)', 'D'),
        ('ANSWER: B, not C', 'B'),
        ('ANSWER: b, not c', 'B'),
        ('ANSWER: C, D', None),
        ('ANSWER: A and B', None),
        ('ANSWER: F', None),
        ('ANSWER: A\nCorrection.\nANSWER: (b)', 'B'),
        ('ANSWER: A\nCorrection.\nANSWER: b', 'B'),
        ('ANSWER: A\nCorrection.\nANSWER: \\boxed{b}', 'B'),
        ('ANSWER: A\nCorrection.\nANSWER: (b) because it is larger.', 'B'),
        ('ANSWER: A\nCorrection.\nANSWER: the second one', None),
        ('ANSWER: **c**.', 'C'),
        ('ANSWER: b because option c is wrong', 'B'),
        ('ANSWER: a because it fits', 'A'),
        ('ANSWER: B, e.g. energy is conserved', 'B'),
        ('ANSWER: B, e. g. energy is conserved', 'B'),
        ('ANSWER: B, c=3', 'B'),
        ('ANSWER: a dog', None),
        ('ANSWER: c=3', None),
        ('ANSWER: e.g. option B', None),
        ('ANSWER: e. g. option B', None),
        ('ANSWER: a, b', None),
        ('ANSWER: f', None),
        ('ANSWER: ｂ', None),
        ('The answer is C', None),
        ('', None),
    ],
)
def test_parse_single_choice(text: str, expected: Optional[str]) -> None:
    assert parse_single_choice(text, {'A', 'B', 'C', 'D', 'E'}) == expected


def test_fallback_accepts_single_letter() -> None:
    """A bare option letter without an ANSWER: marker is an unambiguous choice."""
    assert parse_answers(_make_state('B')) == {'B'}
    assert parse_answers(_make_state(' D ')) == {'D'}
    assert parse_answers(_make_state('b')) == {'B'}
    assert parse_answers(_make_state(' d ')) == {'D'}
    assert parse_answers_zh(_make_state('b')) == {'B'}
    assert parse_answers(_make_state('z')) == set()


def test_fallback_rejects_reasoning_text_without_marker() -> None:
    """Reasoning without an answer marker must not be guessed from option letters."""
    reasoning = (
        'Let me analyze this step by step.\n'
        'Option A represents the first principle.\n'
        'However, option C contradicts the premise.\n'
        'Looking at option B, we see it aligns with the theorem.\n'
        'Therefore, the answer must be D because it captures the essence.\n'
        'Note that A and C are clearly wrong in this context.'
    )
    assert parse_answers(_make_state(reasoning)) == set()
    # Chinese variant
    reasoning_zh = (
        '逐步分析：选项 A 代表第一原理。\n'
        '然而选项 C 与前提矛盾。\n'
        '选项 B 符合定理但不完整。\n'
        '因此答案是 D，因为它完整描述了原理。\n'
        '注意 A 和 C 显然是错的。'
    )
    assert parse_answers_zh(_make_state(reasoning_zh)) == set()


def test_fallback_rejects_short_text_without_marker() -> None:
    """Short prose without an answer marker must not produce a guessed label."""
    assert parse_answers(_make_state('The answer is D')) == set()
    assert parse_answers(_make_state('I think C is wrong, so A is the answer')) == set()


def test_fallback_rejects_distractor_after_answer() -> None:
    """A distractor mentioned after the answer must not replace that answer."""
    reasoning = (
        'After analysis, the answer is B.\n'
        'Note: Option D is also worth considering but ultimately wrong.\n'
        'The key distinction is that C applies only in edge cases.'
    )
    assert parse_answers(_make_state(reasoning)) == set()


@pytest.mark.parametrize(
    'answer_line',
    [
        'ANSWER: b',
        'answer: b.',
        'ANSWER: [b]',
        'ANSWER: (b)',
        'ANSWER: （b）',
        'ANSWER: 【b】',
        'ANSWER: **b**',
        '**Answer**: b',
        'ANSWER: (b) 300',
        '### Final Answer: **(b) 300**',
        'ANSWER: $b$',
        'ANSWER: $\\boxed{b}$',
        'ANSWER: \\boxed{b}',
        'ANSWER: \\(\\text{b}\\)',
        'ANSWER: $\\boxed{\\text{b}}$',
        'ANSWER: b, not c',
        'ANSWER: b. The second option.',
        'ANSWER: b.The second option.',
        'ANSWER: b.5',
        'ANSWER: b. e. g. 2',
        'ANSWER: b) The second option.',
        'ANSWER: b - energy is conserved',
        'ANSWER: b; energy is conserved',
        'ANSWER: b because it fits',
        'ANSWER: b is the correct choice',
        'ANSWER: b second option',
        'ANSWER: b because option a is wrong',
        'ANSWER: b is correct, d is a distractor',
        'ANSWER: b (the second option)',
        'ANSWER: b. e.g. 2',
        'ANSWER: b</answer>',
        'ANSWER: b<|im_end|>',
        'ANSWER: b and no others',
        'ANSWER: b and not c',
        'ANSWER: b and that is why',
        'ANSWER: [b, x]',
    ],
)
def test_parse_answers_lowercase_single_choice(answer_line: str) -> None:
    """Lower-case single-choice option labels normalize to canonical upper-case letters (#2360)."""
    assert parse_answers(_make_state(f'reasoning\n{answer_line}')) == {'B'}, answer_line
    assert parse_answers(_make_state(f'reasoning\n{answer_line}{TRAILING_SENTENCE}')) == {'B'}, answer_line


@pytest.mark.parametrize(
    'answer_line',
    [
        '答案：b',
        '答案：b。',
        '答案：[b]',
        '答案：(b)',
        '答案：（b）',
        '答案：**b**',
        '**答案**：b',
        '答案：（b）36 千克',
        '答案：$\\boxed{b}$',
        '答案：b，因为能量守恒',
        '答案：b（第二个选项）',
        '答案：b是正确的，D是干扰项',
    ],
)
def test_parse_answers_zh_lowercase_single_choice(answer_line: str) -> None:
    """Chinese multiple-choice extraction normalizes lower-case labels to upper case (#2360)."""
    assert parse_answers_zh(_make_state(f'推理过程\n{answer_line}')) == {'B'}, answer_line
    assert parse_answers_zh(_make_state(f'推理过程\n{answer_line}\nNote: A is wrong.')) == {'B'}, answer_line


@pytest.mark.parametrize(
    'answer_line',
    [
        'ANSWER: b, d',
        'ANSWER: d, b',
        'ANSWER: b,d',
        'ANSWER: b d',
        'ANSWER: bd',
        'ANSWER: db',
        'ANSWER: b and d',
        'ANSWER: b or d',
        'ANSWER: b/d',
        'ANSWER: b、d',
        'ANSWER: b，d',
        'ANSWER: (b, d)',
        'ANSWER: (db)',
        'ANSWER: [b, d]',
        'ANSWER: [b d]',
        'ANSWER: [bd]',
        'ANSWER: [db]',
        'ANSWER: b, D',
        'ANSWER: B and d',
        'ANSWER: b, d.',
        'ANSWER: b, d. Both apply.',
        'ANSWER: b, d because both apply',
        'ANSWER: b and d because both apply',
        'ANSWER: b, d are both correct',
        'ANSWER: b, d (both correct)',
        'ANSWER: b, d (both apply), not a or c',
        'ANSWER: b, d - both apply',
        'ANSWER: b, d - both give x = 2',
        'ANSWER: b, d - both apply.\nNote: x = 1.',
        'ANSWER: b and d - both apply',
        'ANSWER: b, d: both apply',
        'ANSWER: b, d</answer>',
        'ANSWER: bd because both apply',
        'ANSWER: bd are both correct',
        'ANSWER: b, d and no others',
        'ANSWER: **b, d**',
        'ANSWER: $\\boxed{b, d}$',
    ],
)
def test_parse_answers_lowercase_multiple_correct(answer_line: str) -> None:
    """Lower-case and mixed-case multi-select labels normalize to canonical upper-case sets (#2360)."""
    assert parse_answers(_make_state(f'reasoning\n{answer_line}'), multiple_correct=True) == {'B', 'D'}, answer_line


@pytest.mark.parametrize(
    ('answer_line', 'expected'),
    [
        ('答案：b, d', {'B', 'D'}),
        ('答案：b d', {'B', 'D'}),
        ('答案：b、d', {'B', 'D'}),
        ('答案：b/d', {'B', 'D'}),
        ('答案：b，d', {'B', 'D'}),
        ('答案：（b，d）', {'B', 'D'}),
        ('答案：[bd]', {'B', 'D'}),
        ('答案：[db]', {'B', 'D'}),
        ('答案：[cba]', {'A', 'B', 'C'}),
        ('答案：[b,d]', {'B', 'D'}),
        ('答案：[b d]', {'B', 'D'}),
        ('答案：a, c 是正确的', {'A', 'C'}),
        ('答案：b、d（均正确）', {'B', 'D'}),
        ('答案：b、d（均正确）。Note: A is wrong.', {'B', 'D'}),
        ('答案：b、d：均正确', {'B', 'D'}),
        ('答案：b、d：均正确。Note: A is wrong.', {'B', 'D'}),
        ('答案：b and d', {'B', 'D'}),
        ('答案：ab, cd', {'A', 'B', 'C', 'D'}),
    ],
)
def test_parse_answers_zh_lowercase_multiple_correct(answer_line: str, expected: set[str]) -> None:
    assert parse_answers_zh(_make_state(f'推理过程\n{answer_line}'), multiple_correct=True) == expected, answer_line


def test_parse_answers_lowercase_revision_wins_over_earlier_uppercase_marker() -> None:
    assert parse_answers(_make_state('ANSWER: A\nCorrection.\nANSWER: b')) == {'B'}
    assert parse_answers_zh(_make_state('答案：A\n更正：\n答案：c')) == {'C'}


def test_lowercase_labels_reject_english_prose_and_preserve_preceding_choices() -> None:
    """English articles and prose words must not be misread as lower-case option labels."""
    assert parse_answers(_make_state('ANSWER: a dog')) == set()
    assert parse_answers(_make_state('ANSWER: a prime number')) == set()
    assert parse_answers(_make_state('ANSWER: the second one')) == set()
    assert parse_answers(_make_state('ANSWER: none of the above')) == set()
    assert parse_answers(_make_state('ANSWER: z')) == set()
    assert parse_answers(_make_state('The answer is b')) == set()
    assert parse_answers(_make_state('ANSWER: (bad idea)'), multiple_correct=True) == set()
    assert parse_answers(_make_state('ANSWER: bad'), multiple_correct=True) == set()
    assert parse_answers(_make_state('ANSWER: (bad)'), multiple_correct=True) == set()
    assert parse_answers(_make_state('ANSWER: (a dog)'), multiple_correct=True) == set()
    assert parse_answers(_make_state('ANSWER: a bad'), multiple_correct=True) == set()
    assert parse_answers(_make_state('ANSWER: cab'), multiple_correct=True) == set()
    assert parse_answers(_make_state('ANSWER: [cba]'), multiple_correct=True) == {'A', 'B', 'C'}
    assert parse_answers(_make_state('ANSWER: (dcba)'), multiple_correct=True) == {'A', 'B', 'C', 'D'}
    assert parse_answers(_make_state('ANSWER: a, bad'), multiple_correct=True) == {'A'}
    assert parse_answers(_make_state('ANSWER: a because it fits')) == {'A'}
    assert parse_answers(_make_state('ANSWER: a is the correct choice')) == {'A'}
    assert parse_answers(_make_state('ANSWER: a, d because both apply'), multiple_correct=True) == {'A', 'D'}
    assert parse_answers(_make_state('ANSWER: c, d because both apply')) == set()
    assert parse_answers(_make_state('ANSWER: [ad]'), multiple_correct=True) == {'A', 'D'}
    assert parse_answers(_make_state('ANSWER: be careful'), multiple_correct=True) == set()

    # An indefinite article in a trailing explanation or note must not corrupt an earlier choice.
    assert parse_answers(_make_state('ANSWER: B, a prime number')) == {'B'}
    assert parse_answers(_make_state('ANSWER: B, a prime number'), multiple_correct=True) == {'B'}
    assert parse_answers(_make_state('ANSWER: B, a C-like shape')) == {'B'}
    assert parse_answers(_make_state('ANSWER: a B-tree')) == set()
    assert parse_answers(_make_state('ANSWER: B, c is wrong')) == {'B'}
    assert parse_answers(_make_state('ANSWER: b, c is wrong')) == {'B'}
    assert parse_answers(_make_state('ANSWER: A, d is a distractor'), multiple_correct=True) == {'A'}
    assert parse_answers(_make_state('ANSWER: A, b and c are wrong'), multiple_correct=True) == {'A'}
    assert parse_answers(_make_state('ANSWER: A, b and c are distractors'), multiple_correct=True) == {'A'}
    assert parse_answers(_make_state('ANSWER: B, c and D are wrong')) == {'B'}
    assert parse_answers(_make_state('ANSWER: B, c and D are wrong'), multiple_correct=True) == {'B'}
    assert parse_answers(_make_state('ANSWER: B, c D are wrong')) == {'B'}
    assert parse_answers(_make_state('ANSWER: B, c D are wrong'), multiple_correct=True) == {'B'}
    assert parse_answers(_make_state('ANSWER: a, b, c, not d'), multiple_correct=True) == {'A', 'B', 'C'}
    assert parse_answers(_make_state('ANSWER: b, c and D because a is wrong'), multiple_correct=True) == {'B', 'C', 'D'}
    assert parse_answers_zh(_make_state('答案：B，c 是错的')) == {'B'}
    assert parse_answers_zh(_make_state('答案：B，c 不对'), multiple_correct=True) == {'B'}
    assert parse_answers_zh(_make_state('答案：B，c 为干扰项'), multiple_correct=True) == {'B'}
    assert parse_answers_zh(_make_state('答案：B、c（错误）'), multiple_correct=True) == {'B'}
    assert parse_answers_zh(_make_state('答案：a 36 千克')) == {'A'}
    assert parse_answers(_make_state('ANSWER: B, c (wrong)'), multiple_correct=True) == {'B'}
    assert parse_answers(_make_state('ANSWER: B, c - wrong'), multiple_correct=True) == {'B'}
    assert parse_answers(_make_state('ANSWER: B, c: wrong'), multiple_correct=True) == {'B'}
    assert parse_answers(_make_state('ANSWER: B, c - 1 = 2'), multiple_correct=True) == {'B'}
    assert parse_answers(_make_state('ANSWER: B, c - a = 1'), multiple_correct=True) == {'B'}
    assert parse_answers(_make_state('ANSWER: a, b. e.g. 2'), multiple_correct=True) == {'A', 'B'}
    assert parse_answers(_make_state('ANSWER: a, b. e. g. 2'), multiple_correct=True) == {'A', 'B'}
    assert parse_answers(_make_state('ANSWER: B, a.1'), multiple_correct=True) == {'B'}
    nine_choice = Sample(input='question', choices=list('abcdefghi'), target='B')
    assert (
        parse_answers(
            TaskState(
                model='mock',
                sample=nine_choice,
                output=ModelOutput.from_content('mock', 'ANSWER: B, cf. option A'),
            ),
            multiple_correct=True,
        )
        == {'B'}
    )
    assert (
        parse_answers(
            TaskState(
                model='mock',
                sample=nine_choice,
                output=ModelOutput.from_content('mock', 'ANSWER: B, eg, see diagram'),
            ),
            multiple_correct=True,
        )
        == {'B'}
    )
    assert parse_answers(_make_state('ANSWER: ' + 'b are ' * 2500), multiple_correct=True) == {'B'}
    assert parse_answers(_make_state('ANSWER: a and no others')) == {'A'}
    assert parse_answers(_make_state('ANSWER: a and not c')) == {'A'}
    assert parse_answers(_make_state('ANSWER: a or an article')) == set()
    assert parse_answers(_make_state('ANSWER: B and a distractor'), multiple_correct=True) == {'B'}
    assert parse_answers(_make_state('ANSWER: b, not c'), multiple_correct=True) == {'B'}
    assert parse_answers(_make_state('ANSWER: B\nNote on the answer: a simple rule applies.')) == {'B'}

    # Mid-sentence regex truncations ('e.g.', 'e. g.', 'i.e.', 'c=3', 'c)') must not turn into closed extra labels.
    five_choice = Sample(input='question', choices=['a', 'b', 'c', 'd', 'e'], target='B')
    assert (
        parse_answers(
            TaskState(model='mock', sample=five_choice, output=ModelOutput.from_content('mock', 'ANSWER: ace')),
            multiple_correct=True,
        )
        == set()
    )
    assert (
        parse_answers(
            TaskState(model='mock', sample=five_choice, output=ModelOutput.from_content('mock', 'ANSWER: B, e.g. 2'))
        )
        == {'B'}
    )
    assert (
        parse_answers(
            TaskState(model='mock', sample=five_choice, output=ModelOutput.from_content('mock', 'ANSWER: B, e. g. 2'))
        )
        == {'B'}
    )
    assert (
        parse_answers(
            TaskState(
                model='mock',
                sample=five_choice,
                output=ModelOutput.from_content('mock', 'ANSWER: A, B, e.g. both fit'),
            ),
            multiple_correct=True,
        )
        == {'A', 'B'}
    )
    assert (
        parse_answers(
            TaskState(
                model='mock',
                sample=five_choice,
                output=ModelOutput.from_content('mock', 'ANSWER: A, B, e. g. both fit'),
            ),
            multiple_correct=True,
        )
        == {'A', 'B'}
    )
    assert (
        parse_answers(
            TaskState(
                model='mock',
                sample=five_choice,
                output=ModelOutput.from_content('mock', 'ANSWER: a, b, e.g. both fit'),
            ),
            multiple_correct=True,
        )
        == {'A', 'B'}
    )
    assert parse_answers(_make_state('ANSWER: B, c=3')) == {'B'}
    assert parse_answers(_make_state('ANSWER: B, c = 3'), multiple_correct=True) == {'B'}
    assert parse_answers(_make_state('ANSWER: B, c) is a distractor')) == {'B'}
    assert parse_answers(_make_state('ANSWER: c=3')) == set()
    assert (
        parse_answers(
            TaskState(
                model='mock', sample=five_choice, output=ModelOutput.from_content('mock', 'ANSWER: e.g. see above')
            )
        )
        == set()
    )

    # Even when A-Z are all valid option labels (77 choices in banking77), lowercase prose words do not swallow labels.
    adapter = get_benchmark('banking77', TaskConfig())
    sample = adapter.record_to_sample({'text': 'Wrong exchange rate for a cash withdrawal.', 'label': 76})
    state = TaskState(model='mock', sample=sample)
    assert parse_answers(state, completion='ANSWER: 10 because that matches') == {'10'}
    assert parse_answers(state, completion='ANSWER: B, not C') == {'B'}
    assert parse_answers(state, completion='ANSWER: [b]') == {'B'}


@pytest.mark.parametrize('reply', ['ANSWER: ｂ', 'ANSWER: Ｂ', '答案：ｂ', '答案：Ｂ', 'ｂ', 'Ｂ'])
def test_fullwidth_letters_remain_unparsed(reply: str) -> None:
    """Full-width Latin letters are outside ASCII label normalization and yield no answer (#2360)."""
    assert parse_answers(_make_state(reply)) == set()
    assert parse_answers_zh(_make_state(reply)) == set()

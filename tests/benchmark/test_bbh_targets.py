import pytest

from evalscope.api.registry import BENCHMARK_REGISTRY, get_benchmark
from evalscope.benchmarks.bbh.bbh_adapter import FREE_FORM, MULTIPLE_CHOICE, BBHAdapter


def test_bbh_evaluation_version_reflects_target_change() -> None:
    metadata = BENCHMARK_REGISTRY['bbh']

    assert metadata.data_adapter is BBHAdapter
    assert metadata.evaluation_version == 'v1.2'


def _sample(subset: str, target: str):
    adapter = get_benchmark('bbh')
    adapter.current_subset_name = subset
    return adapter, adapter.record_to_sample({'input': 'Question?', 'target': target})


@pytest.mark.parametrize('target', [') ]', ')', '> ) )', '] ) } >'])
def test_dyck_target_keeps_its_brackets(target: str) -> None:
    adapter, sample = _sample('dyck_languages', target)

    assert sample.target == target
    assert sample.metadata['task_type'] == FREE_FORM


def test_dyck_correct_answer_matches_target() -> None:
    adapter, sample = _sample('dyck_languages', ') ]')
    extracted = adapter._extract_ff_answer('So we need ")", "]". So the answer is ) ].')

    assert extracted == sample.target


@pytest.mark.parametrize(
    ('response', 'expected'),
    [
        ('So the answer is no.\nActually, the answer is **yes**.', 'yes'),
        ('Reasoning.\nSO THE ANSWER IS\t) ].', ') ]'),
        ('The answer is valid.', 'valid'),
        ('Reasoning.\nThe answer is ant cat dog.', 'ant cat dog'),
        ('42\nThe answer is derived from the sum above.', '42'),
        ('Answer is false.', 'false'),
        ('So the answer is yes.\nThis answer is correct because ...', 'yes'),
        ('So the answer is 42.\nThe answer is derived from the sum above.', '42'),
        ('So the answer is yes.\nThe answer is correct because ...', 'yes'),
        ('So the answer is no.\nThe answer is correct.', 'no'),
        ('42\nThe answer is correct.', '42'),
        ('So the answer is invalid.\nThe answer is valid.', 'valid'),
        ('So the answer is 42.\nThe answer is -1.', '-1'),
        ('So the answer is 42.\nThe answer is **correct**.', '42'),
        ('So the answer is 2.\nThe answer is 3.', '3'),
        ('So the answer is cat dog.\nSo the answer is ant cat dog.', 'ant cat dog'),
        ('So the answer is cat dog.\nActually, the answer is **ant cat dog**.', 'ant cat dog'),
        ('So the answer is cat dog.\nActually, the answer is ant cat dog.', 'ant cat dog'),
        ('So the answer is cat dog.\nThe answer is ant cat dog.', 'ant cat dog'),
        ('So the answer is ant cat dog.\nThe answer is shown in the sorted list.', 'ant cat dog'),
        ('ant cat dog\nThe answer is supported by the passage.', 'ant cat dog'),
        ('ant cat dog\nThe answer is ant cat dog, which matches the sorted order.', 'ant cat dog'),
        ('So the answer is ant cat dog.\nThe answer is ant cat dog, as shown above.', 'ant cat dog'),
        ('So the answer is ant cat dog.\nSo the answer is explained by the ordering.', 'ant cat dog'),
        ('So the answer is 42.\nSo the answer is obtained by subtraction.', '42'),
        ('I sorted the words.\nThe answer is shown sky tower.', 'shown sky tower'),
        ('I sorted the words.\nSo the answer is feed from garden house.', 'feed from garden house'),
        ('So the answer is ant cat dog.\nThe answer is bee dog ant.', 'bee dog ant'),
        ('So the answer is cat dog.\nThe answer is given by sorting.', 'cat dog'),
        ('So the answer is 42.\nThe answer is computed as follows.', '42'),
        ('So the answer is yes.\nThe answer is supported by the passage.', 'yes'),
        ('Reasoning.\nThe answer is **42**.\nThe answer is supported by the passage.', '42'),
        ('42\nThe answer is supported by the passage.\nThe answer is 43.', '43'),
        ('ant cat dog\nTo check, the answer is given by sorting.', 'ant cat dog'),
        ('ant cat dog\nThe answer is obtained from the list.', 'ant cat dog'),
        ('ant cat dog\nThe answer is **found in the sorted list**.', 'ant cat dog'),
        ('Reasoning.\nThe answer is: ant cat dog.', 'ant cat dog'),
        ('So the answer is 42.\nThe answer is：-1.', '-1'),
        ('blue green\nexplanation', 'blue green'),
        ('ant cat dog\nThe answer is obtained by sorting.', 'ant cat dog'),
        ('dog ant cat\nThe answer is obtained by sorting.', 'dog ant cat'),
        ('after sorting\nThe answer is ant cat dog.', 'ant cat dog'),
        ('I sorted the words.\nThe answer is found green house.', 'found green house'),
        ('ant cat dog\nThe answer is found by sorting the list.', 'ant cat dog'),
        ('I sorted the words.\nThe answer is correct desk lamp.', 'correct desk lamp'),
        ('dog ant cat\nActually, the answer is ant cat dog.', 'ant cat dog'),
        ('\nblue green\nThe answer is correct because blue comes first.', 'blue green'),
        ('blue green\nThe answer is derived from the list.', 'blue green'),
        ('the answer is ant cat dog.', 'ant cat dog'),
        ('**ant cat dog**\r\nThe answer is correct.', 'ant cat dog'),
        ('costume counterpart oven.\nThe answer is based on the first letters.', 'costume counterpart oven'),
        ('ant cat dog\nSo the answer is ant bee dog.', 'ant bee dog'),
        ('I sorted the words.\nThe answer is ant cat dog.', 'ant cat dog'),
        ('The answer is ant cat dog.', 'ant cat dog'),
    ],
)
def test_free_form_uses_last_answer_marker(response: str, expected: str) -> None:
    assert BBHAdapter._extract_ff_answer(response) == expected


def test_multiple_choice_uses_last_answer_marker() -> None:
    assert BBHAdapter._extract_mc_answer('I considered (A).\nThe answer is: (B).') == 'B'
    assert BBHAdapter._extract_mc_answer('I considered (A).\nThe answer is：(B).') == 'B'
    assert BBHAdapter._extract_mc_answer('I considered (A).\nThe answer is (B).') == 'B'
    assert BBHAdapter._extract_mc_answer('I considered (A).\nThe answer is option (B).') == 'B'
    assert BBHAdapter._extract_mc_answer('I considered (A).\nThe answer is [B].') == 'B'
    assert BBHAdapter._extract_mc_answer("The answer is: I'm not sure, but (C) looks correct.") == 'C'
    assert BBHAdapter._extract_mc_answer('The answer is: I think (D) fits.') == 'D'
    assert BBHAdapter._extract_mc_answer('The answer is I would choose C because (D) is wrong.') == 'C'
    assert BBHAdapter._extract_mc_answer('The answer is I pick [B] because (A) is false.') == 'B'
    assert BBHAdapter._extract_mc_answer('The answer is I.') == 'I'
    assert BBHAdapter._extract_mc_answer('The answer is (I) because (C) is wrong.') == 'I'
    assert BBHAdapter._extract_mc_answer('I considered (A).\nSo the answer is option (B).') == 'B'
    assert BBHAdapter._extract_mc_answer('I considered (A).\nSo the answer is [B].') == 'B'
    assert BBHAdapter._extract_mc_answer('So the answer is (B).\nThe answer is correct because (A) is false.') == 'B'
    assert BBHAdapter._extract_mc_answer('So the answer is (B).\nThe answer is (C).') == 'C'
    assert BBHAdapter._extract_mc_answer('So the answer is B because (A) is false.') == 'B'
    assert BBHAdapter._extract_mc_answer('So the answer is (B).\nThis answer is correct because (A) is false.') == 'B'


def test_multiple_choice_target_is_the_bare_letter() -> None:
    _, sample = _sample('date_understanding', '(B)')

    assert sample.target == 'B'
    assert sample.metadata['task_type'] == MULTIPLE_CHOICE

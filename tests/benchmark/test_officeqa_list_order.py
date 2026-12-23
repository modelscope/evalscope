import pytest

from evalscope.benchmarks.officeqa.utils import extract_final_answer, score_answer


@pytest.mark.parametrize(
    ('answer', 'accuracy'),
    [
        ('[2.81, 0.030, 8.706]', 1.0),
        ('[1940: 2.81, 1941: 0.030, 1942: 8.706]', 1.0),
        ('[1940: 8.706, 1941: 0.030, 1942: 2.81]', 0.0),
        ('[2.82, 0.030, 8.706]', 1.0),
        ('[0.030, 8.706, 2.81]', 0.0),
        ('[2.81, 0.030, 8.706, 99]', 0.0),
        ('[2.81, 8.706]', 0.0),
    ],
)
def test_ordered_officeqa_answers(answer: str, accuracy: float) -> None:
    completion = f'<FINAL_ANSWER>{answer}</FINAL_ANSWER>'
    assert score_answer('[2.81, 0.030, 8.706]', extract_final_answer(completion)) == accuracy


def test_year_in_reference_is_a_required_value() -> None:
    assert score_answer('[2017, 0.69]', '[2017, 0.69]') == 1.0
    assert score_answer('[2017, 0.69]', '[0.69]') == 0.0
    assert score_answer('[2017, 0.69]', '[0.69, 2017]') == 0.0


@pytest.mark.parametrize('template', ['{}', '[{}]'])
def test_compact_separators_between_grouped_amounts(template: str) -> None:
    gold = '[374,443, 381,327, 401,845]'
    assert score_answer(gold, template.format('374,443, 381,327, 401,845')) == 1.0
    assert score_answer(gold, template.format('374,443,381,327, 401,845')) == 1.0
    assert score_answer(gold, template.format('374,443,381,327,401,845')) == 1.0
    assert score_answer(gold, template.format('381,327,374,443,401,845')) == 0.0
    assert score_answer(gold, template.format('374,443,381,327')) == 0.0
    assert score_answer(gold, template.format('374,443,381,327,401,845,0')) == 0.0


def test_ambiguous_comma_is_specific_to_lists() -> None:
    assert score_answer('[8, 152260]', '[8,152,260]') == 1.0
    assert score_answer('8152260', '8,152,260') == 1.0
    assert score_answer('[8, 152260]', '[8, 152, 260]') == 0.0


def test_currency_symbols_do_not_change_list_boundaries() -> None:
    gold = '[374,443, 381,327, 401,845]'
    assert score_answer(gold, '[$374,443, $381,327, $401,845]') == 1.0
    assert score_answer(gold, '[$374,443,$381,327,$401,845]') == 1.0
    assert score_answer(gold, '[$381,327,$374,443,$401,845]') == 0.0

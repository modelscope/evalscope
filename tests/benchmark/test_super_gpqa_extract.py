# Copyright (c) Alibaba, Inc. and its affiliates.
"""SuperGPQA answer extraction tests."""

import py_compile
import time
import warnings
from pathlib import Path

import pytest

from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.metric import SampleScore
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.super_gpqa import utils as super_gpqa_utils
from evalscope.benchmarks.super_gpqa.utils import extract_option_content, extract_option_labels
from evalscope.config import TaskConfig
from evalscope.metrics.aggregators import MeanVoteAtK


def _adapter(few_shot_num: int = 0):
    config = TaskConfig(model='test', dataset_args={'super_gpqa': {'few_shot_num': few_shot_num}})
    return get_benchmark('super_gpqa', config)


def _extract_and_score(adapter, choices: list[str], target: str, reply: str):
    sample = Sample(input='Question?', choices=choices, target=target)
    state = TaskState(
        model='test',
        sample=sample,
        output=ModelOutput.from_content('test', reply),
        completed=True,
    )
    extracted = adapter.extract_answer(reply, state)
    score = adapter.match_score(reply, extracted, target, state)
    return extracted, score


def test_evaluation_version_bumped_for_scoring_change() -> None:
    assert _adapter().benchmark_meta.evaluation_version == 'v1.2'


def test_utils_compiles_without_syntax_warnings(tmp_path: Path) -> None:
    source = Path(super_gpqa_utils.__file__)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        py_compile.compile(str(source), cfile=str(tmp_path / 'utils.pyc'), doraise=True)
    assert [w for w in caught if issubclass(w.category, SyntaxWarning)] == []


@pytest.mark.parametrize(
    ('reply', 'expected'),
    [
        ('ANSWER: H.', 'H'),
        ('The final answer to this question is: A.', 'A'),
        ('The final answer is: A.', 'A'),
        ('The best option is $\\boxed{B}$:', 'B'),
        ('The correct answer is (C).', 'C'),
        ('Answer: $\\boxed{B}$.', 'B'),
        (r'Answer: \(\boxed{C}\).', 'C'),
        (r'Answer: \[\boxed{D}\]', 'D'),
        (r'\(\boxed{C}\)', 'C'),
        (r'\[\mathbf{F}\]', 'F'),
        ('**Answer**: (D):', 'D'),
        ('**Answer:** E', 'E'),
        ('A', 'A'),
        ('$\\boxed{B}$', 'B'),
        ('(C).', 'C'),
        ('[D]:', 'D'),
        ('C) 4 stereoisomers', 'C'),
        ('c) Because charge is conserved.', 'C'),
        ('(c) 4 stereoisomers', 'C'),
        ('c: 4 stereoisomers', 'C'),
        ('A: because the other options violate charge balance.', 'A'),
        ('**B**: Because the sign is negative.', 'B'),
        ('**b**: Because the sign is negative.', 'B'),
        ('**B** is the only stable intermediate.', 'B'),
        ('$B$ is the major product.', 'B'),
        ('$b$ is the major product.', 'B'),
        ('$B$, because the equilibrium shifts right.', 'B'),
        ('(c), because charge is conserved.', 'C'),
        ('$\\boxed{B}$ is the major product.', 'B'),
    ],
)
def test_label_and_latex_formats(reply: str, expected: str) -> None:
    adapter = _adapter()
    choices = [f'option_{i}' for i in range(10)]
    extracted, _ = _extract_and_score(adapter, choices, expected, reply)
    assert extracted == expected


def test_five_shot_stops_at_next_question() -> None:
    adapter = _adapter(few_shot_num=5)
    choices = [f'option_{i}' for i in range(10)]
    reply = 'Step by step.\nANSWER: E.\n\nQuestion:\nExtra text\nANSWER: A.'
    extracted, score = _extract_and_score(adapter, choices, 'E', reply)
    assert extracted == 'E'
    assert score.main_value == 1.0


def test_lowercase_labels_normalize_for_vote_at_k() -> None:
    adapter = _adapter()
    choices = ['opt1', 'opt2', 'opt3', 'opt4']
    replies = ['The answer is c.', 'ANSWER: B', 'ANSWER: B', 'ANSWER: C']
    sample_scores = []
    for idx, reply in enumerate(replies):
        extracted, score = _extract_and_score(adapter, choices, 'C', reply)
        sample_scores.append(SampleScore(sample_id=f'q-{idx}', group_id='q', generation_index=idx, score=score))

    assert [s.score.extracted_prediction for s in sample_scores] == ['C', 'B', 'B', 'C']
    vote_at_4 = [
        agg.score
        for agg in MeanVoteAtK()(sample_scores)
        if agg.aggregation == 'vote_at_k' and agg.dimensions['k'] == 4
    ]
    assert vote_at_4 == [1.0]


@pytest.mark.parametrize(
    'reply',
    [
        'A patient presents with acute dyspnea and pleuritic chest pain.',
        '* A patient presents with acute dyspnea and pleuritic chest pain.',
        'I think none of the derivations above hold without boundary conditions.',
        'E. coli is a rod-shaped Gram-negative bacterium.',
        'e. coli is a rod-shaped Gram-negative bacterium.',
        'C. elegans has 959 somatic cells in the adult hermaphrodite.',
        'i.e. the denominator vanishes.',
        'A * B = 10',
        '$E$ = mc^2',
        'a, b, and c denote side lengths.',
        'The answer is a positive integer.',
    ],
)
def test_prose_and_species_names_are_not_labels(reply: str) -> None:
    adapter = _adapter()
    choices = [f'option_{i}' for i in range(10)]
    extracted, score = _extract_and_score(adapter, choices, 'A', reply)
    assert extracted == ''
    assert score.main_value == 0.0


def test_uppercase_label_with_explanation_and_self_correction() -> None:
    adapter = _adapter()
    choices = ['p1', 'p2', 'p3', 'p4']
    extracted_a, _ = _extract_and_score(adapter, choices, 'A', 'The answer is A because the other terms vanish.')
    assert extracted_a == 'A'

    reply = 'At first glance, the answer is A.\nRechecking the sign, the final answer is D.\nHope this helps!'
    extracted_d, score_d = _extract_and_score(adapter, choices, 'D', reply)
    assert extracted_d == 'D'
    assert score_d.main_value == 1.0


def test_choice_count_bound_and_empty_choices() -> None:
    adapter = _adapter()
    choices = ['1 stereoisomer', '2 stereoisomers', '4 stereoisomers', '8 stereoisomers']
    extracted, score = _extract_and_score(adapter, choices, 'C', 'I think the answer is 4 stereoisomers.')
    assert extracted == 'C'
    assert score.main_value == 1.0

    empty_state = TaskState(
        model='test',
        sample=Sample(input='Question?', choices=[], target='A'),
        output=ModelOutput.from_content('test', 'ANSWER: A'),
        completed=True,
    )
    assert adapter.extract_answer('ANSWER: A', empty_state) == 'A'


def test_option_content_colon_latex_and_prefix_order() -> None:
    adapter = _adapter()
    choices = ['1', '2', '2.5', '3']
    for reply in (
        'Answer: 2.5',
        '**Answer**: 2.5.',
        'The answer is: 2.5.',
        r'Answer: \(\boxed{2.5}\)',
        '2.5 is the equilibrium constant.',
    ):
        extracted, score = _extract_and_score(adapter, choices, 'C', reply)
        assert extracted == 'C'
        assert score.main_value == 1.0

    extracted_miss, _ = _extract_and_score(adapter, ['1', '2', '3', '4'], 'B', 'The answer is 2.7.')
    assert extracted_miss == ''


def test_unmatched_wrappers_linear_time() -> None:
    t0 = time.perf_counter()
    assert extract_option_labels('Answer: ' + '$' * 48 + 'none', 'ABCD') is None
    assert extract_option_content('Answer: ' + '$' * 48 + 'none', ['1', '2', '3', '4']) is None
    assert (time.perf_counter() - t0) * 1000 < 100.0


def test_content_first_reply_followed_by_prose() -> None:
    adapter = _adapter()
    extracted, score = _extract_and_score(
        adapter, ['Paris', 'London', 'Berlin', 'Rome'], 'A', 'Paris is the capital of France.'
    )
    assert extracted == 'A'
    assert score.main_value == 1.0

"""MMLU-Pro demonstrations keep their option letters readable and consistent with the evaluated question."""

import json
from pathlib import Path

import pytest

from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig


@pytest.mark.parametrize('shuffle_choices', [False, True])
def test_fewshot_rationale_and_evaluation_choices(tmp_path: Path, shuffle_choices: bool) -> None:
    example = {
        'question_id': 0,
        'category': 'math',
        'question': 'Which number is even?',
        'options': ['one', 'two', 'three', 'five'],
        'answer': 'B',
        'cot_content': 'A is odd and B is even. The answer is (B).',
    }
    question = {
        **example,
        'question_id': 1,
        'question': 'Which number is zero?',
        'options': ['zero', 'one', 'two', 'three'],
        'answer': 'A',
        'cot_content': '',
    }
    for split, row in [('validation', example), ('test', question)]:
        (tmp_path / f'{split}.jsonl').write_text(json.dumps(row) + '\n', encoding='utf-8')

    adapter = get_benchmark(
        'mmlu_pro',
        TaskConfig(
            model='mock',
            datasets=['mmlu_pro'],
            seed=42,
            dataset_args={
                'mmlu_pro': {
                    'local_path': str(tmp_path),
                    'subset_list': ['math'],
                    'few_shot_num': 1,
                    'shuffle_choices': shuffle_choices,
                }
            },
        ),
    )
    sample = adapter.load_dataset()['math'][0]
    prompt = sample.input[-1].content
    assert 'A) one\nB) two\nC) three\nD) five\nA is odd and B is even. ANSWER: B.' in prompt
    assert (sample.choices != question['options']) == shuffle_choices
    assert sample.choices[ord(sample.target) - ord('A')] == 'zero'
    assert f'{sample.target}) zero' in prompt.split(question['question'])[-1]


def test_fewshot_option_labels_are_separated_from_option_text() -> None:
    """Letters must not run into option text ("A Judge ad hoc ...") or start the rationale as "A:"."""
    adapter = get_benchmark('mmlu_pro', TaskConfig(model='mock', datasets=['mmlu_pro']))
    sample = adapter.record_to_sample(
        {
            'question_id': 70,
            'category': 'law',
            'question': 'What is the judge ad hoc?',
            'options': ['Judge ad hoc is the president of the ICJ', 'Judge ad hoc is a temporary judge', 'N/A'],
            'answer': 'B',
            'cot_content': "A: Let's think step by step. A judge ad hoc is temporary. The answer is (B).",
        }
    )
    demo = adapter.sample_to_fewshot(sample)
    assert demo == (
        'Question:\nWhat is the judge ad hoc?\nOptions:\n'
        'A) Judge ad hoc is the president of the ICJ\nB) Judge ad hoc is a temporary judge\nC) N/A\n'
        "Answer: Let's think step by step. A judge ad hoc is temporary. ANSWER: B."
    )

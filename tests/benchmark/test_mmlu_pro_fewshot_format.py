"""Regression test for #2377: mmlu_pro few-shot demonstrations must follow the
official format: options labeled "A. <text>" and the rationale prefix rewritten
to "Answer:" so it cannot be mistaken for another option label."""

from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig


def _adapter():
    return get_benchmark('mmlu_pro', TaskConfig(model='mock', datasets=['mmlu_pro']))


def _record(**overrides):
    record = {
        'question_id': 70,
        'category': 'law',
        'question': 'What is the judge ad hoc?',
        'options': [
            'Judge ad hoc is the president of the ICJ',
            'Judge ad hoc is a temporary judge',
            'N/A',
        ],
        'answer': 'B',
        'cot_content': "A: Let's think step by step. A judge ad hoc is temporary. The answer is (B).",
    }
    record.update(overrides)
    return record


def test_fewshot_options_use_dotted_labels():
    out = _adapter().sample_to_fewshot(_adapter().record_to_sample(_record()))
    assert 'A. Judge ad hoc is the president of the ICJ' in out
    assert 'B. Judge ad hoc is a temporary judge' in out
    assert 'C. N/A' in out
    assert '\nA Judge ad hoc' not in out


def test_fewshot_rationale_prefix_is_rewritten():
    out = _adapter().sample_to_fewshot(_adapter().record_to_sample(_record()))
    assert "Answer: Let's think step by step." in out
    assert "A: Let's think step by step." not in out
    assert 'ANSWER: B' in out


def test_rationale_without_prefix_is_untouched():
    out = _adapter().sample_to_fewshot(
        _adapter().record_to_sample(_record(cot_content='Some rationale. The answer is (A).', answer='A'))
    )
    assert 'Some rationale. ANSWER: A' in out

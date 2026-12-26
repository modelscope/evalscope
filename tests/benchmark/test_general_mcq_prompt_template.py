"""general_mcq keeps a prompt_template passed in dataset_args; only the default template is swapped
for the multiple-answer / chain-of-thought variants."""
import pytest

from evalscope.api.evaluator import TaskState
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.utils.multi_choices import MultipleChoiceTemplate

CUSTOM = 'Answer the question.\n{question}\n{choices}\nANSWER: [LETTER] from {letters}'


def _adapter(**dataset_args):
    return get_benchmark(
        'general_mcq',
        TaskConfig(model='mock', datasets=['general_mcq'], dataset_args={'general_mcq': dataset_args}),
    )


@pytest.mark.parametrize('extra_params', [{}, {'multiple_correct': True}, {'use_cot': True}])
def test_custom_prompt_template_is_kept(extra_params):
    assert _adapter(prompt_template=CUSTOM, extra_params=extra_params).prompt_template == CUSTOM


def test_default_template_still_follows_extra_params():
    assert _adapter().prompt_template == MultipleChoiceTemplate.CHINESE_SINGLE_ANSWER_TEMPLATE
    assert (
        _adapter(extra_params={'multiple_correct': True}).prompt_template ==
        MultipleChoiceTemplate.CHINESE_MULTIPLE_ANSWER_TEMPLATE
    )


def test_trimming_chinese_template_keeps_multiple_answer_scoring() -> None:
    template = MultipleChoiceTemplate.CHINESE_MULTIPLE_ANSWER_TEMPLATE.rstrip()
    adapter = _adapter(prompt_template=template, extra_params={'multiple_correct': True})
    sample = adapter.record_to_sample({'question': 'Pick two', 'A': 'x', 'B': 'y', 'C': 'z', 'answer': ['A', 'C']})
    state = TaskState(model='mock', sample=sample, output=ModelOutput.from_content('mock', '答案：AC'), completed=True)

    assert adapter.calculate_metrics(state).score.main_value == 1.0
    prompt = adapter.format_fewshot_template(adapter.sample_to_fewshot(sample), sample)
    assert prompt.startswith(MultipleChoiceTemplate.CHINESE_FEW_SHOT_TEMPLATE.splitlines()[0])
    assert '答案：AC' in prompt


@pytest.mark.parametrize(
    ('instruction', 'reply', 'demonstrated'),
    [
        ('请只输出“答案：”和选项字母。', '答案：B', '答案：B'),
        ('请按 **答案**: [LETTER] 的格式作答。', '答案:B', '答案：B'),
        ('请用 ANSWER: [LETTER] 作答。', 'ANSWER: B', 'ANSWER: B'),
        ('Use Answer: [LETTER] instead of 答案：X.', 'Answer: B', 'ANSWER: B'),
        ('Pick one option.', 'ANSWER: B', 'ANSWER: B'),
    ],
)
def test_custom_template_uses_the_same_marker_for_demonstrations_and_grading(
    instruction: str, reply: str, demonstrated: str
) -> None:
    adapter = _adapter(prompt_template=instruction + '\n{question}\n{choices}')
    sample = adapter.record_to_sample({'question': '1+1?', 'A': '1', 'B': '2', 'answer': 'B'})
    demonstration = adapter.sample_to_fewshot(sample)
    state = TaskState(model='mock', sample=sample, output=ModelOutput.from_content('mock', reply), completed=True)

    assert demonstration.splitlines()[-1] == demonstrated
    assert adapter.calculate_metrics(state).score.main_value == 1.0

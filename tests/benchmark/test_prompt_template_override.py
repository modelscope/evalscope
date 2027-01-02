"""C-Eval, MaritimeBench, TruthfulQA and MMMLU format prompts with a prompt_template passed in dataset_args.

C-Eval and MaritimeBench declared their default template in BenchmarkMeta, but formatted prompts from the module
constant. TruthfulQA replaced the template in __init__, and MMMLU replaced it with the subset's language prompt, so a
prompt_template set through dataset_args was accepted and then ignored.

RealWorldQA, MMStar, BLINK, ERQA, WorldVQA and Maritime-OCR-Bench build the request in record_to_sample and previously
bypassed a configured prompt_template as well.
"""
import pytest

from evalscope.api.dataset import Sample
from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.ceval.ceval_adapter import USER_PROMPT_TEMPLATE
from evalscope.benchmarks.maritime_bench.maritime_bench_adapter import MARITIME_PROMPT_TEMPLATE
from evalscope.benchmarks.mmmlu.prompt import LANGUAGE_PROMPT_MAP
from evalscope.config import TaskConfig
from evalscope.evaluation_versioning import ResolvedBenchmarkSpec, build_benchmark_identity
from evalscope.utils.multi_choices import MultipleChoiceTemplate

CEVAL_CUSTOM = 'Subject: {subject}\nQ: {question}\n{choices}\nReply with 答案：X'
MARITIME_CUSTOM = 'Q: {question}\n{choices}\nPut the option in [].'


def _adapter(name: str, **dataset_args):
    return get_benchmark(name, TaskConfig(model='mock', datasets=[name], dataset_args={name: dataset_args}))


def _ceval_sample() -> Sample:
    return Sample(input='1+1=?', choices=['1', '2', '3', '4'], target='B', metadata={'subject': 'computer_network'})


def _maritime_sample() -> Sample:
    return Sample(input='1+1=?', choices=['1', '2', '3', '4'], target='B')


@pytest.mark.parametrize(
    'name, template, sample, expected',
    [
        ('ceval', CEVAL_CUSTOM, _ceval_sample(), 'Subject: 计算机网络\nQ: 1+1=?\nA. 1\nB. 2\nC. 3\nD. 4\nReply with 答案：X'),
        ('maritime_bench', MARITIME_CUSTOM, _maritime_sample(), 'Q: 1+1=?\nA. 1\nB. 2\nC. 3\nD. 4\nPut the option in [].'),
    ],
)
def test_dataset_args_prompt_template_is_used(name, template, sample, expected):
    adapter = _adapter(name, prompt_template=template)
    assert adapter.prompt_template == template
    assert adapter.format_prompt_template(sample) == expected


@pytest.mark.parametrize(
    'name, default, sample',
    [('ceval', USER_PROMPT_TEMPLATE, _ceval_sample()), ('maritime_bench', MARITIME_PROMPT_TEMPLATE, _maritime_sample())],
)
def test_default_prompt_is_unchanged(name, default, sample):
    adapter = _adapter(name)
    assert adapter.prompt_template == default
    prompt = adapter.format_prompt_template(sample)
    assert prompt.startswith(default.split('{')[0])
    assert '1+1=?' in prompt and 'D. 4' in prompt


MC_CUSTOM = 'Q: {question}\n{choices}\nReply with one of {letters}.'


@pytest.mark.parametrize('multiple_correct', [False, True])
def test_truthful_qa_dataset_args_prompt_template_is_used(multiple_correct):
    adapter = _adapter('truthful_qa', prompt_template=MC_CUSTOM, extra_params={'multiple_correct': multiple_correct})
    sample = Sample(input='1+1=?', choices=['1', '2'], target=['B'])
    assert adapter.format_prompt_template(sample) == 'Q: 1+1=?\nA) 1\nB) 2\nReply with one of A,B.'


@pytest.mark.parametrize(
    'multiple_correct, default',
    [(False, MultipleChoiceTemplate.SINGLE_ANSWER), (True, MultipleChoiceTemplate.MULTIPLE_ANSWER)],
)
def test_truthful_qa_default_prompt_is_unchanged(multiple_correct, default):
    adapter = _adapter('truthful_qa', extra_params={'multiple_correct': multiple_correct})
    assert adapter.prompt_template == default


@pytest.mark.parametrize('language', ['ZH_CN', 'FR_FR'])
def test_mmmlu_dataset_args_prompt_template_is_used(language):
    adapter = _adapter('mmmlu', prompt_template=MC_CUSTOM)
    sample = Sample(input='1+1=?', choices=['1', '2', '3', '4'], target='B', metadata={'language': language})
    assert adapter.format_prompt_template(sample) == 'Q: 1+1=?\nA) 1\nB) 2\nC) 3\nD) 4\nReply with one of A,B,C,D.'


@pytest.mark.parametrize('language', ['ZH_CN', 'FR_FR'])
def test_mmmlu_dataset_args_default_template_is_used(language):
    """A configured template equal to the declared default is still used as given."""
    adapter = _adapter('mmmlu', prompt_template=MultipleChoiceTemplate.SINGLE_ANSWER_COT)
    sample = Sample(input='1+1=?', choices=['1', '2', '3', '4'], target='B', metadata={'language': language})
    prompt = adapter.format_prompt_template(sample)
    assert prompt.startswith(MultipleChoiceTemplate.SINGLE_ANSWER_COT.split('{')[0])


@pytest.mark.parametrize('dataset_args', [{}, {'prompt_template': None}])
@pytest.mark.parametrize('language', ['ZH_CN', 'FR_FR'])
def test_mmmlu_default_prompt_uses_subset_language(language, dataset_args):
    adapter = _adapter('mmmlu', **dataset_args)
    sample = Sample(input='1+1=?', choices=['1', '2', '3', '4'], target='B', metadata={'language': language})
    prompt = adapter.format_prompt_template(sample)
    assert prompt.startswith(LANGUAGE_PROMPT_MAP[language].split('{')[0])


# The questions of MMStar, BLINK and ERQA list their options, as in the sample examples of those benchmarks.
MM_STAR_QUESTION = (
    'Which option describe the object relationship in the image correctly?\n'
    'Options: A: The suitcase is on the book., B: The suitcase is beneath the cat., '
    'C: The suitcase is beneath the bed., D: The suitcase is beneath the book.'
)
BLINK_QUESTION = (
    'Which one of the second or the third image shares the same style as the reference image?\n'
    'Select from the following choices.\n(A) the second image\n(B) the third image\n'
)
ERQA_QUESTION = (
    'If the yellow robot gripper follows the yellow trajectory, what will happen? '
    'Choices: A. Robot puts the soda on the wooden steps. '
    'B. Robot moves the soda in front of the wooden steps. '
    'C. Robot moves the soda to the very top of the wooden steps. '
    'D. Robot picks up the soda can and moves it up. '
    'Please answer directly with only the letter of the correct option and nothing else.'
)
MARITIME_OCR_QUESTION = '请提取所有关键信息，并以 JSON 格式返回。'
VLM_CASES = {
    'real_world_qa': ({'question': 'How many cars?', 'answer': '3', 'image_path': 'a.webp'}, 'How many cars?', ''),
    'mm_star': ({'question': MM_STAR_QUESTION, 'answer': 'A'}, MM_STAR_QUESTION, 'A,B,C,D'),
    'blink': (
        {'prompt': BLINK_QUESTION, 'choices': ['the second image', 'the third image'], 'answer': '(A)'},
        BLINK_QUESTION,
        'A,B',
    ),
    'erqa': (
        {'question': ERQA_QUESTION, 'answer': 'A', 'question_id': 'ERQA_1', 'question_type': 'Trajectory Reasoning'},
        ERQA_QUESTION,
        'A,B,C,D',
    ),
    'world_vqa': (
        {'question': 'What breed of dog is in the picture?', 'answer': 'Greek Hound', 'category': 'Nature & Environment'},
        'What breed of dog is in the picture?',
        '',
    ),
    'maritime_ocr_bench': (
        {
            'messages': [{'content': f'<image>{MARITIME_OCR_QUESTION}'}, {'content': '{"Document ID": "1"}'}],
            'images': [],
            'task_type': 'IE',
        },
        MARITIME_OCR_QUESTION,
        '',
    ),
}


@pytest.mark.parametrize('name', VLM_CASES)
def test_vlm_dataset_args_prompt_template_is_used(name):
    record, question, _ = VLM_CASES[name]
    adapter = _adapter(name, prompt_template='Q: {question}\nReply with the answer only.')
    sample = adapter.record_to_sample(record)
    assert sample.input[0].text == f'Q: {question}\nReply with the answer only.'
    if name == 'maritime_ocr_bench':
        assert sample.metadata['prompt'] == f'<image>{MARITIME_OCR_QUESTION}'


@pytest.mark.parametrize('name', VLM_CASES)
@pytest.mark.parametrize('dataset_args', [{}, {'prompt_template': None}])
def test_vlm_default_prompt_is_unchanged(name, dataset_args):
    record, question, letters = VLM_CASES[name]
    default = _adapter(name).prompt_template
    sample = _adapter(name, **dataset_args).record_to_sample(record)
    assert sample.input[0].text == default.format(question=question, letters=letters)


@pytest.mark.parametrize('name', ['erqa', 'world_vqa', 'maritime_ocr_bench'])
@pytest.mark.parametrize('blank_template', [None, '', '   '])
def test_vlm_blank_prompt_template_preserves_default_and_cache_identity(name, blank_template):
    record, question, _ = VLM_CASES[name]
    default_cfg = TaskConfig(model='mock', datasets=[name])
    default_adapter = get_benchmark(name, default_cfg)
    blank_cfg = TaskConfig(model='mock', datasets=[name], dataset_args={name: {'prompt_template': blank_template}})
    blank_adapter = get_benchmark(name, blank_cfg)
    custom_cfg = TaskConfig(model='mock', datasets=[name], dataset_args={name: {'prompt_template': 'Q: {question}'}})
    custom_adapter = get_benchmark(name, custom_cfg)

    assert blank_adapter.record_to_sample(record).input[0].text == question
    default_fp = build_benchmark_identity(
        ResolvedBenchmarkSpec.from_adapter(default_adapter, default_cfg),
        default_adapter.benchmark_meta.evaluation_version,
        default_cfg,
    ).fingerprint
    blank_fp = build_benchmark_identity(
        ResolvedBenchmarkSpec.from_adapter(blank_adapter, blank_cfg),
        blank_adapter.benchmark_meta.evaluation_version,
        blank_cfg,
    ).fingerprint
    custom_fp = build_benchmark_identity(
        ResolvedBenchmarkSpec.from_adapter(custom_adapter, custom_cfg),
        custom_adapter.benchmark_meta.evaluation_version,
        custom_cfg,
    ).fingerprint
    assert blank_fp == default_fp
    assert custom_fp != default_fp


@pytest.mark.parametrize('name', ['mm_star', 'blink', 'erqa'])
def test_vlm_letters_placeholder_lists_each_option_once(name):
    record, question, letters = VLM_CASES[name]
    adapter = _adapter(name, prompt_template='{question}\nReply with one of {letters}.')
    assert adapter.record_to_sample(record).input[0].text == f'{question}\nReply with one of {letters}.'


@pytest.mark.parametrize('name', ['mm_star', 'blink', 'erqa'])
@pytest.mark.parametrize('template', [MC_CUSTOM, MultipleChoiceTemplate.SINGLE_ANSWER])
def test_vlm_choices_placeholder_is_rejected(name, template):
    adapter = _adapter(name, prompt_template=template)
    with pytest.raises(ValueError, match=r'cannot use \{choices\}'):
        adapter.record_to_sample(VLM_CASES[name][0])

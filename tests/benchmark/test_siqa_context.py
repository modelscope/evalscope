from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig


def test_siqa_prompt_includes_the_context() -> None:
    adapter = get_benchmark('siqa', TaskConfig(model='mock-model', datasets=['siqa']))
    record = {
        'context': 'Jordan left all the food for the camping trip at home.',
        'question': 'How would Jordan feel afterwards?',
        'choices': ['horrible', 'happy', 'proud'],
        'answer': 'A',
    }

    sample = adapter.record_to_sample(record)
    prompt = adapter.format_prompt_template(sample)

    assert f'{record["context"]}\n{record["question"]}\n\nA) horrible' in prompt
    assert sample.target == 'A'

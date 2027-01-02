import re
from typing import Optional

from .content import ContentReasoning

_THINK_TAG_PATTERN = re.compile(
    r'<think(?P<attrs>(?:\s+(?:signature="[^"]*"|redacted="(?:true|false)"))*)\s*>(?P<reasoning>.*?)</think>',
    re.DOTALL,
)
_THINK_ATTR_PATTERN = re.compile(r'(signature|redacted)="([^"]*)"')


def parse_content_with_reasoning(content: str) -> tuple[str, Optional[ContentReasoning]]:
    """
    Looks for and extracts <think/> tags into reasoning text.

    Returns a tuple:
    - The first element is the input content with the <think> tag and its contents fully removed.
    - The second element is a ContentReasoning object (or None if no <think> tag is found).
    """
    matches = list(_THINK_TAG_PATTERN.finditer(content))
    if not matches:
        return content, None

    reasoning_parts: list[str] = []
    signature: Optional[str] = None
    redacted = False

    for match in matches:
        attrs = dict(_THINK_ATTR_PATTERN.findall(match.group('attrs')))
        if 'signature' in attrs:
            signature = attrs['signature']
        if attrs.get('redacted') == 'true':
            redacted = True
        part = match.group('reasoning').strip()
        if part:
            reasoning_parts.append(part)

    cleaned = _THINK_TAG_PATTERN.sub('', content).strip()
    return (
        cleaned,
        ContentReasoning(
            reasoning='\n'.join(reasoning_parts),
            signature=signature,
            redacted=redacted,
        ),
    )

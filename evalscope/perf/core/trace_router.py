"""Per-run protocol selection for OpenAI workload traces."""

from typing import Dict
from urllib.parse import urlsplit

from evalscope.perf.arguments import _OPENAI_API_ENDPOINT_MAP, Arguments
from evalscope.perf.plugin.api.base import ApiPluginBase
from evalscope.perf.plugin.datasets.workload_trace import WorkloadTraceDatasetPlugin
from evalscope.perf.plugin.registry import ApiRegistry
from evalscope.perf.utils.body_meta import BODY_META_API


def _endpoint(url: str, api: str) -> str:
    parsed = urlsplit(url)
    path = parsed.path.rstrip('/')
    for suffix in ('/chat/completions', '/responses'):
        if path.endswith(suffix):
            path = path[: -len(suffix)] + '/' + _OPENAI_API_ENDPOINT_MAP[api]
            return parsed._replace(path=path).geturl()
    raise ValueError('Per-record api requires a base URL or a Chat Completions or Responses endpoint')


class TraceRouter:
    """Build each protocol once and dispatch using immutable per-request metadata."""

    def __init__(self, args: Arguments, dataset: WorkloadTraceDatasetPlugin) -> None:
        self.plugins: Dict[str, ApiPluginBase] = {}
        for api in dataset.apis:
            params = args.model_copy(
                update={
                    'api': api,
                    'url': _endpoint(args.url, api),
                    'apply_chat_template': api == 'openai',
                }
            )
            self.plugins[api] = ApiRegistry.get_class(api)(params, tokenizer=dataset.tokenizer)

    def build_request(self, messages: dict) -> dict:
        """Keep the route internal and preserve the selected plugin's normal defaults."""
        api = messages[BODY_META_API]
        request = self.plugins[api].build_request(messages)
        if request is None:
            raise ValueError(f'Could not build {api} request from workload_trace')
        request[BODY_META_API] = api
        return request

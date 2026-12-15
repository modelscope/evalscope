"""FastMCP stdio fixture whose only tool always raises, so the tool result carries ``isError``."""

from mcp.server.fastmcp import FastMCP

mcp = FastMCP('evalscope-test-error')


@mcp.tool()
def fail(message: str) -> str:
    raise ValueError(f'failed: {message}')


if __name__ == '__main__':
    mcp.run()

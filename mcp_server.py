from mcp.server.fastmcp import FastMCP
from tools import search_web, browse_page

mcp = FastMCP("VeritasAI Tools")


@mcp.tool()
def search_claim(query: str) -> str:
    """Search the internet for evidence related to a factual claim."""
    return search_web(query)


@mcp.tool()
def read_webpage(url: str) -> str:
    """Read text from a public HTTPS webpage."""
    return browse_page(url)


if __name__ == "__main__":
    mcp.run(transport="stdio")

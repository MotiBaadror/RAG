from fastmcp import FastMCP

mcp = FastMCP("LlamaIndex-RAG")

@mcp.tool()
async def query_rag(query: str) -> str:
    """
    Search through documents using LlamaIndex.
    """
    # Logic for LlamaIndex RAG will go here
    return f"MCP Response: I found some info about '{query}' in your docs."

if __name__ == "__main__":
    # Start the MCP server using SSE transport
    mcp.run(transport="sse")
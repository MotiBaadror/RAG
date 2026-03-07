from fastapi import FastAPI, Query
from mcp.client.session import ClientSession
from mcp.client.sse import sse_client
import uvicorn

app = FastAPI()

# Point this to your MCP Server's SSE endpoint
MCP_SERVER_URL = "http://localhost:8000/sse"


@app.post("/ask")
async def ask_rag(question: str = Query(...)):
    async with sse_client(MCP_SERVER_URL) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            # Connect and initialize the MCP protocol
            await session.initialize()

            # Call the specific tool hosted on the mcp_server
            result = await session.call_tool("query_rag", arguments={"query": question})
            print(result)
            # return {"answer": result.content[0].text}
            return {"answer": result}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
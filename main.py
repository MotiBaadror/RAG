import os
from fastapi import FastAPI, Body
from fastmcp import FastMCP
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from chatmodel import get_chat_model
from dir_configs import ROOT_DIR
Settings.llm = get_chat_model()
Settings.embed_model =  HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")

# --- 1. Setup MCP ---
mcp = FastMCP("Vanshita_Fashion_RAG")

# --- 2. Setup FastAPI & RAG ---
app = FastAPI(title="Vanshitaaz RAG Service")

# Global index variable
index = None


@app.on_event("startup")
async def load_rag():
    global index
    print("🚀 Initializing RAG Index...")
    # Ensure you have a 'data' folder with your Excel/CSV files
    data_dir = os.path.join(ROOT_DIR, "data/excels")
    if not os.path.exists( data_dir):
        os.makedirs(data_dir)
        print("📁 Created /data folder. Please drop your Excel files there.")

    documents = SimpleDirectoryReader(data_dir).load_data()
    index = VectorStoreIndex.from_documents(documents)
    print("✅ Index Ready.")


# --- 3. The MCP Tool ---
@mcp.tool()
def search_catalog(query: str) -> str:
    """Searches the company product catalog and policies."""
    query_engine = index.as_query_engine()
    response = query_engine.query(query)
    return str(response)


# --- 4. The FastAPI Endpoint ---
@app.post("/query")
async def query_endpoint(payload: dict = Body(...)):
    user_query = payload.get("prompt", "")
    query_engine = index.as_query_engine()
    response = query_engine.query(user_query)
    return {"answer": str(response)}


# --- 5. Mount MCP to FastAPI ---
# This allows the host to connect via SSE at http://localhost:8000/mcp/sse
mcp_app = mcp.http_app(path="/mcp")
app.mount("/mcp", mcp_app)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
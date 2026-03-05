import os
from contextlib import asynccontextmanager
from fastmcp import FastMCP
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from chatmodel import get_chat_model
from dir_configs import ROOT_DIR

# 1. Configuration
Settings.llm = get_chat_model()
Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 2. Global reference for the pre-loaded engine
# This stays in memory as long as the script is running
_state = {
    "query_engine": None
}


@asynccontextmanager
async def startup_lifespan(server: FastMCP):
    """
    Runs ONCE when the server starts.
    Loads documents and prepares the engine.
    """
    print("🚀 Initializing RAG Index...")
    data_dir = os.path.join(ROOT_DIR, "data/excels")

    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        print(f"📁 Created {data_dir}.")

    # Perform the heavy lifting once
    documents = SimpleDirectoryReader(data_dir).load_data()
    index = VectorStoreIndex.from_documents(documents)

    # Store the engine in our global state dictionary
    _state["query_engine"] = index.as_query_engine()

    print("✅ RAG Index and Engine Ready.")
    yield
    # Cleanup logic (if any) goes here
    _state["query_engine"] = None
    print("🛑 Shutting down...")


# 3. Initialize MCP
mcp = FastMCP("Vanshitaaz-RAG", lifespan=startup_lifespan)


# 4. The Tool
@mcp.tool()
def query_rag(query: str) -> str:
    """Searches the company product catalog and policies."""
    engine = _state["query_engine"]

    if engine is None:
        return "Error: RAG engine is still initializing or failed to load."

    response = engine.query(query)
    return str(response)


if __name__ == "__main__":
    # Note: FastMCP run handles the lifespan execution automatically
    mcp.run(transport="sse")
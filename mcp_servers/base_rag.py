import os
from contextlib import asynccontextmanager
from fastmcp import FastMCP
from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    Settings,
    StorageContext,
    load_index_from_storage
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from chatmodel import get_chat_model
from dir_configs import ROOT_DIR

# 1. Configuration
Settings.llm = get_chat_model()
Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
dataset_name = 'qa_data'

PERSIST_DIR = os.path.join(ROOT_DIR, f"storage/{dataset_name}")
DATA_DIR = os.path.join(ROOT_DIR, f"data/{dataset_name}")

_state = {"query_engine": None}


@asynccontextmanager
async def startup_lifespan(server: FastMCP):
    """
    Check if indexed data exists on disk.
    If yes, load it. If no, create it and save it.
    """
    print("🔍 Checking for existing index...")

    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)

    # Check if the 'storage' folder exists and has content
    if os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):
        print("💾 Loading Index from Storage...")
        storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
        index = load_index_from_storage(storage_context)
    else:
        # os.makedirs()
        print("🚀 No index found. Creating new Index from scratch...")
        documents = SimpleDirectoryReader(DATA_DIR).load_data()
        index = VectorStoreIndex.from_documents(documents)

        # Save the index for next time
        print(f"📦 Saving index to {PERSIST_DIR}...")
        index.storage_context.persist(persist_dir=PERSIST_DIR)

    _state["query_engine"] = index.as_query_engine()
    print("✅ RAG System Ready.")
    yield
    _state["query_engine"] = None


mcp = FastMCP("Vanshitaaz-RAG", lifespan=startup_lifespan)


@mcp.tool()
def query_rag(query: str) -> str:
    """Searches the company product catalog and policies."""
    engine = _state["query_engine"]
    if engine is None:
        return "Error: RAG engine not initialized."

    response = engine.query(query)
    return str(response)


if __name__ == "__main__":
    mcp.run(transport="sse")
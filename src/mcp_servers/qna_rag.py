import os
from contextlib import asynccontextmanager

import pandas as pd
from fastmcp import FastMCP
from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    Settings,
    StorageContext,
    load_index_from_storage, Document, Response
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from chatmodel import get_chat_model
from dir_configs import ROOT_DIR, add_rootpath
from mcp_servers.rag_config import BaseRagConfig

# 1. Configuration
Settings.llm = get_chat_model()
Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
rag_config = BaseRagConfig(
    dataset_name='qna_data_300_sample',
    csv_file=add_rootpath('data/qa_data/qa_data_300_sample.csv')
)

# PERSIST_DIR = os.path.join(ROOT_DIR, f"storage/{rag_config.dataset_name}")
DATA_DIR = os.path.join(ROOT_DIR, f"data/{rag_config.dataset_name}")

_state = {"query_engine": None}


def prepare_documents(file_path=rag_config.csv_file):
    csv_file = add_rootpath(file_path)
    df = pd.read_csv(csv_file)
    documents = []
    for i in range(len(df)):
        doc = Document(metadata={'title':df.iloc[i,0]}, text=df.iloc[i,1])
        documents.append(doc)
        # if i ==2:
        #     break
    print(f'Total {len(documents)} found for vectorization')
    return documents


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
    if os.path.exists(rag_config.persist_dir) and os.listdir(rag_config.persist_dir):
        print("💾 Loading Index from Storage...")
        storage_context = StorageContext.from_defaults(persist_dir=rag_config.persist_dir)
        index = load_index_from_storage(storage_context)
    else:
        # os.makedirs()
        print("🚀 No index found. Creating new Index from scratch...")
        documents = prepare_documents()# SimpleDirectoryReader(DATA_DIR).load_data()
        index = VectorStoreIndex.from_documents(documents)

        # Save the index for next time
        print(f"📦 Saving index to {rag_config.persist_dir}...")
        index.storage_context.persist(persist_dir=rag_config.persist_dir)

    _state["query_engine"] = index.as_query_engine()
    print("✅ RAG System Ready.")
    yield
    _state["query_engine"] = None


mcp = FastMCP("Vanshitaaz-RAG", lifespan=startup_lifespan)


@mcp.tool()
def query_rag(query: str) -> Response:
    """Searches the company product catalog and policies."""
    engine = _state["query_engine"]
    if engine is None:
        return "Error: RAG engine not initialized."

    response = engine.query(query)
    # return str(response)
    return response


if __name__ == "__main__":
    mcp.run(transport="sse")
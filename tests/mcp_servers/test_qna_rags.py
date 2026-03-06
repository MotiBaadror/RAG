from llama_index.core import Document

from mcp_servers.qna_rag import prepare_documents
import pytest

def test_prepare_documents():
    docs = prepare_documents()
    assert isinstance(docs, list)
    assert isinstance(docs[0], Document)

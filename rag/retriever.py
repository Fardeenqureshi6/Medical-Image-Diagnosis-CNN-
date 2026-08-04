import os
from typing import List, Dict, Any
import numpy as np
from .embeddings import EmbeddingService
from .vector_store import FAISSVectorStore


class Retriever:
    """Retrieve the most relevant chunks for a user question."""

    def __init__(self, vector_store: FAISSVectorStore, embedding_service: EmbeddingService, top_k: int | None = None):
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.top_k = top_k or int(os.getenv("TOP_K", "4"))

    def retrieve(self, query: str) -> List[Dict[str, Any]]:
        """Retrieve top-k relevant chunks from the FAISS index."""
        if self.vector_store.index is None:
            self.vector_store.load()

        query_embedding = self.embedding_service.embed_texts([query])[0]
        query_vector = np.array([query_embedding], dtype="float32")
        distances, indices = self.vector_store.index.search(query_vector, self.top_k)

        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx == -1:
                continue
            chunk = self.vector_store.metadata[int(idx)]
            results.append({
                "text": chunk["text"],
                "source": chunk["source"],
                "page_number": chunk["page_number"],
                "similarity_score": round(float(1 / (1 + distance)), 4),
            })
        return results

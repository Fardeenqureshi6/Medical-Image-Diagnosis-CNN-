import os
import json
from typing import List, Dict, Any
import faiss
import numpy as np


class FAISSVectorStore:
    """Store embeddings in a FAISS index and save metadata for retrieval."""

    def __init__(self, index_path: str | None = None, metadata_path: str | None = None):
        self.index_path = index_path or os.getenv("FAISS_INDEX_PATH", "./vector_db/legal_index.faiss")
        self.metadata_path = metadata_path or os.getenv("FAISS_METADATA_PATH", "./vector_db/legal_index_meta.json")
        self.index = None
        self.metadata: List[Dict[str, Any]] = []

    def create_index(self, embeddings: List[List[float]]) -> None:
        """Create a new FAISS index from embeddings."""
        if not embeddings:
            raise ValueError("Cannot create an empty index")
        dimension = len(embeddings[0])
        self.index = faiss.IndexFlatL2(dimension)
        vectors = np.array(embeddings, dtype="float32")
        self.index.add(vectors)

    def save(self) -> None:
        """Persist the FAISS index and metadata to disk."""
        if self.index is None:
            raise RuntimeError("Index is not initialized")
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        faiss.write_index(self.index, self.index_path)
        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, indent=2)

    def load(self) -> None:
        """Load an existing FAISS index and metadata from disk."""
        if not os.path.exists(self.index_path):
            raise FileNotFoundError(f"Index file not found: {self.index_path}")
        self.index = faiss.read_index(self.index_path)
        if os.path.exists(self.metadata_path):
            with open(self.metadata_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)

    def add_documents(self, chunks: List[Dict[str, Any]], embeddings: List[List[float]]) -> None:
        """Add chunk metadata and embeddings to the index."""
        if self.index is None:
            self.create_index(embeddings)
        else:
            vectors = np.array(embeddings, dtype="float32")
            self.index.add(vectors)
        self.metadata.extend(chunks)

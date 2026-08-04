import os
from typing import List
from sentence_transformers import SentenceTransformer


class EmbeddingService:
    """Generate embeddings for text chunks using a sentence-transformer model."""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        self.model = SentenceTransformer(self.model_name)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Create dense embeddings for the provided text chunks."""
        try:
            embeddings = self.model.encode(texts, convert_to_numpy=True)
            return embeddings.astype(float).tolist()
        except Exception as exc:
            raise RuntimeError(f"Embedding generation failed: {exc}") from exc

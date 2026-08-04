import re
from typing import List, Dict


class TextSplitter:
    """Clean text and split it into manageable chunks."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def clean_text(self, text: str) -> str:
        """Remove excessive whitespace and normalize text."""
        if not text:
            return ""
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def split_text(self, documents: List[Dict[str, object]]) -> List[Dict[str, object]]:
        """Convert document pages into smaller overlapping chunks."""
        chunks = []
        for doc in documents:
            cleaned_text = self.clean_text(str(doc["text"]))
            if not cleaned_text:
                continue

            words = cleaned_text.split()
            start = 0
            while start < len(words):
                end = min(start + self.chunk_size, len(words))
                chunk_text = " ".join(words[start:end])
                if chunk_text.strip():
                    chunks.append({
                        "text": chunk_text,
                        "source": doc["source"],
                        "page_number": doc["page_number"],
                    })
                if end == len(words):
                    break
                start = end - self.chunk_overlap

        return chunks

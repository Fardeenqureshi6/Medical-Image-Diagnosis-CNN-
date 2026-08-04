import os
from typing import List, Dict
from pypdf import PdfReader


class PDFLoader:
    """Load and extract text from PDF files."""

    def __init__(self, upload_dir: str):
        self.upload_dir = upload_dir

    def load_documents(self, file_paths: List[str]) -> List[Dict[str, object]]:
        """Extract text and metadata from one or more PDFs."""
        documents = []
        for file_path in file_paths:
            try:
                reader = PdfReader(file_path)
                text_chunks = []
                for page_number, page in enumerate(reader.pages, start=1):
                    text = page.extract_text() or ""
                    if text.strip():
                        text_chunks.append({
                            "page_number": page_number,
                            "text": text.strip(),
                            "source": os.path.basename(file_path),
                        })
                documents.extend(text_chunks)
            except Exception as exc:
                raise RuntimeError(f"Failed to read PDF {file_path}: {exc}") from exc
        return documents

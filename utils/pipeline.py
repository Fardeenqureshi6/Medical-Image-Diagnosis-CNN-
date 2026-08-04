import os
from typing import List, Dict, Any
from rag.pdf_loader import PDFLoader
from rag.text_splitter import TextSplitter
from rag.embeddings import EmbeddingService
from rag.vector_store import FAISSVectorStore
from rag.retriever import Retriever
from rag.prompt import PromptBuilder
from rag.generator import Generator


class LegalRAGPipeline:
    """Coordinate PDF ingestion, embedding, retrieval, and generation."""

    def __init__(self):
        self.upload_dir = os.getenv("UPLOAD_DIR", "./data/uploads")
        self.pdf_loader = PDFLoader(self.upload_dir)
        self.text_splitter = TextSplitter(chunk_size=800, chunk_overlap=100)
        self.embedding_service = EmbeddingService()
        self.vector_store = FAISSVectorStore()
        self.retriever = Retriever(self.vector_store, self.embedding_service)
        self.prompt_builder = PromptBuilder()
        self.generator = Generator()

    def ingest_documents(self, file_paths: List[str]) -> List[Dict[str, Any]]:
        """Process uploaded PDF files into indexed chunks."""
        documents = self.pdf_loader.load_documents(file_paths)
        chunks = self.text_splitter.split_text(documents)
        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.embedding_service.embed_texts(texts)
        self.vector_store.add_documents(chunks, embeddings)
        self.vector_store.save()
        return chunks

    def answer_question(self, question: str) -> Dict[str, Any]:
        """Answer a question using retrieved context and the LLM."""
        retrieved_chunks = self.retriever.retrieve(question)
        prompt = self.prompt_builder.build(question, retrieved_chunks)
        answer = self.generator.generate(prompt)
        return {
            "answer": answer,
            "sources": retrieved_chunks,
        }

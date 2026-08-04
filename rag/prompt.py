from typing import List, Dict


class PromptBuilder:
    """Build a prompt that forces the model to answer only from retrieved context."""

    def build(self, question: str, context_chunks: List[Dict[str, object]]) -> str:
        if not context_chunks:
            return (
                "You are a legal assistant. "
                "You must answer only from the provided legal documents. "
                "If the context is insufficient, respond exactly with: "
                "I couldn't find enough information in the provided legal documents."
            )

        context_text = "\n\n".join(
            f"Source: {chunk['source']} | Page: {chunk['page_number']}\n{chunk['text']}" for chunk in context_chunks
        )

        return (
            "You are a legal document question answering assistant. "
            "Answer using only the information in the provided context. "
            "Do not invent facts. "
            "If the context does not contain enough information, respond exactly with: "
            "I couldn't find enough information in the provided legal documents.\n\n"
            f"Question: {question}\n\nContext:\n{context_text}"
        )

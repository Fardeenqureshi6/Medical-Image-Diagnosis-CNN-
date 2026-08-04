import os
from typing import List, Dict, Any
from openai import OpenAI


class Generator:
    """Use an LLM to generate grounded answers from retrieved context."""

    def __init__(self, model_name: str | None = None):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model_name = model_name or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    def generate(self, prompt: str) -> str:
        """Generate a response using the prompt and retrieved context."""
        try:
            response = self.client.responses.create(
                model=self.model_name,
                input=prompt,
                temperature=0.1,
            )
            return response.output_text.strip()
        except Exception as exc:
            raise RuntimeError(f"LLM generation failed: {exc}") from exc

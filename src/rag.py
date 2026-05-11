from .llm import LLMClient


class RAGPipeline:
    """Combine retrieved documents with LLM to generate answers"""

    def __init__(self):
        self.llm = LLMClient()

    async def answer(self, query: str, documents: list) -> str:
        context = "\n\n---\n\n".join(
            f"[{doc['source']}]:\n{doc['text']}" for doc in documents
        )

        prompt = f"""You are a helpful assistant. Answer the question based on the provided context.

Context:
{context}

Question: {query}

If the context doesn't contain enough information, say so clearly. Otherwise, provide a concise answer."""

        return await self.llm.generate(prompt)

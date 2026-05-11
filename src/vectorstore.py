import chromadb
import os
from typing import List, Dict


class VectorStore:
    """ChromaDB wrapper for document storage"""

    def __init__(self):
        path = os.getenv("CHROMA_PATH", "./data/chroma_db")
        self.client = chromadb.PersistentClient(path=path)
        self.collection = self.client.get_or_create_collection(
            name="rag_documents",
            metadata={"hnsw:space": "cosine"},
        )

    async def add_document(self, source: str, text: str):
        """Add a document to the collection"""
        import ollama
        embedding = ollama.embed(model="nomic-embed-text", input=text)
        embedding_vec = embedding["embeddings"][0]

        self.collection.add(
            documents=[text],
            embeddings=[embedding_vec],
            ids=[source],
            metadatas=[{"source": source}],
        )

    async def search(self, query: str, top_k: int = 3) -> List[Dict]:
        """Search for relevant documents"""
        import ollama
        embedding = ollama.embed(model="nomic-embed-text", input=query)
        embedding_vec = embedding["embeddings"][0]

        results = self.collection.query(
            query_embeddings=[embedding_vec],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        docs = []
        for i in range(len(results["ids"][0])):
            score = 1 - results["distances"][0][i]
            docs.append({
                "source": results["metadatas"][0][i]["source"],
                "text": results["documents"][0][i],
                "score": score,
            })
        return docs

    async def count(self) -> int:
        return self.collection.count()

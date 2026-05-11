#!/usr/bin/env python3
"""RAG AI - Local Retrieval-Augmented Generation

Index documents and query with AI-powered answers using ChromaDB + Ollama.
"""

import asyncio
import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from src.vectorstore import VectorStore
from src.llm import LLMClient
from src.rag import RAGPipeline


async def index_documents(paths):
    """Index documents into ChromaDB"""
    store = VectorStore()
    count = 0
    for path in paths:
        if os.path.isfile(path):
            with open(path, "r") as f:
                text = f.read()
            await store.add_document(path, text)
            count += 1
            print(f"Indexed: {path} ({len(text)} chars)")
        elif os.path.isdir(path):
            for fname in os.listdir(path):
                fpath = os.path.join(path, fname)
                if os.path.isfile(fpath):
                    with open(fpath, "r") as f:
                        text = f.read()
                    await store.add_document(fpath, text)
                    count += 1
                    print(f"Indexed: {fpath} ({len(text)} chars)")
    print(f"\nIndexed {count} document(s)")
    return count


async def query_document(query, top_k=3):
    """Query indexed documents and get AI answer"""
    store = VectorStore()
    rag = RAGPipeline()

    # Retrieve relevant docs
    results = await store.search(query, top_k=top_k)
    if not results:
        print("No documents found. Index some first:")
        print("  python main.py index docs/")
        return

    print("--- Retrieved Documents ---")
    for i, r in enumerate(results, 1):
        print(f"\n[{i}] {r['source']} (score: {r['score']:.3f})")
        print(f"    {r['text'][:200]}...")

    # Generate answer
    print("\n--- AI Answer ---")
    answer = await rag.answer(query, results)
    print(answer)


async def start_server():
    """Start HTTP API server"""
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel

    class QueryRequest(BaseModel):
        query: str
        top_k: int = 3

    app = FastAPI(title="RAG AI")
    store = VectorStore()

    @app.post("/query")
    async def query(req: QueryRequest):
        rag = RAGPipeline()
        results = await store.search(req.query, top_k=req.top_k)
        answer = await rag.answer(req.query, results)
        return {"query": req.query, "answer": answer, "documents": results}

    @app.get("/health")
    async def health():
        llm = LLMClient()
        return {
            "status": "ok",
            "ollama": "connected" if llm.check() else "disconnected",
            "model": os.getenv("OLLAMA_MODEL", "qwen2.5"),
        }

    @app.get("/stats")
    async def stats():
        count = await store.count()
        return {"document_count": count}

    import uvicorn
    port = int(os.getenv("PORT", "8080"))
    print(f"Server on http://localhost:{port}")
    print("  POST /query  — query documents")
    print("  GET  /health — health check")
    print("  GET  /stats  — document count")
    uvicorn.run(app, host="0.0.0.0", port=port)


async def main():
    parser = argparse.ArgumentParser(description="RAG AI")
    sub = parser.add_subparsers(dest="command")

    index_p = sub.add_parser("index", help="Index documents")
    index_p.add_argument("paths", nargs="+", help="Files or directories to index")

    query_p = sub.add_parser("query", help="Query documents")
    query_p.add_argument("query", help="Search query")
    query_p.add_argument("-k", "--top-k", type=int, default=3)

    sub.add_parser("server", help="Start HTTP API")

    args = parser.parse_args()

    if args.command == "index":
        await index_documents(args.paths)
    elif args.command == "query":
        await query_document(args.query, args.top_k)
    elif args.command == "server":
        await start_server()
    else:
        parser.print_help()


if __name__ == "__main__":
    asyncio.run(main())

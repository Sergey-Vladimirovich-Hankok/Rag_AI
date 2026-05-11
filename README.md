# RAG AI

Local Retrieval-Augmented Generation system using ChromaDB and Ollama. Index documents and query them with AI-powered answers.

## Features

- Document indexing with ChromaDB
- Local LLM inference via Ollama
- Simple CLI and HTTP API
- In-memory and persistent storage

## Quick Start

### 1. Install Ollama

```bash
curl -fsSL https://ollama.ai/install.sh | sh
ollama pull qwen2.5
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run

```bash
# Add documents
python main.py index docs/sample.txt

# Query
python main.py query "What is RAG?"
```

### 4. HTTP API

```bash
python main.py server

# Query via curl
curl -X POST http://localhost:8080/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is RAG?"}'
```

## Project Structure

```
main.py          — entry point
src/             — core modules
  vectorstore.py — ChromaDB wrapper
  llm.py         — Ollama client
  rag.py         — RAG pipeline
tests/           — unit tests
docs/            — sample documents
data/            — chromaDB persistence
```

## License

MIT - see LICENSE file

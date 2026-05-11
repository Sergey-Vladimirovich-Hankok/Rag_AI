import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5")
    OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    PORT = int(os.getenv("PORT", "8080"))
    CHROMA_PATH = os.getenv("CHROMA_PATH", "./data/chroma_db")


def get_config():
    return Config()

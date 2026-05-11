import httpx
import os
from .config import get_config


class LLMClient:
    """Ollama API client"""

    def __init__(self):
        self.config = get_config()
        self.host = self.config.OLLAMA_HOST
        self.model = self.config.OLLAMA_MODEL

    async def generate(self, prompt: str) -> str:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{self.host}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.3},
                },
            )
            resp.raise_for_status()
            return resp.json()["response"]

    def check(self) -> bool:
        try:
            with httpx.Client(timeout=5.0) as client:
                r = client.get(f"{self.host}/api/tags")
                r.raise_for_status()
                models = [m["name"] for m in r.json().get("models", [])]
                return self.model in models
        except Exception:
            return False

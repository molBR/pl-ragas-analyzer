"""Local embeddings for the RAG index and for Ragas metrics, served by Ollama.

Anthropic has no embeddings API, so embeddings stay local. bge-m3 is the
preferred model (multilingual — the corpus is Portuguese); nomic-embed-text is
the fallback when bge-m3 isn't pulled yet.
"""

import asyncio
import os
import typing as t

import httpx

from ragas.embeddings import BaseRagasEmbedding

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
PREFERRED = "bge-m3"
FALLBACK = "nomic-embed-text"


def pick_model() -> str:
    tags = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=10).json()["models"]
    names = [m["name"] for m in tags]
    if any(n.startswith(PREFERRED) for n in names):
        return PREFERRED
    return FALLBACK


class OllamaEmbedding(BaseRagasEmbedding):
    def __init__(self, model: str | None = None):
        self.model = model or pick_model()

    def embed_text(self, text: str, **kwargs: t.Any) -> list[float]:
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: list[str], **kwargs: t.Any) -> list[list[float]]:
        r = httpx.post(
            f"{OLLAMA_URL}/api/embed",
            json={"model": self.model, "input": texts},
            timeout=120,
        )
        r.raise_for_status()
        return r.json()["embeddings"]

    async def aembed_text(self, text: str, **kwargs: t.Any) -> list[float]:
        return await asyncio.to_thread(self.embed_text, text)

    async def aembed_texts(self, texts: list[str], **kwargs: t.Any) -> list[list[float]]:
        return await asyncio.to_thread(self.embed_texts, texts)

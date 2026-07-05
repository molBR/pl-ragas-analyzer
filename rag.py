"""Minimal RAG over recent Câmara dos Deputados bills.

Index: one embedding per bill (docs are short — no chunking), cosine retrieval
with numpy. Generation: Claude answers in Portuguese, grounded only on the
retrieved bills.

Usage:
  python rag.py build            # embed corpus -> data/index.npy
  python rag.py ask "pergunta"   # retrieve + answer
"""

import json
import os
import pathlib
import sys

import httpx
import numpy as np
from dotenv import load_dotenv

from ollama_embeddings import OLLAMA_URL, OllamaEmbedding

load_dotenv()

DATA = pathlib.Path(__file__).parent / "data"
# generator is switchable: LLM_PROVIDER=ollama LLM_MODEL=mistral runs fully local
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic")
GENERATOR_MODEL = os.getenv(
    "LLM_MODEL", "claude-opus-4-8" if LLM_PROVIDER == "anthropic" else "mistral"
)
TOP_K = 4

SYSTEM_PT = (
    "Você é um assistente que responde perguntas sobre projetos de lei (PLs) "
    "recentes da Câmara dos Deputados. Responda APENAS com base nos trechos de "
    "contexto fornecidos, em português. Sempre cite o número do PL relevante "
    "(ex.: PL 3455/2026). Se o contexto não contém a resposta, diga claramente "
    "que a informação não está disponível no contexto."
)


def load_corpus() -> list[dict]:
    return json.loads((DATA / "corpus.json").read_text())


def build_index() -> None:
    docs = load_corpus()
    emb = OllamaEmbedding()
    print(f"embedding {len(docs)} docs with {emb.model}...")
    vecs = []
    for i in range(0, len(docs), 16):
        vecs.extend(emb.embed_texts([d["text"] for d in docs[i : i + 16]]))
    mat = np.array(vecs, dtype=np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    np.save(DATA / "index.npy", mat)
    (DATA / "index_meta.json").write_text(json.dumps({"model": emb.model}))
    print(f"index built: {mat.shape}")


class Retriever:
    def __init__(self):
        self.docs = load_corpus()
        self.mat = np.load(DATA / "index.npy")
        meta = json.loads((DATA / "index_meta.json").read_text())
        self.emb = OllamaEmbedding(model=meta["model"])

    def retrieve(self, question: str, k: int = TOP_K, hybrid: bool = False) -> list[dict]:
        exact = []
        if hybrid:
            # bill numbers carry no semantic signal for the embedding model,
            # so "PL 3452/2026" style mentions get an exact-match lookup first
            import re

            mentioned = {f"PL {n}/{y}" for n, y in re.findall(r"PL\s*(\d+)/(\d{4})", question)}
            exact = [{**d, "score": 1.0} for d in self.docs if d["pl"] in mentioned]
        q = np.array(self.emb.embed_text(question), dtype=np.float32)
        q /= np.linalg.norm(q)
        scores = self.mat @ q
        top = np.argsort(-scores)
        exact_ids = {d["id"] for d in exact}
        vector_hits = [
            {**self.docs[i], "score": float(scores[i])}
            for i in top
            if self.docs[i]["id"] not in exact_ids
        ]
        return (exact + vector_hits)[:k]


def generate(question: str, contexts: list[str]) -> str:
    ctx = "\n\n---\n\n".join(contexts)
    user = f"Contexto:\n\n{ctx}\n\nPergunta: {question}"

    if LLM_PROVIDER == "ollama":
        r = httpx.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": GENERATOR_MODEL,
                "stream": False,
                "messages": [
                    {"role": "system", "content": SYSTEM_PT},
                    {"role": "user", "content": user},
                ],
            },
            timeout=300,
        )
        r.raise_for_status()
        return r.json()["message"]["content"]

    import anthropic

    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=GENERATOR_MODEL,
        max_tokens=1024,
        system=SYSTEM_PT,
        messages=[{"role": "user", "content": user}],
    )
    return "".join(b.text for b in msg.content if b.type == "text")


def answer(question: str, k: int = TOP_K) -> dict:
    r = Retriever()
    hits = r.retrieve(question, k)
    contexts = [h["text"] for h in hits]
    return {
        "question": question,
        "retrieved": hits,
        "contexts": contexts,
        "answer": generate(question, contexts),
    }


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "build":
        build_index()
    elif cmd == "ask":
        out = answer(sys.argv[2])
        for h in out["retrieved"]:
            print(f"  [{h['score']:.3f}] {h['pl']}")
        print("\n" + out["answer"])

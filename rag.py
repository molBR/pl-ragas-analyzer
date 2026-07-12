"""Minimal RAG over recent Câmara dos Deputados bills.

Read-only consumer of the synced store: retrieval and generation run against
whatever sync_corpus.py already loaded into the Chroma collection (one
embedding per bill, cosine space). Data loading/refresh is a separate
process — see sync_corpus.py.

Usage:
  python rag.py ask "pergunta"   # retrieve + answer
"""

import os
import pathlib
import re
import sys

import chromadb
import httpx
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


# Slang dictionary for query expansion: terms the embedding model doesn't map
# to their real meaning ("tigrinho" = gambling slang, but bge-m3 reads it as
# animal). Expansion applies to RETRIEVAL only — the generator and the Ragas
# judge always see the original question. Off by default so eval baselines
# don't silently change.
SLANG = [
    (
        re.compile(r"\btigrinh\w*\b", re.IGNORECASE),
        "tigrinho (jogo do tigrinho: apostas online, bets, cassino, jogos de azar)",
    ),
]


def expand_query(question: str) -> str:
    for pattern, expansion in SLANG:
        question = pattern.sub(expansion, question)
    return question


class Retriever:
    def __init__(self):
        client = chromadb.PersistentClient(path=str(DATA / "chroma"))
        try:
            self.col = client.get_collection("pls")
        except Exception as e:
            raise SystemExit(
                "no synced collection found — run `python sync_corpus.py` first"
            ) from e
        self.emb = OllamaEmbedding(model=self.col.metadata["embedding_model"])
        # full doc list comes from the store itself (not corpus.json), so the
        # runtime depends only on what was actually synced
        res = self.col.get(include=["documents", "metadatas"])
        self.docs = [
            {"id": int(i), "pl": m["pl"], "text": doc}
            for i, m, doc in zip(res["ids"], res["metadatas"], res["documents"])
        ]

    def retrieve(
        self, question: str, k: int = TOP_K, hybrid: bool = False, expand: bool = False
    ) -> list[dict]:
        exact = []
        if hybrid:
            # bill numbers carry no semantic signal for the embedding model,
            # so "PL 3452/2026" style mentions get an exact-match lookup first
            mentioned = {f"PL {n}/{y}" for n, y in re.findall(r"PL\s*(\d+)/(\d{4})", question)}
            exact = [{**d, "score": 1.0} for d in self.docs if d["pl"] in mentioned]
        q = self.emb.embed_text(expand_query(question) if expand else question)
        res = self.col.query(
            query_embeddings=[q],
            n_results=min(k + len(exact), self.col.count()),
            include=["documents", "metadatas", "distances"],
        )
        exact_ids = {str(d["id"]) for d in exact}
        vector_hits = [
            # chroma returns cosine distance; score = 1 - distance ≈ similarity
            {"id": int(i), "pl": m["pl"], "text": doc, "score": 1.0 - dist}
            for i, m, doc, dist in zip(
                res["ids"][0], res["metadatas"][0], res["documents"][0], res["distances"][0]
            )
            if i not in exact_ids
        ]
        return (exact + vector_hits)[:k]


def generate(
    question: str, contexts: list[str], provider: str | None = None, model: str | None = None
) -> str:
    # provider/model default to the env-configured generator, but callers (the
    # map server's mode selector) can override per request
    provider = provider or LLM_PROVIDER
    if model is None:
        if provider == LLM_PROVIDER:
            model = GENERATOR_MODEL
        else:
            model = "claude-opus-4-8" if provider == "anthropic" else "mistral"
    ctx = "\n\n---\n\n".join(contexts)
    user = f"Contexto:\n\n{ctx}\n\nPergunta: {question}"

    if provider == "ollama":
        r = httpx.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": model,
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
        model=model,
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
    cmd = sys.argv[1] if len(sys.argv) > 1 else "ask"
    if cmd == "build":
        raise SystemExit("index building moved to the sync process: python sync_corpus.py")
    if cmd == "ask":
        out = answer(sys.argv[2])
        for h in out["retrieved"]:
            print(f"  [{h['score']:.3f}] {h['pl']}")
        print("\n" + out["answer"])

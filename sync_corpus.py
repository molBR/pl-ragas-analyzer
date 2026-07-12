"""Sync ALL PLs of a year from the Câmara dos Deputados API into the RAG store.

Keeps data/corpus.json and the Chroma collection identical to the API and to
each other. Idempotent by design:
  - docs are rendered exactly like fetch_corpus.py (same text format, same ids);
  - only new or changed bills are (re-)embedded and upserted;
  - bills no longer returned by the API are removed from the collection;
  - embeddings always use the model recorded in the collection metadata.

  .venv/bin/python sync_corpus.py               # full-year sync (~30-40 min)
  .venv/bin/python sync_corpus.py --limit 20    # smoke test: upsert only,
                                                # no pruning, corpus.json untouched
"""

import argparse
import datetime
import json
import pathlib
import time

import chromadb
import httpx

from fetch_corpus import DELAY_S, get, render_doc
from ollama_embeddings import OllamaEmbedding

DATA = pathlib.Path(__file__).parent / "data"
EMBED_BATCH = 16


def fetch_year(year: int, limit: int | None = None) -> list[dict]:
    docs, seen = [], set()
    with httpx.Client() as client:
        listing, page = [], 1
        while True:
            batch = get(
                client,
                "/proposicoes",
                siglaTipo="PL",
                ano=year,
                ordem="ASC",
                ordenarPor="id",
                itens=100,
                pagina=page,
            )["dados"]
            if not batch:
                break
            listing.extend(b for b in batch if b["id"] not in seen)
            seen.update(b["id"] for b in batch)
            if limit and len(listing) >= limit:
                listing = listing[:limit]
                break
            page += 1
            time.sleep(DELAY_S)
        print(f"{len(listing)} PLs listed for {year}, fetching details...")
        for i, prop in enumerate(listing):
            detail = get(client, f"/proposicoes/{prop['id']}")["dados"]
            autores = get(client, f"/proposicoes/{prop['id']}/autores")["dados"]
            docs.append(render_doc(prop, detail, autores))
            time.sleep(DELAY_S)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(listing)}")
    return docs


def sync_collection(docs: list[dict], prune: bool) -> None:
    client = chromadb.PersistentClient(path=str(DATA / "chroma"))
    try:
        col = client.get_collection("pls")
        emb = OllamaEmbedding(model=col.metadata["embedding_model"])
    except Exception:
        emb = OllamaEmbedding()
        col = client.create_collection(
            "pls", metadata={"hnsw:space": "cosine", "embedding_model": emb.model}
        )
    existing = col.get(include=["documents"])
    current = dict(zip(existing["ids"], existing["documents"]))
    changed = [d for d in docs if current.get(str(d["id"])) != d["text"]]
    stale = sorted(set(current) - {str(d["id"]) for d in docs}) if prune else []
    print(
        f"collection has {len(current)} docs | new/changed: {len(changed)}"
        f" | stale: {len(stale)}"
    )

    for i in range(0, len(changed), EMBED_BATCH):
        batch = changed[i : i + EMBED_BATCH]
        col.upsert(
            ids=[str(d["id"]) for d in batch],
            embeddings=emb.embed_texts([d["text"] for d in batch]),
            documents=[d["text"] for d in batch],
            metadatas=[{"pl": d["pl"]} for d in batch],
        )
        done = min(i + EMBED_BATCH, len(changed))
        if done % 320 == 0 or done == len(changed):
            print(f"  embedded {done}/{len(changed)} with {emb.model}")

    if stale:
        col.delete(ids=stale)
        print(f"pruned {len(stale)} stale docs")
    print(f"collection now has {col.count()} docs")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=datetime.date.today().year)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: sync only N bills")
    args = ap.parse_args()

    docs = fetch_year(args.year, args.limit)
    if not docs:
        raise SystemExit("API returned no bills — refusing to touch the store")

    if args.limit:
        # partial fetch: upsert what we got, but don't prune or rewrite the
        # corpus — otherwise a smoke test would wipe the rest of the store
        sync_collection(docs, prune=False)
        print("(--limit run: corpus.json untouched, no pruning)")
        return

    (DATA / "corpus.json").write_text(json.dumps(docs, ensure_ascii=False, indent=1))
    print(f"wrote {len(docs)} docs to {DATA / 'corpus.json'}")
    sync_collection(docs, prune=True)


if __name__ == "__main__":
    main()

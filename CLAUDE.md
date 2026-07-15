# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

A study of **RAG evaluation with Ragas**, not of RAG itself. The pipeline is deliberately minimal (cosine retrieval over a local embedded Chroma collection) over ~100 recent bills (PLs) from the Brazilian Chamber of Deputies open-data API. The corpus is Portuguese and post-dates all model training cutoffs, so correct answers prove retrieval worked — that property is central to the experiments and must be preserved (don't swap in older data). Full write-up of concepts, experiment design, and results lives in STUDY.md; the README is user-facing (mostly Portuguese).

## Environment & prerequisites

- **Python 3.11** required (ragas doesn't support 3.14); venv at `.venv`, run everything via `.venv/bin/python`.
- **Ollama** must be running locally with `bge-m3` pulled (fallback: `nomic-embed-text`) — Anthropic has no embeddings API, so embeddings are always local.
- `ANTHROPIC_API_KEY` in `.env` (gitignored; template in `.env.example`).
- No tests, linter, or build system — these are standalone scripts.

## Commands

```sh
.venv/bin/pip install -r requirements.txt

# LOAD process (the only writer to data/chroma/)
.venv/bin/python sync_corpus.py         # fetch ALL PLs of the current year (~3,400) and sync corpus.json + Chroma (~30-40 min)
.venv/bin/python sync_corpus.py --limit 20   # smoke test: upsert-only, no pruning, corpus.json untouched

# RUN process (read-only against the synced store; no API fetch, no re-embedding)
.venv/bin/python rag.py ask "pergunta"  # interactive retrieval + answer
.venv/bin/python visualize_store.py     # interactive 2D map of the store -> results/store_map.html
.venv/bin/python visualize_store.py --serve  # same map at localhost:8765 + live question box (/ask embeds via Ollama)
#   the served map can also generate an answer via /answer; live Ragas scoring of it
#   (reference-free Faithfulness + AnswerRelevancy; honors LLM_/JUDGE_ env vars below)
#   only runs when RAGAS_EVAL=true — unset/false means answers come back unscored
#   (scores/judge null), generation itself is unaffected.
#   every question is logged to data/questions.json (gitignored); GET /history returns
#   them newest-first with selected PLs, answer and scores ("Histórico" button in the UI).
#   /answer takes "mode": "anthropic" | "ollama" | "browser" — browser mode means the
#   visitor's own GPU generated the answer (WebLLM/WebGPU in the page) and the server
#   only judges it with Ragas. Server-side generation (anthropic/ollama) only exists
#   when LLM_TOPTIER=true; default is browser-only (server never spends on generation)

# Evaluation (16 questions × 6 metrics; costs ~US$1-2 per run with the Claude judge)
.venv/bin/python run_eval.py --out baseline
.venv/bin/python run_eval.py --limit 2 --out smoke   # cheap smoke test

# Experiments — all via run_eval.py flags
.venv/bin/python run_eval.py --no-retrieval --out no_retrieval
.venv/bin/python run_eval.py --k 1 --out k1          # k-sweep: also --k 10
.venv/bin/python run_eval.py --noise 2 --out noise2  # inject N irrelevant docs
.venv/bin/python run_eval.py --hybrid --out hybrid   # exact PL-number match + vector
.venv/bin/python experiments/custom_metric.py        # needs results/baseline.csv to exist
```

Each eval run writes `results/<name>.csv` and prints per-metric means.

### Local (Ollama) generator/judge

Generator and judge are independently switchable via env vars (defaults: Anthropic, `claude-opus-4-8`):

```sh
LLM_PROVIDER=ollama LLM_MODEL=mistral ...        # generator
JUDGE_PROVIDER=ollama JUDGE_MODEL=mistral ...    # judge (experimental; uses Ollama's OpenAI-compatible endpoint)
```

**Sizing the Ollama judge on a small server** (the deployed map runs Ollama *inside*
an 8GB container): each `/answer` interleaves the embedding model and the judge 3× —
if both don't fit in RAM together, Ollama reload-thrashes on every evaluation and
judging takes minutes. A 7B judge (mistral, ~4.5GB) + `bge-m3` (~1.2GB) does NOT fit
beside the Python server; use a 3B judge and pin everything resident:
`JUDGE_MODEL=qwen2.5:3b EMBED_MODEL_PULL=bge-m3,qwen2.5:3b OLLAMA_KEEP_ALIVE=-1`
(~3.1GB resident, zero reloads; eval drops from minutes to ~15-30s). A 3B judge is
fine for the live demo; STUDY.md numbers keep whatever judge the eval actually ran with.

## Architecture

Two decoupled processes:

- **Load** — `sync_corpus.py` (imports `fetch_corpus.py` helpers) → Câmara API → `data/corpus.json` (JSON export) + `data/chroma/` (persistent Chroma collection `pls`, cosine space, gitignored). The sync is the *only* writer to the store.
- **Run** — `rag.py` / `run_eval.py` read **only** the Chroma collection (docs, metadata, embedding-model name all come from the store; `corpus.json` is not read at runtime). `run_eval.py` reads `data/eval_dataset.json` (16 hand-written PT questions with references), generates answers via `rag.Retriever`/`rag.generate`, then scores with 6 Ragas metrics → `results/*.csv`. A sync can run in the background while ask/eval keep working.

- **sync_corpus.py** — full-year incremental sync: pages through the Câmara API for every PL of the year, rewrites `data/corpus.json`, then reconciles the Chroma collection (upserts only new/changed bills by comparing stored document text, prunes ids gone from the API, reuses the collection's recorded embedding model). Re-running is cheap; only deltas get embedded. `--limit N` runs upsert-only (no prune, no corpus.json write) so smoke tests can't wipe the store.
- **ollama_embeddings.py** — `OllamaEmbedding`, a `BaseRagasEmbedding` subclass used both for the RAG index and by Ragas' AnswerRelevancy metric. Picks `bge-m3` if pulled, else falls back. The Chroma collection records its model in collection metadata (`embedding_model`), so retriever queries always use the same embedding model the index was built with.
- **rag.py** — read-only runtime; `Retriever` loads the full doc list from the collection at init (used for hybrid exact-match and as `run_eval.py`'s noise pool) and exits with a pointer to `sync_corpus.py` if no collection exists. One embedding per bill (docs are short, no chunking); `Retriever.retrieve(hybrid=True)` prepends exact `PL NNNN/AAAA` matches before cosine hits, because bill numbers carry no semantic signal for embeddings. `retrieve(expand=True)` runs the `SLANG` regex dictionary (`expand_query`) over the question before embedding — slang like "tigrinho" (gambling) that the embedding model misreads; retrieval-only, off by default so eval baselines don't shift.
- **run_eval.py** — single script drives baseline and all ablations via flags. Metrics use the ragas 0.4.3 **new-style API** (`ragas.metrics.collections`, class-based, typed `ascore(...)` per metric — each metric takes different kwargs, see `score_all`). Metric failures are caught per-sample and recorded as `None`/NA, not fatal.
- **experiments/custom_metric.py** — Ragas `DiscreteMetric` (`cita_pl`: does the answer cite the supporting PL number?), graded over an existing baseline CSV.

## Known gotchas (ragas 0.4.3 + claude-opus-4-8)

These are load-bearing; removing the workarounds breaks the eval:

- `llm_factory()` requires a `client=` instance (`anthropic.AsyncAnthropic()` for async metric paths, sync `Anthropic()` for `DiscreteMetric.score`).
- Ragas defaults `temperature`/`top_p` in `model_args`; Opus 4.7+ rejects both with a 400 — they are popped after `llm_factory` construction in `run_eval.py` and `experiments/custom_metric.py`.
- `langchain-community` must stay `<0.4` or `import ragas` fails.

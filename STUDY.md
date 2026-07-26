# Ragas Study — Evaluating a RAG pipeline over Brazilian Congress bills

## 1. What is Ragas and how it works

[Ragas](https://docs.ragas.io) is an evaluation framework for LLM applications — most famously for **RAG** (Retrieval-Augmented Generation) systems. Instead of eyeballing whether your chatbot's answers "look good", Ragas gives you numeric scores computed by an **LLM-as-judge**: a strong model reads the question, the retrieved context, the generated answer and (optionally) a reference answer, and grades specific properties of each.

### Core concepts

- **Sample** — one evaluation unit. A `SingleTurnSample` holds `user_input` (the question), `retrieved_contexts` (what your retriever returned), `response` (what your LLM answered) and optionally `reference` (a ground-truth answer). Multi-turn samples exist for agents/chatbots.
- **Dataset / Experiment** — a collection of samples; running metrics over it produces an experiment result you can compare across versions of your pipeline (change chunk size → re-run → did faithfulness improve?).
- **Metrics** — each metric isolates one failure mode of a RAG pipeline:
  - **Faithfulness** — is every claim in the answer supported by the retrieved context? (catches hallucination *given* good retrieval)
  - **Answer/Response Relevancy** — does the answer actually address the question? (uses embeddings: generates questions the answer could be answering and compares them to the real one)
  - **Context Precision** — of the chunks retrieved, how many were actually useful? (retriever returning junk)
  - **Context Recall** — did the retriever fetch everything needed to produce the reference answer? (retriever missing things)
  - **Factual Correctness** — claim-by-claim comparison between answer and reference (end-to-end quality)
  - **Noise Sensitivity** — how much does the system degrade when irrelevant context is mixed in?
  - Plus agent metrics (tool-call accuracy, topic adherence), NLP metrics (BLEU/ROUGE), and **custom metrics** (rubric or criteria based, e.g. `DiscreteMetric` with your own prompt).
- **Judge LLM & embeddings** — metrics are powered by a model you plug in via `llm_factory(model, provider=...)` (OpenAI, Anthropic, Google, Ollama…) and an embeddings backend. The judge's quality bounds the evaluation's reliability.
- **Test data generation** — Ragas can also *synthesize* an evaluation dataset from your documents, useful when you have no labeled data.

The key mental model: **retrieval metrics** (context precision/recall) tell you if the *search* is broken; **generation metrics** (faithfulness, relevancy) tell you if the *LLM* is misusing what it got. Separating the two is the entire point — "the answer is bad" is not actionable; "recall is 0.9 but faithfulness is 0.4" is.

## 2. Data source: Câmara dos Deputados open-data API

**Choice:** the Brazilian Chamber of Deputies open-data API (`https://dadosabertos.camara.leg.br/api/v2`) — recent bills (PLs) from 2026: ementa (summary), author, current status.

**Why it's cool:**

1. **Retrieval is provably necessary.** The corpus is bills filed in mid-2026 — *after any model's training cutoff*. The model cannot answer from memory; if the answer is right, retrieval did its job. This makes the "no-retrieval ablation" experiment meaningful instead of ambiguous.
2. **Portuguese.** Almost all RAG-evaluation content online is English. Evaluating PT-BR text with an English-prompted judge is an under-explored, genuinely interesting angle.
3. **Verifiable ground truth.** Each bill has objective facts (number, author, status, date) — reference answers are unambiguous, so metric behavior is easy to interpret.
4. **Free, no API key, well-documented REST.**

## 3. The pipeline under test

A deliberately minimal RAG (the study is about *evaluation*, not about vector DBs):

- **Corpus**: PLs from 2026, one short document per bill, synced incrementally from the Câmara API (`sync_corpus.py`; the eval runs below used the initial 100-bill snapshot, the sync now covers the full year)
- **Embeddings**: local via Ollama — `bge-m3` (multilingual) — for both the index and Ragas' relevancy metric (`ollama_embeddings.py`)
- **Retrieval**: cosine similarity over normalized embeddings, numpy, top-k=4 (`rag.py`)
- **Generator**: Claude (`claude-opus-4-8`), system-prompted to answer in Portuguese, only from context, always citing the PL number — switchable to a local Ollama model via `LLM_PROVIDER=ollama`
- **Judge**: Claude (`claude-opus-4-8`) via `ragas.llms.llm_factory(provider="anthropic")` — switchable via `JUDGE_PROVIDER=ollama`
- **Eval set**: 16 hand-written PT questions with references, including 4 deliberately tricky/unanswerable ones

Stack note: ragas 0.4.3 (new-style `ragas.metrics.collections` API — each metric is a class taking `llm=`/`embeddings=` and exposing typed `ascore(...)`).

## 4. Experiments

| # | Experiment | Question it answers |
|---|---|---|
| 1 | **Baseline** (k=4) | Reference scores for the pipeline |
| 2 | **No-retrieval ablation** | Does faithfulness/correctness crater without context? (it should — post-cutoff corpus) |
| 3 | **k-sweep** (k=1 / 4 / 10) | Context precision vs recall tradeoff as retrieval widens |
| 4 | **Noise injection** (2 irrelevant docs shuffled in) | Does NoiseSensitivity catch it? Does the generator stay grounded? |
| 5 | **Hybrid retrieval** (exact PL-number match + vector) | Does fixing the ID-lookup failure show up in the metrics? |
| 6 | **Custom metric** | `DiscreteMetric`: "does the answer cite the PL number?" — domain-specific check the built-ins don't cover |
| 7 | **Judge comparison** (stretch) | How much does a local mistral judge agree with Claude? |

## 5. Results

Judge: `claude-opus-4-8`. n=16 questions per run. Metric means:

| run | faithfulness | answer_relevancy | context_precision | context_recall | factual_correctness | noise_sensitivity |
|---|---|---|---|---|---|---|
| **baseline** (k=4) | **0.972** | 0.564 | 0.644 | **0.875** | **0.614** | 0.287 |
| **no_retrieval** | 0.559 | 0.000 | 0.000 | 0.188 | 0.104 | 0.041 |
| **k=1** | 0.933 | 0.329 | 0.333 | 0.333 | 0.250 | 0.000 |
| k=10 / noise / hybrid / custom | *pending — API credits ran out mid-suite* | | | | | |

### Reading the table

- **The ablation proves RAG is doing the work.** Without retrieval, factual correctness collapses from 0.61 to **0.10** and answer relevancy to **0.00** — the model cannot answer questions about July/2026 bills from parametric memory. This is only interpretable because the corpus post-dates the training cutoff.
- **k=1 starves the pipeline.** Recall drops 0.875 → 0.33: one chunk isn't enough when questions touch details spread across a bill's fields. Generation stays faithful (0.93) — it honestly says "not in context" — but end-to-end correctness falls to 0.25. Retrieval breadth, not generation, is the bottleneck at k=1.
- **Faithfulness ≈ 0.97 at baseline**: Claude essentially does not hallucinate when properly grounded and instructed to refuse.
- **Metric triangulation in action** — the question "O que propõe o PL 3452/2026?" scored `context_recall=0.0` with high faithfulness: retrieval failed (a bare bill number has no semantic content for the embedding model), generation behaved. The twin question about PL 3455/2026 (same shape, retrieval succeeded) scored recall=1.0. That contrast is exactly the actionable signal Ragas exists to produce — and it motivated the `--hybrid` retriever (exact `PL NNNN/AAAA` match before cosine), already verified to fix the retrieval manually.

## 6. Findings & limitations

**Findings**

1. **"The answer is bad" is not actionable; "recall 0, faithfulness 1" is.** The per-metric split localized every failure we engineered (ablation, k=1, ID-lookup) to the correct component.
2. **A post-cutoff corpus is the cleanest way to evaluate RAG.** With pre-cutoff data you can't distinguish retrieval from memory.
3. **Embedding retrieval fails on identifiers.** Bill numbers, ticket IDs, SKUs — anything without semantic content needs lexical/exact matching alongside vectors (hybrid retrieval).
4. **Answer relevancy reads low (~0.56) even on good answers** — it embeds hypothetical questions and compares them to the real one; honest "não está no contexto" answers and cross-lingual (PT) content depress it. Treat its absolute value with care; use it comparatively.
5. **Integration gotchas (ragas 0.4.3 + Claude Opus 4.8):** `llm_factory` now requires `client=`; ragas silently sends `temperature`/`top_p`, which Opus 4.7+ rejects with a 400 (strip them from `model_args`); `langchain-community` must be `<0.4` or `import ragas` breaks.
6. **Local LLM support (Ollama)** works for both generator and judge (`LLM_PROVIDER` / `JUDGE_PROVIDER` env vars). First qualitative delta observed: mistral-7B answers correctly but skips the required PL-number citation — which the custom `cita_pl` metric is designed to catch.

**Limitations**

- n=16 hand-written questions — directional, not statistically robust.
- Judge and generator are the same model family (Claude judging Claude) — a known bias; the judge-comparison experiment (Claude vs local mistral judge) is the designed control.
- `noise_sensitivity` at baseline reflects only naturally-retrieved noise; the dedicated injection run is pending.
- Remaining runs (k=10, noise injection, hybrid re-eval, custom metric, judge comparison) blocked on API credits mid-suite; scripts are ready to resume.

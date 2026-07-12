"""Run the Ragas evaluation over the eval dataset.

One script drives the baseline and the experiments via flags:
  python run_eval.py                       # baseline (k=4)
  python run_eval.py --k 1 --out k1        # retrieval ablation
  python run_eval.py --k 10 --out k10
  python run_eval.py --no-retrieval --out no_retrieval
  python run_eval.py --noise 2 --out noise2   # inject 2 random irrelevant docs

Judge: Claude via ragas llm_factory (needs ANTHROPIC_API_KEY in .env).
"""

import argparse
import asyncio
import csv
import json
import os
import pathlib
import random

from dotenv import load_dotenv

load_dotenv()

from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextRecall,
    Faithfulness,
    FactualCorrectness,
    NoiseSensitivity,
)

from ollama_embeddings import OllamaEmbedding
from rag import Retriever, generate

DATA = pathlib.Path(__file__).parent / "data"
RESULTS = pathlib.Path(__file__).parent / "results"
# judge is switchable too: JUDGE_PROVIDER=ollama JUDGE_MODEL=mistral (experimental —
# small local models are weaker judges and may fail instructor's structured outputs)
JUDGE_PROVIDER = os.getenv("JUDGE_PROVIDER", "anthropic")
JUDGE_MODEL = os.getenv(
    "JUDGE_MODEL", "claude-opus-4-8" if JUDGE_PROVIDER == "anthropic" else "mistral"
)
CONCURRENCY = 4


def make_judge():
    if JUDGE_PROVIDER == "ollama":
        from openai import AsyncOpenAI

        from ollama_embeddings import OLLAMA_URL

        client = AsyncOpenAI(base_url=f"{OLLAMA_URL}/v1", api_key="ollama")
        return llm_factory(JUDGE_MODEL, provider="openai", client=client, max_tokens=4096)

    import anthropic

    llm = llm_factory(
        JUDGE_MODEL, provider="anthropic", client=anthropic.AsyncAnthropic(), max_tokens=4096
    )
    for k in ("temperature", "top_p"):
        llm.model_args.pop(k, None)  # rejected with 400 by claude-opus-4-8
    return llm


def build_samples(
    k: int, no_retrieval: bool, noise: int, hybrid: bool = False, limit: int | None = None
) -> list[dict]:
    dataset = json.loads((DATA / "eval_dataset.json").read_text())
    if limit:
        dataset = dataset[:limit]
    retriever = Retriever()
    rng = random.Random(42)
    samples = []
    for row in dataset:
        q, reference = row["question"], row["reference"]
        if no_retrieval:
            contexts = []
            prompt_ctx = ["(sem contexto — responda do seu conhecimento)"]
        else:
            hits = retriever.retrieve(q, k, hybrid=hybrid)
            contexts = [h["text"] for h in hits]
            if noise:
                hit_ids = {h["id"] for h in hits}
                pool = [d for d in retriever.docs if d["id"] not in hit_ids]
                contexts = contexts + [d["text"] for d in rng.sample(pool, noise)]
                rng.shuffle(contexts)
            prompt_ctx = contexts
        print(f"  generating: {q[:60]}...")
        answer = generate(q, prompt_ctx)
        samples.append(
            {
                "user_input": q,
                "response": answer,
                "reference": reference,
                "retrieved_contexts": contexts if contexts else ["(vazio)"],
            }
        )
    return samples


async def score_all(samples: list[dict]) -> list[dict]:
    llm = make_judge()
    emb = OllamaEmbedding()
    metrics = {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=emb),
        "context_precision": ContextPrecisionWithReference(llm=llm),
        "context_recall": ContextRecall(llm=llm),
        "factual_correctness": FactualCorrectness(llm=llm),
        "noise_sensitivity": NoiseSensitivity(llm=llm),
    }
    sem = asyncio.Semaphore(CONCURRENCY)

    async def one(name: str, metric, s: dict) -> tuple[str, float | None]:
        async with sem:
            try:
                if name == "faithfulness":
                    r = await metric.ascore(
                        user_input=s["user_input"],
                        response=s["response"],
                        retrieved_contexts=s["retrieved_contexts"],
                    )
                elif name == "answer_relevancy":
                    r = await metric.ascore(
                        user_input=s["user_input"], response=s["response"]
                    )
                elif name == "context_precision":
                    r = await metric.ascore(
                        user_input=s["user_input"],
                        reference=s["reference"],
                        retrieved_contexts=s["retrieved_contexts"],
                    )
                elif name == "context_recall":
                    r = await metric.ascore(
                        user_input=s["user_input"],
                        retrieved_contexts=s["retrieved_contexts"],
                        reference=s["reference"],
                    )
                elif name == "factual_correctness":
                    r = await metric.ascore(
                        response=s["response"], reference=s["reference"]
                    )
                else:  # noise_sensitivity
                    r = await metric.ascore(
                        user_input=s["user_input"],
                        response=s["response"],
                        reference=s["reference"],
                        retrieved_contexts=s["retrieved_contexts"],
                    )
                return name, float(r.value)
            except Exception as e:
                print(f"  !! {name} failed: {type(e).__name__}: {e}")
                return name, None

    rows = []
    for i, s in enumerate(samples):
        scores = dict(
            await asyncio.gather(*(one(n, m, s) for n, m in metrics.items()))
        )
        print(f"[{i + 1}/{len(samples)}] {s['user_input'][:50]}... -> "
              + " ".join(f"{k}={v:.2f}" if v is not None else f"{k}=NA"
                         for k, v in scores.items()))
        rows.append({"question": s["user_input"], "response": s["response"], **scores})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--no-retrieval", action="store_true")
    ap.add_argument("--noise", type=int, default=0)
    ap.add_argument("--hybrid", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="baseline")
    args = ap.parse_args()

    samples = build_samples(args.k, args.no_retrieval, args.noise, args.hybrid, args.limit)
    rows = asyncio.run(score_all(samples))

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{args.out}.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    metric_names = [k for k in rows[0] if k not in ("question", "response")]
    print(f"\n=== {args.out} (n={len(rows)}) ===")
    for name in metric_names:
        vals = [r[name] for r in rows if r[name] is not None]
        mean = sum(vals) / len(vals) if vals else float("nan")
        print(f"{name:22s} mean={mean:.3f}  (n={len(vals)})")
    print(f"saved {out}")


if __name__ == "__main__":
    main()

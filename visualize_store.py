"""Generate an interactive 2D map of the Chroma vector store.

Read-only against the synced store (like rag.py): PCA-projects every bill
embedding to 2D, groups them with k-means, labels each cluster with its most
distinctive ementa words, and writes a self-contained HTML page with hover,
click-to-pin, search and a cluster legend. Re-run after a sync to refresh.

  .venv/bin/python visualize_store.py          # -> results/store_map.html
  .venv/bin/python visualize_store.py --serve  # + live "ask" box: embeds a
                                               # question via Ollama and shows
                                               # where it lands on the map
"""

import argparse
import http.server
import json
import os
import pathlib
import re
from collections import Counter

import chromadb
import numpy as np

DATA = pathlib.Path(__file__).parent / "data"
OUT = pathlib.Path(__file__).parent / "results" / "store_map.html"
# hard cap on POST bodies (/ask, /answer): questions and browser-generated
# answers are small; anything bigger is abuse of a public endpoint
MAX_BODY_BYTES = 64 * 1024

STOPWORDS = set(
    """a o e de da do das dos em no na nos nas para por com sobre que ao à às aos
    um uma uns umas se sua seu suas seus como não mais entre outras outros esta
    este são ser sem lei leis altera alteram dispõe dispor dispõem institui
    criação cria acrescenta estabelece determina torna inclui modifica revoga
    fins forma demais providências dá federal nacional nº art arts artigo
    setembro outubro novembro dezembro janeiro fevereiro março abril maio junho
    julho agosto código decreto medida âmbito partir bem qualquer toda todo
    todas todos quando caso casos meio fim regras normas diretrizes""".split()
)


def load_store():
    col = chromadb.PersistentClient(path=str(DATA / "chroma")).get_collection("pls")
    res = col.get(include=["embeddings", "documents", "metadatas"])
    return col, res


def pca_2d(X: np.ndarray) -> tuple[np.ndarray, dict]:
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    mean = Xn.mean(axis=0)
    _, _, Vt = np.linalg.svd(Xn - mean, full_matrices=False)
    raw = (Xn - mean) @ Vt[:2].T
    lo, hi = raw.min(axis=0), raw.max(axis=0)
    # projection params let a query embedding be dropped onto the same map
    proj = {"mean": mean, "comps": Vt[:2], "lo": lo, "hi": hi}
    return (raw - lo) / (hi - lo), proj


def project_query(q: np.ndarray, proj: dict) -> tuple[float, float]:
    qn = q / np.linalg.norm(q)
    xy = (qn - proj["mean"]) @ proj["comps"].T
    xy = (xy - proj["lo"]) / (proj["hi"] - proj["lo"])
    return float(xy[0]), float(xy[1])


def kmeans(X: np.ndarray, k: int, iters: int = 60, seed: int = 42) -> np.ndarray:
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    centers = X[rng.choice(len(X), k, replace=False)]
    labels = np.zeros(len(X), dtype=int)
    for _ in range(iters):
        labels = np.argmax(X @ centers.T, axis=1)  # cosine assignment
        for c in range(k):
            members = X[labels == c]
            if len(members):
                centers[c] = members.mean(axis=0)
                centers[c] /= np.linalg.norm(centers[c])
    return labels


def parse_doc(text: str) -> dict:
    fields = {"ementa": "", "autor": "", "data": "", "situacao": ""}
    for line in text.splitlines():
        if "—" in line and not fields["ementa"]:
            fields["ementa"] = line.split("—", 1)[1].strip()
        elif line.startswith("Autor:"):
            fields["autor"] = line.split(":", 1)[1].strip()
        elif line.startswith("Data de apresentação:"):
            fields["data"] = line.split(":", 1)[1].strip()
        elif line.startswith("Situação atual:"):
            fields["situacao"] = line.split(":", 1)[1].strip()
    return fields


def cluster_labels(ementas: list[str], labels: np.ndarray, k: int) -> list[str]:
    def words(s: str) -> list[str]:
        return [w for w in re.findall(r"[a-záàâãéêíóôõúüç]{4,}", s.lower()) if w not in STOPWORDS]

    global_counts = Counter(w for e in ementas for w in set(words(e)))
    names = []
    for c in range(k):
        counts = Counter(
            w for e, l in zip(ementas, labels) if l == c for w in set(words(e))
        )
        scored = sorted(
            counts.items(),
            key=lambda kv: kv[1] * (kv[1] / global_counts[kv[0]]),
            reverse=True,
        )
        names.append(" · ".join(w for w, _ in scored[:3]) or f"grupo {c + 1}")
    return names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", action="store_true", help="serve the map with a live /ask endpoint")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="localhost", help="bind address (0.0.0.0 inside Docker)")
    args = ap.parse_args()

    col, res = load_store()
    X = np.array(res["embeddings"], dtype=np.float32)
    n = len(X)
    print(f"{n} docs, {X.shape[1]} dims, model {col.metadata['embedding_model']}")

    coords, proj = pca_2d(X)
    k = 6 if n < 400 else 8
    labels = kmeans(X, k)

    docs = [parse_doc(d) for d in res["documents"]]
    names = cluster_labels([d["ementa"] for d in docs], labels, k)

    # 12 nearest neighbours per doc, by cosine in the FULL embedding space
    # (not the 2D projection — the map distorts local neighbourhoods)
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    sims = Xn @ Xn.T
    order = np.argsort(-sims, axis=1)[:, 1:13]

    points = [
        {
            "x": round(float(coords[i, 0]), 4),
            "y": round(float(coords[i, 1]), 4),
            "c": int(labels[i]),
            "pl": res["metadatas"][i]["pl"],
            **docs[i],
            "nb": [[int(j), round(float(sims[i, j]), 3)] for j in order[i]],
        }
        for i in range(n)
    ]
    dates = sorted(d["data"] for d in docs if d["data"])
    payload = {
        "points": points,
        "clusters": names,
        "model": col.metadata["embedding_model"],
        "dims": int(X.shape[1]),
        "dateRange": [dates[0], dates[-1]] if dates else ["", ""],
    }

    template = (pathlib.Path(__file__).parent / "store_map_template.html").read_text()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(template.replace("/*__DATA__*/", json.dumps(payload, ensure_ascii=False)))
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB) — abra no navegador")

    if args.serve:
        serve(
            args.port,
            X,
            proj,
            col.metadata["embedding_model"],
            res["documents"],
            [m["pl"] for m in res["metadatas"]],
            args.host,
        )


def serve(
    port: int,
    X: np.ndarray,
    proj: dict,
    model: str,
    texts: list[str],
    pls: list[str],
    host: str = "localhost",
) -> None:
    import asyncio
    import datetime
    import threading

    from ollama_embeddings import OllamaEmbedding

    emb = OllamaEmbedding(model=model)  # same model the index was built with
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    html = OUT.read_bytes()
    _judge = []  # lazily built, reused across requests

    # LLM_TOPTIER=true frees the server-side generation modes (anthropic/ollama).
    # Default is browser-only: the visitor's GPU generates — zero generation cost
    # on the server; whether the server also judges is gated by RAGAS_EVAL below.
    toptier = os.getenv("LLM_TOPTIER", "").strip().lower() == "true"
    allowed_modes = ("anthropic", "ollama", "browser") if toptier else ("browser",)
    # RAGAS_EVAL=true enables live Ragas judging on /answer. Unset/anything else
    # means false: answers are still generated (browser or local Ollama), but the
    # server never runs the judge — scores come back null.
    ragas_eval = os.getenv("RAGAS_EVAL", "").strip().lower() == "true"
    # last-resort rescue: a device whose GPU can't run ANY of the browser models
    # (every model in the chain failed) may ask the server's local Ollama to
    # generate. Costs CPU, never API credits. Set OLLAMA_FALLBACK=false to refuse.
    ollama_fallback = os.getenv("OLLAMA_FALLBACK", "true").strip().lower() != "false"

    # question log: one JSON record per question, enriched in place when the
    # answer/eval arrives (data/questions.json, newest served first by /history)
    log_path = DATA / "questions.json"
    log_lock = threading.Lock()

    def _read_log() -> list[dict]:
        return json.loads(log_path.read_text()) if log_path.exists() else []

    def log_question(rec: dict) -> str:
        with log_lock:
            log = _read_log()
            rec["id"] = f"q{len(log) + 1:05d}"
            rec["ts"] = datetime.datetime.now().isoformat(timespec="seconds")
            log.append(rec)
            log_path.write_text(json.dumps(log, ensure_ascii=False, indent=1))
        return rec["id"]

    def log_update(rec_id: str, fields: dict) -> None:
        with log_lock:
            log = _read_log()
            for rec in log:
                if rec.get("id") == rec_id:
                    rec.update(fields)
                    break
            log_path.write_text(json.dumps(log, ensure_ascii=False, indent=1))

    def get_judge():
        if not _judge:
            from run_eval import make_judge

            _judge.append(make_judge())
        return _judge[0]

    def top_k(question: str, k: int = 12):
        q = np.array(emb.embed_text(question), dtype=np.float32)
        sims = Xn @ (q / np.linalg.norm(q))
        top = np.argsort(-sims)[:k]
        return q, [(int(i), float(sims[i])) for i in top]

    async def score(question: str, answer: str, contexts: list[str]) -> dict:
        # reference-free metrics only: ad-hoc questions have no ground truth
        from ragas.metrics.collections import AnswerRelevancy, Faithfulness

        llm = get_judge()
        out = {}
        try:
            r = await Faithfulness(llm=llm).ascore(
                user_input=question, response=answer, retrieved_contexts=contexts
            )
            out["faithfulness"] = round(float(r.value), 3)
        except Exception as e:
            print(f"  !! faithfulness: {type(e).__name__}: {e}")
            out["faithfulness"] = None
        try:
            r = await AnswerRelevancy(llm=llm, embeddings=emb).ascore(
                user_input=question, response=answer
            )
            out["answer_relevancy"] = round(float(r.value), 3)
        except Exception as e:
            print(f"  !! answer_relevancy: {type(e).__name__}: {e}")
            out["answer_relevancy"] = None
        return out

    class Handler(http.server.BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json")

        def do_GET(self):
            path = self.path.split("?", 1)[0]  # query string is not part of the route
            if path in ("/", "/index.html"):
                self._send(200, html, "text/html; charset=utf-8")
            elif path == "/ping":
                self._json(
                    200,
                    {
                        "ok": True,
                        "toptier": toptier,
                        "fallback": ollama_fallback,
                        "ragas": ragas_eval,
                    },
                )
            elif path == "/test":
                # isolated WebLLM repro harness (main thread vs worker, pinned vs
                # latest) — the map page is too tangled to bisect a GPU failure in
                test = pathlib.Path(__file__).parent / "test_webllm.html"
                self._send(200, test.read_bytes(), "text/html; charset=utf-8")
            elif path == "/history":
                with log_lock:
                    log = _read_log()
                log.sort(key=lambda r: r.get("ts", ""), reverse=True)
                self._json(200, {"questions": log})
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            if length > MAX_BODY_BYTES:
                self._json(413, {"error": "corpo da requisição grande demais"})
                return
            try:
                payload = json.loads(self.rfile.read(length)) if length else {}
                if not isinstance(payload, dict):
                    raise ValueError("payload must be a JSON object")
            except (ValueError, UnicodeDecodeError):
                self._json(400, {"error": "JSON inválido"})
                return
            question = str(payload.get("question", "")).strip()
            if not question:
                self._json(400, {"error": "pergunta vazia"})
                return

            # slang dictionary (rag.expand_query) toggled per request from the UI;
            # expansion affects retrieval only — generation/judging keep the original
            from rag import expand_query

            q_text = expand_query(question) if payload.get("dict") else question
            expanded = q_text if q_text != question else None

            if self.path == "/ask":
                from rag import TOP_K

                q, top = top_k(q_text)
                x, y = project_query(q, proj)
                rec_id = log_question(
                    {
                        "question": question,
                        "dict": bool(payload.get("dict")),
                        "expanded": expanded,
                        "pls": [
                            {"pl": pls[i], "score": round(s, 3)} for i, s in top[:TOP_K]
                        ],
                        "answer": None,
                        "scores": None,
                    }
                )
                self._json(
                    200,
                    {
                        "x": x,
                        "y": y,
                        "top": [[i, round(s, 3)] for i, s in top],
                        "expanded": expanded,
                        "id": rec_id,
                    },
                )

            elif self.path == "/answer":
                try:
                    from rag import TOP_K, generate

                    _, top = top_k(q_text)
                    contexts = [texts[i] for i, _ in top[:TOP_K]]
                    # closed list: "mode" is logged and rendered in the history UI,
                    # so a free-form string would be stored XSS; and server-side
                    # generation only exists when LLM_TOPTIER=true (except the
                    # ollama-fallback rescue, see below)
                    mode = payload.get("mode") or "browser"
                    if mode not in ("anthropic", "ollama", "ollama-fallback", "browser"):
                        self._json(400, {"error": "mode inválido"})
                        return
                    if mode == "ollama-fallback":
                        # the page reached this only after every browser model failed
                        if not ollama_fallback:
                            self._json(403, {"error": "fallback no servidor desabilitado"})
                            return
                    elif mode not in allowed_modes:
                        self._json(
                            403,
                            {"error": "servidor em modo browser-only (defina LLM_TOPTIER=true "
                                      "para liberar geração no servidor)"},
                        )
                        return
                    if mode == "browser":
                        # the visitor's GPU generated the answer (WebLLM/WebGPU);
                        # the server only runs the Ragas judge over it
                        answer = str(payload.get("answer", "")).strip()
                        if not answer:
                            self._json(400, {"error": "modo browser requer 'answer'"})
                            return
                    else:
                        provider = "ollama" if mode == "ollama-fallback" else mode
                        extra = " + avaliando" if ragas_eval else ""
                        print(f"gerando ({mode}){extra}: {question[:60]}...")
                        answer = generate(question, contexts, provider=provider)
                    if ragas_eval:
                        from run_eval import JUDGE_MODEL

                        scores = asyncio.run(score(question, answer, contexts))
                        judge = JUDGE_MODEL
                    else:
                        scores = judge = None
                    result = {
                        "answer": answer,
                        "scores": scores,
                        "judge": judge,
                        "mode": mode,
                    }
                    if payload.get("id"):  # enrich the /ask record for this question
                        log_update(payload["id"], result)
                    else:  # standalone /answer call (e.g. curl): log a full record
                        log_question(
                            {
                                "question": question,
                                "dict": bool(payload.get("dict")),
                                "expanded": expanded,
                                "pls": [
                                    {"pl": pls[i], "score": round(s, 3)}
                                    for i, s in top[:TOP_K]
                                ],
                                **result,
                            }
                        )
                    self._json(200, result)
                except Exception as e:
                    print(f"  !! /answer: {type(e).__name__}: {e}")
                    self._json(500, {"error": f"{type(e).__name__}: {e}"})

            else:
                self._send(404, b"not found", "text/plain")

        def log_message(self, fmt, *args):  # keep the terminal quiet
            pass

    print(f"servindo em http://{'localhost' if host in ('localhost', '0.0.0.0') else host}:{port}  (Ctrl-C para parar)")
    http.server.ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    main()

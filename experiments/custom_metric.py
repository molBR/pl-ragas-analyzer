"""Custom Ragas metric: does the answer cite the PL number that supports it?

Domain-specific check the built-in metrics don't cover. Reads the baseline
run's responses (results/baseline.csv) and grades each with a DiscreteMetric.

  .venv/bin/python experiments/custom_metric.py
"""

import csv
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

from ragas.llms import llm_factory
from ragas.metrics import DiscreteMetric

RESULTS = pathlib.Path(__file__).parent.parent / "results"
JUDGE_MODEL = "claude-opus-4-8"

PROMPT = (
    "Você avalia respostas de um assistente sobre projetos de lei brasileiros.\n"
    "Pergunta: {question}\n"
    "Resposta: {response}\n\n"
    "A resposta cita explicitamente o número do projeto de lei no formato "
    "'PL NNNN/AAAA' como fonte da informação afirmada? Responda 'sim' apenas "
    "se um número de PL aparece na resposta E está ligado à informação dada. "
    "Se a resposta apenas diz que a informação não está no contexto, sem "
    "precisar citar PL, responda 'na'."
)


def main() -> None:
    rows = list(csv.DictReader((RESULTS / "baseline.csv").open()))
    import anthropic

    llm = llm_factory(
        JUDGE_MODEL, provider="anthropic", client=anthropic.Anthropic(), max_tokens=4096
    )
    for k in ("temperature", "top_p"):
        llm.model_args.pop(k, None)  # rejected with 400 by claude-opus-4-8
    metric = DiscreteMetric(
        name="cita_pl", allowed_values=["sim", "nao", "na"], prompt=PROMPT
    )

    out = []
    for r in rows:
        res = metric.score(llm=llm, question=r["question"], response=r["response"])
        out.append({"question": r["question"], "cita_pl": res.value})
        print(f"  {res.value:>3s}  {r['question'][:60]}")

    with (RESULTS / "custom_metric.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["question", "cita_pl"])
        w.writeheader()
        w.writerows(out)

    n = len(out)
    sim = sum(1 for o in out if o["cita_pl"] == "sim")
    na = sum(1 for o in out if o["cita_pl"] == "na")
    print(f"\ncita_pl: sim={sim}/{n}  na={na}/{n}  nao={n - sim - na}/{n}")


if __name__ == "__main__":
    main()

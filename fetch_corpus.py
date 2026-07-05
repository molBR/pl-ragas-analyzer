"""Fetch recent bills (PLs) from the Camara dos Deputados open-data API into data/corpus.json.

Each corpus document is one bill: ementa + author + status, rendered as a small
Portuguese text block that the RAG pipeline indexes as a single chunk.
"""

import json
import pathlib
import time

import httpx

BASE = "https://dadosabertos.camara.leg.br/api/v2"
HEADERS = {"Accept": "application/json"}
N_DOCS = 100
DELAY_S = 0.15

OUT = pathlib.Path(__file__).parent / "data" / "corpus.json"


def get(client: httpx.Client, path: str, **params) -> dict:
    r = client.get(f"{BASE}{path}", params=params, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return r.json()


def render_doc(prop: dict, detail: dict, autores: list[dict]) -> dict:
    status = detail.get("statusProposicao") or {}
    autor = autores[0] if autores else {}
    lines = [
        f"PL {prop['numero']}/{prop['ano']} — {prop['ementa']}",
        f"Autor: {autor.get('nome', 'desconhecido')}",
        f"Data de apresentação: {prop.get('dataApresentacao', '')[:10]}",
        f"Situação atual: {status.get('descricaoSituacao') or 'n/d'}"
        f" (órgão: {status.get('siglaOrgao') or 'n/d'})",
        f"Última tramitação: {status.get('descricaoTramitacao') or 'n/d'}",
    ]
    if detail.get("keywords"):
        lines.append(f"Palavras-chave: {detail['keywords']}")
    return {
        "id": prop["id"],
        "pl": f"PL {prop['numero']}/{prop['ano']}",
        "text": "\n".join(lines),
    }


def main() -> None:
    docs = []
    with httpx.Client() as client:
        listing = get(
            client,
            "/proposicoes",
            siglaTipo="PL",
            ano=2026,
            ordem="DESC",
            ordenarPor="id",
            itens=N_DOCS,
        )["dados"]
        print(f"listed {len(listing)} bills, fetching details...")
        for i, prop in enumerate(listing):
            detail = get(client, f"/proposicoes/{prop['id']}")["dados"]
            autores = get(client, f"/proposicoes/{prop['id']}/autores")["dados"]
            docs.append(render_doc(prop, detail, autores))
            time.sleep(DELAY_S)
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{len(listing)}")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(docs, ensure_ascii=False, indent=1))
    print(f"wrote {len(docs)} docs to {OUT}")


if __name__ == "__main__":
    main()

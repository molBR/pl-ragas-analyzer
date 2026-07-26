"""Shared helpers for the Câmara dos Deputados open-data API.

Used by sync_corpus.py (the corpus loader). Each corpus document is one bill:
ementa + author + status, rendered as a small Portuguese text block that the
RAG pipeline indexes as a single chunk.
"""

import httpx

BASE = "https://dadosabertos.camara.leg.br/api/v2"
HEADERS = {"Accept": "application/json"}
DELAY_S = 0.15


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

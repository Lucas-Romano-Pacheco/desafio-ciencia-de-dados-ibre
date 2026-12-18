"""Gera a página de apresentação dos resultados (docs/index.html).

A página é estática (um único HTML, sem dependências externas), feita para o
GitHub Pages: o avaliador abre um link e explora os resultados sem instalar nada.
Todos os números vêm dos arquivos gerados pelas etapas anteriores; nada é
digitado à mão.

    python -m src.gerar_pagina      # também roda no final do main.py
"""
from __future__ import annotations

import base64
import datetime
import json
import shutil

import numpy as np

from src import config
from src.texto import STOPWORDS_PT

TEMPLATE = config.RAIZ / "src" / "pagina_template.html"
SAIDA = config.RAIZ / "docs" / "index.html"
ASSETS = config.RAIZ / "src" / "pagina_assets"   # fontes e GSAP, servidos localmente (sem CDN)
N_VIZINHOS = 4
AUTOR = {"nome": "Lucas Romano Pacheco", "github": "https://github.com/lucas-romano-pacheco"}


def _ler_json(caminho):
    return json.loads(caminho.read_text(encoding="utf-8")) if caminho.exists() else None


def montar_dados() -> dict:
    brutos = {d["id"]: d for d in _ler_json(config.ARQ_BRUTO)}
    limpos = _ler_json(config.ARQ_LIMPO_JSON)
    descartes = _ler_json(config.ARQ_DESCARTES) or []

    noticias = [{"id": d["id"], "titulo": d["titulo"], "texto": d["texto"],
                 "categoria": d["categoria"], "data": d["data"], "fonte": d["fonte"],
                 "bruto": brutos[d["id"]]["texto"]} for d in limpos]

    vizinhos, mapa = {}, None
    if config.ARQ_EMBEDDINGS.exists():
        emb = np.load(config.ARQ_EMBEDDINGS)
        ids = json.loads(config.ARQ_EMBEDDINGS_IDS.read_text())
        # Mapa 2D dos embeddings por PCA (projeção linear, sem sorteio): os dois primeiros
        # componentes principais dos vetores centralizados, via SVD.
        centro = emb - emb.mean(axis=0)
        _, sv, vt = np.linalg.svd(centro, full_matrices=False)
        xy = centro @ vt[:2].T
        mapa = {"variancia": round(float((sv[:2] ** 2).sum() / (sv ** 2).sum()), 4),
                "pontos": [{"id": int(i), "x": round(float(a), 4), "y": round(float(b), 4)}
                           for i, (a, b) in zip(ids, xy)]}
        sim = emb @ emb.T
        np.fill_diagonal(sim, -np.inf)
        for k, i in enumerate(ids):
            top = np.argsort(-sim[k])[:N_VIZINHOS]
            vizinhos[str(i)] = [{"id": int(ids[j]), "score": round(float(sim[k, j]), 4)} for j in top]

    return {
        "modelo": config.MODELO_EMBEDDINGS,
        "n_brutos": len(brutos),
        "noticias": noticias,
        "descartes": [{"id": d["id"], "motivo": d["motivo"], "titulo": d["titulo"],
                       "bruto": brutos[d["id"]]["texto"]} for d in descartes],
        "queries_obrigatorias": config.QUERIES_OBRIGATORIAS,
        "busca": _ler_json(config.RESULTADOS / "avaliacao_busca.json"),
        "vizinhos": vizinhos,
        "mapa": mapa,
        "autor": AUTOR,
        "gerado_em": datetime.date.today().isoformat(),
        "classificacao": _ler_json(config.RESULTADOS / "classificacao.json"),
        "stopwords": sorted(STOPWORDS_PT),
    }


def executar(verbose: bool = True) -> None:
    dados = json.dumps(montar_dados(), ensure_ascii=False, separators=(",", ":"))
    # "</" dentro de uma string JSON fecharia o <script>; "<\/" é equivalente em JSON.
    dados = dados.replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DADOS__*/null", dados)
    # As fontes vão embutidas: navegadores bloqueiam fontes de arquivos locais (file://),
    # e a página precisa abrir direto do disco, além do GitHub Pages.
    for fonte in ASSETS.glob("*.woff2"):
        b64 = base64.b64encode(fonte.read_bytes()).decode("ascii")
        html = html.replace(f"vendor/{fonte.name}", f"data:font/woff2;base64,{b64}")
    SAIDA.parent.mkdir(exist_ok=True)
    SAIDA.write_text(html, encoding="utf-8")
    vendor = SAIDA.parent / "vendor"
    vendor.mkdir(exist_ok=True)
    for arq in ASSETS.glob("*.js"):
        shutil.copy2(arq, vendor / arq.name)
    if verbose:
        print(f"\n[Página] {SAIDA.relative_to(config.RAIZ)} gerada "
              f"({SAIDA.stat().st_size / 1024:.0f} KB). Abra no navegador ou publique no GitHub Pages.")


if __name__ == "__main__":
    executar()

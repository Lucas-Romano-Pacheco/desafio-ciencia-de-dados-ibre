"""Avaliação quantitativa do motor de busca (diferencial além do enunciado).

O enunciado pede para validar a busca "no olho". Aqui ela é medida com números:
anotei manualmente, para 12 consultas, quais notícias são relevantes
(2 = muito relevante, 1 = parcialmente relevante, ausente = irrelevante) e
comparo quatro métodos com métricas clássicas de recuperação de informação:

  * P@3     — fração do top-3 que é relevante (o que o usuário vê);
  * MRR     — 1 / posição do primeiro resultado relevante, em média;
  * nDCG@5  — qualidade da ordem dos 5 primeiros, dando mais peso aos muito
              relevantes e às primeiras posições (1 = ordem perfeita).

Limitação honesta: os julgamentos foram feitos por mim, com 60 notícias à vista,
e as 5 primeiras consultas são as que eu já tinha inspecionado. Por isso também
reporto separadamente as 7 consultas novas, escritas DEPOIS, várias de propósito
sem palavras em comum com as notícias (paráfrases), que é onde busca semântica
deveria se destacar.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import config
from src.etapa3_busca import BuscaBM25, BuscaHibrida, BuscaLexical, BuscaSemantica

# consulta -> {id da notícia: relevância}
JULGAMENTOS: dict[str, dict[int, int]] = {
    # --- consultas já inspecionadas na Etapa 3
    "déficit fiscal e endividamento do governo":
        {40: 2, 39: 2, 60: 2, 1: 2, 57: 1, 27: 1, 17: 1, 54: 1},
    "queda da atividade industrial": {48: 2, 63: 1},
    "valorização do dólar e impacto nas exportações":
        {6: 2, 22: 2, 24: 1, 18: 1, 45: 1, 61: 1, 7: 1},
    "aumento do custo de vida das famílias":
        {58: 2, 51: 2, 9: 2, 20: 2, 56: 1, 26: 1, 41: 1, 42: 1, 8: 1},
    "sondagens de confiança da FGV": {19: 2, 31: 2, 8: 1, 41: 1, 15: 1},
    # --- consultas novas (escritas depois; várias são paráfrases)
    "decisões do Copom sobre a taxa básica de juros": {12: 2, 46: 2, 3: 1, 5: 1, 14: 1, 37: 1, 16: 1},
    "geração de empregos com carteira assinada": {53: 2, 2: 2, 33: 1, 63: 1, 10: 1},
    "pessoas sem trabalho": {33: 2, 62: 2, 28: 2, 10: 1},
    "comércio exterior com a China": {45: 2, 18: 2, 24: 1},
    "preço da comida": {51: 2, 56: 2, 42: 2, 15: 1, 20: 1},
    "reforma dos impostos": {35: 2, 25: 1},
    "Banco Central intervém no mercado de câmbio": {61: 2, 7: 2, 6: 1, 22: 1},
}
N_JA_VISTAS = 5


def precisao_k(ranking, rel, k=3):
    return sum(1 for i in ranking[:k] if rel.get(i, 0) > 0) / k


def rr(ranking, rel):
    for pos, i in enumerate(ranking, 1):
        if rel.get(i, 0) > 0:
            return 1 / pos
    return 0.0


def ndcg_k(ranking, rel, k=5):
    dcg = sum((2 ** rel.get(i, 0) - 1) / np.log2(p + 1) for p, i in enumerate(ranking[:k], 1))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2 ** r - 1) / np.log2(p + 1) for p, r in enumerate(ideal, 1))
    return dcg / idcg


def executar(semantica: BuscaSemantica | None = None, verbose: bool = True) -> pd.DataFrame:
    semantica = semantica or BuscaSemantica()
    bm25 = BuscaBM25()
    metodos = {"TF-IDF": BuscaLexical(), "BM25": bm25, "Semântica (E5)": semantica,
               "Híbrida (E5 + BM25, RRF)": BuscaHibrida(semantica=semantica, bm25=bm25)}
    n = len(semantica.ids)
    linhas = []
    for nome, m in metodos.items():
        for q_idx, (q, rel) in enumerate(JULGAMENTOS.items()):
            ranking = m.buscar(q, k=n)["id"].tolist()
            linhas.append({"método": nome, "consulta": q, "nova": q_idx >= N_JA_VISTAS,
                           "P@3": precisao_k(ranking, rel), "MRR": rr(ranking, rel),
                           "nDCG@5": ndcg_k(ranking, rel)})
    df = pd.DataFrame(linhas)
    rankings = {nome: {q: [{"id": int(r.id), "score": float(r.score)}
                           for r in m.buscar(q, k=10).itertuples()] for q in JULGAMENTOS}
                for nome, m in metodos.items()}
    metr = ["P@3", "MRR", "nDCG@5"]
    geral = df.groupby("método", sort=False)[metr].mean()
    novas = df[df["nova"]].groupby("método", sort=False)[metr].mean()
    por_consulta = df.pivot_table(index="consulta", columns="método", values="nDCG@5", sort=False)

    md = ["# Avaliação quantitativa da busca\n",
          f"{len(JULGAMENTOS)} consultas com relevância anotada manualmente "
          "(ver `src/avaliacao_busca.py`).\n",
          "## Todas as consultas\n", geral.round(3).to_markdown(), "",
          f"## Só as {len(JULGAMENTOS) - N_JA_VISTAS} consultas novas (escritas depois, várias paráfrases)\n",
          novas.round(3).to_markdown(), "",
          "## nDCG@5 por consulta\n", por_consulta[list(metodos)].round(2).to_markdown(), ""]
    (config.RESULTADOS / "avaliacao_busca.md").write_text("\n".join(md), encoding="utf-8")
    (config.RESULTADOS / "avaliacao_busca.json").write_text(json.dumps({
        "metodos": list(metodos), "metricas": metr, "n_ja_vistas": N_JA_VISTAS,
        "julgamentos": {q: {str(i): r for i, r in rel.items()} for q, rel in JULGAMENTOS.items()},
        "geral": geral.round(4).to_dict(orient="index"), "novas": novas.round(4).to_dict(orient="index"),
        "por_consulta": df.round(4).to_dict(orient="records"), "rankings": rankings,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    if verbose:
        print("\n[Avaliação da busca] média em", len(JULGAMENTOS), "consultas anotadas:")
        print(geral.round(3).to_string())
        print(f"  Só consultas novas ({len(JULGAMENTOS) - N_JA_VISTAS}):")
        print(novas.round(3).to_string())
    return df


if __name__ == "__main__":
    executar()

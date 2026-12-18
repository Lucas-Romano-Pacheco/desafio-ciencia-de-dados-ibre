"""Etapa 3 — Motor de busca semântico.

Uso:
    python -m src.etapa3_busca                      # roda as queries do desafio
    python -m src.etapa3_busca "minha consulta"     # consulta livre

A consulta é codificada com o mesmo modelo (prefixo "query: ") e comparada a
todos os documentos por similaridade de cosseno (produto interno de vetores
normalizados). Para 60 documentos, busca exata por força bruta é instantânea;
um índice aproximado (FAISS etc.) só faria sentido com milhares de documentos.

Como referência, o mesmo ranking é calculado com TF-IDF (busca lexical), para
mostrar onde a busca semântica acrescenta valor.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src import config
from src.etapa2_embeddings import carregar_corpus, carregar_embeddings, codificar
from src.texto import preprocessar, tokenizar


class BuscaSemantica:
    def __init__(self):
        self.corpus = carregar_corpus().set_index("id")
        self.emb, self.ids = carregar_embeddings()

    def buscar(self, consulta: str, k: int = 3) -> pd.DataFrame:
        q = codificar([consulta], config.PREFIXO_CONSULTA)[0]
        scores = self.emb @ q
        top = np.argsort(-scores)[:k]
        return self._formatar(top, scores)

    def _formatar(self, top, scores) -> pd.DataFrame:
        linhas = []
        for pos, i in enumerate(top, 1):
            doc = self.corpus.loc[self.ids[i]]
            linhas.append({"rank": pos, "id": self.ids[i], "score": round(float(scores[i]), 4),
                           "categoria": doc["categoria"], "titulo": doc["titulo"]})
        return pd.DataFrame(linhas)


class BuscaLexical(BuscaSemantica):
    """Baseline TF-IDF, apenas para comparação."""
    def __init__(self):
        self.corpus = carregar_corpus().set_index("id")
        self.ids = self.corpus.index.tolist()
        self.vec = TfidfVectorizer(preprocessor=preprocessar, tokenizer=tokenizar,
                                   token_pattern=None, sublinear_tf=True)
        self.X = self.vec.fit_transform(self.corpus["texto_completo"])

    def buscar(self, consulta: str, k: int = 3) -> pd.DataFrame:
        scores = (self.X @ self.vec.transform([consulta]).T).toarray().ravel()
        return self._formatar(np.argsort(-scores)[:k], scores)


def tokens_bm25(texto: str) -> list[str]:
    return tokenizar(preprocessar(texto))


class BuscaBM25(BuscaSemantica):
    """BM25 (Okapi), o ranking lexical clássico de motores de busca. Implementado
    em poucas linhas para não adicionar dependência."""
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.corpus = carregar_corpus().set_index("id")
        self.ids = self.corpus.index.tolist()
        self.docs = [tokens_bm25(t) for t in self.corpus["texto_completo"]]
        self.k1, self.b = k1, b
        self.tam = np.array([len(d) for d in self.docs])
        self.tam_medio = self.tam.mean()
        n = len(self.docs)
        df = {}
        for d in self.docs:
            for t in set(d):
                df[t] = df.get(t, 0) + 1
        self.idf = {t: np.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def pontuar(self, consulta: str) -> np.ndarray:
        scores = np.zeros(len(self.docs))
        for t in set(tokens_bm25(consulta)):
            if t not in self.idf:
                continue
            tf = np.array([d.count(t) for d in self.docs])
            scores += self.idf[t] * tf * (self.k1 + 1) / (
                tf + self.k1 * (1 - self.b + self.b * self.tam / self.tam_medio))
        return scores

    def buscar(self, consulta: str, k: int = 3) -> pd.DataFrame:
        scores = self.pontuar(consulta)
        return self._formatar(np.argsort(-scores)[:k], scores)


class BuscaHibrida(BuscaSemantica):
    """Combina a busca semântica e o BM25 por Reciprocal Rank Fusion (RRF):
    score = soma de 1 / (k + posição) em cada ranking. Usa só as posições, então
    não precisa calibrar as escalas de score, que são bem diferentes."""
    def __init__(self, k_rrf: int = 60, semantica: BuscaSemantica | None = None,
                 bm25: BuscaBM25 | None = None):
        self.sem = semantica or BuscaSemantica()
        self.bm25 = bm25 or BuscaBM25()
        self.corpus, self.ids, self.k_rrf = self.sem.corpus, self.sem.ids, k_rrf
        assert self.bm25.ids == self.ids

    def pontuar(self, consulta: str) -> np.ndarray:
        q = codificar([consulta], config.PREFIXO_CONSULTA)[0]
        rankings = [np.argsort(-(self.sem.emb @ q)), np.argsort(-self.bm25.pontuar(consulta))]
        scores = np.zeros(len(self.ids))
        for r in rankings:
            scores[r] += 1.0 / (self.k_rrf + np.arange(1, len(r) + 1))
        return scores

    def buscar(self, consulta: str, k: int = 3) -> pd.DataFrame:
        scores = self.pontuar(consulta)
        return self._formatar(np.argsort(-scores)[:k], scores)


def tabela_md(df: pd.DataFrame) -> str:
    linhas = ["| # | id | score | categoria | título |", "|---|---|---|---|---|"]
    for r in df.itertuples():
        cat = r.categoria if isinstance(r.categoria, str) else "*(sem categoria)*"
        linhas.append(f"| {r.rank} | {r.id} | {r.score:.4f} | {cat} | {r.titulo} |")
    return "\n".join(linhas)


def executar(consultas: list[str] | None = None, verbose: bool = True) -> str:
    # Consultas livres (pela linha de comando) só são impressas: resultados/busca.md guarda
    # a saída das consultas do enunciado e não pode ser sobrescrito por um teste avulso.
    salvar = not consultas
    consultas = consultas or (config.QUERIES_OBRIGATORIAS + config.QUERIES_EXTRAS)
    semantica, lexical = BuscaSemantica(), BuscaLexical()
    partes = [f"# Resultados da busca (modelo: `{config.MODELO_EMBEDDINGS}`)\n"]
    for c in consultas:
        res_s, res_l = semantica.buscar(c), lexical.buscar(c)
        partes += [f"## \"{c}\"\n", "**Semântica (embeddings):**\n", tabela_md(res_s),
                   "\n**Baseline lexical (TF-IDF), para comparação:**\n", tabela_md(res_l), ""]
        if verbose:
            print(f"\n[Etapa 3] Query: \"{c}\"")
            for r in res_s.itertuples():
                print(f"   {r.rank}. ({r.score:.3f}) [id {r.id}] {r.titulo}")
    md = "\n".join(partes)
    if salvar:
        (config.RESULTADOS / "busca.md").write_text(md, encoding="utf-8")
    return md


if __name__ == "__main__":
    executar(sys.argv[1:] or None)

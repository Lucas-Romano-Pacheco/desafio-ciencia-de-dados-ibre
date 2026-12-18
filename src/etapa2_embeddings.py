"""Etapa 2 — Geração de embeddings com sentence-transformers.

Modelo: intfloat/multilingual-e5-base (justificativa no README).
Roda 100% local: o modelo é baixado uma única vez do Hugging Face Hub
(~1 GB, sem chave de acesso) e fica em cache.

Saídas: dados/embeddings.npy (matriz n_docs x 768, vetores normalizados)
        dados/embeddings_ids.json (id de cada linha da matriz)
"""
from __future__ import annotations

import json
import os
from functools import lru_cache

import numpy as np
import pandas as pd

from src import config


@lru_cache(maxsize=1)
def carregar_modelo(nome: str = config.MODELO_EMBEDDINGS):
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(min(4, os.cpu_count() or 1))  # limita uso de CPU
    return SentenceTransformer(nome, device="cpu")


def liberar_modelo() -> None:
    """Descarrega o modelo da memória (~1 GB) antes das etapas seguintes."""
    import gc
    carregar_modelo.cache_clear()
    gc.collect()


def codificar(textos: list[str], prefixo: str, modelo=None) -> np.ndarray:
    """Codifica textos com o prefixo exigido pelo E5 e normalização L2
    (assim o produto interno é igual à similaridade de cosseno)."""
    modelo = modelo or carregar_modelo()
    return modelo.encode([prefixo + t for t in textos], batch_size=16,
                         normalize_embeddings=True, show_progress_bar=False,
                         convert_to_numpy=True)


def carregar_corpus() -> pd.DataFrame:
    return pd.read_json(config.ARQ_LIMPO_JSON)


def executar(verbose: bool = True) -> np.ndarray:
    corpus = carregar_corpus()
    emb = codificar(corpus["texto_completo"].tolist(), config.PREFIXO_DOCUMENTO)
    np.save(config.ARQ_EMBEDDINGS, emb.astype(np.float32))
    config.ARQ_EMBEDDINGS_IDS.write_text(json.dumps(corpus["id"].tolist()))
    if verbose:
        print(f"[Etapa 2] {emb.shape[0]} embeddings de dimensão {emb.shape[1]} "
              f"gerados com {config.MODELO_EMBEDDINGS} -> {config.ARQ_EMBEDDINGS.name}")
    return emb


def carregar_embeddings() -> tuple[np.ndarray, list[int]]:
    """Lê os embeddings salvos; se não existirem, gera."""
    if not config.ARQ_EMBEDDINGS.exists():
        executar()
    ids = json.loads(config.ARQ_EMBEDDINGS_IDS.read_text())
    return np.load(config.ARQ_EMBEDDINGS), ids


if __name__ == "__main__":
    executar()

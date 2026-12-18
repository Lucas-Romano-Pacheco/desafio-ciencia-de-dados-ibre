"""Testes das entregas da Etapa 4 e das métricas/BM25 da busca (sem baixar modelo)."""
import pandas as pd
import pytest

from src import config
from src.avaliacao_busca import JULGAMENTOS, ndcg_k, precisao_k, rr

CATEGORIAS = {"Atividade Econômica", "Contas Públicas", "Inflação", "Mercado de Trabalho",
              "Política Monetária", "Setor Externo e Câmbio"}


def test_previsoes_csv():
    """O previsoes.csv tem as colunas pedidas, prevê exatamente as notícias sem tema e só usa as 6 categorias."""
    prev = pd.read_csv(config.ARQ_PREVISOES)
    corpus = pd.read_json(config.ARQ_LIMPO_JSON)
    assert {"id", "categoria_prevista"} <= set(prev.columns)
    assert set(prev["id"]) == set(corpus.loc[corpus["categoria"].isna(), "id"])
    assert set(prev["categoria_prevista"]) <= CATEGORIAS


def test_metricas():
    """P@k, reciprocal rank e nDCG@k batem com valores calculados à mão."""
    rel = {1: 2, 2: 1}
    assert precisao_k([1, 9, 2], rel) == pytest.approx(2 / 3)
    assert rr([9, 8, 2], rel) == pytest.approx(1 / 3)
    assert ndcg_k([1, 2, 9], rel) == pytest.approx(1.0)
    assert ndcg_k([2, 1, 9], rel) < 1.0


def test_julgamentos_apontam_para_noticias_existentes():
    """Toda relevância anotada nas consultas aponta para uma notícia que existe no corpus."""
    ids = set(pd.read_json(config.ARQ_LIMPO_JSON)["id"])
    for consulta, rel in JULGAMENTOS.items():
        assert set(rel) <= ids, consulta


def test_bm25_acha_termo_exato():
    """O BM25 encontra a notícia certa quando a consulta repete os termos dela."""
    from src.etapa3_busca import BuscaBM25
    res = BuscaBM25().buscar("Caged vagas formais", k=3)
    assert 53 in res["id"].tolist()


def test_pagina_gerada():
    """A página é gerada com os dados injetados, sem </script> vazando, com fontes embutidas e GSAP local."""
    from src import gerar_pagina
    gerar_pagina.executar(verbose=False)
    html = gerar_pagina.SAIDA.read_text(encoding="utf-8")
    assert "/*__DADOS__*/" not in html            # os dados foram injetados
    assert html.count("</script>") == html.count("<script src=") + 1  # nenhum "</script>" vazou dos dados
    assert "Painel de resultados do <em>desafio FGV IBRE</em>" in html
    vendor = gerar_pagina.SAIDA.parent / "vendor"
    for arq in ("gsap.min.js", "ScrollTrigger.min.js"):
        assert (vendor / arq).exists(), arq          # a página não depende de CDN
    assert html.count("data:font/woff2;base64,") == 2  # fontes embutidas (funcionam em file://)
    assert "<svg" in (gerar_pagina.SAIDA.parent / "img" / "numeros.svg").read_text(encoding="utf-8")  # cartões do README

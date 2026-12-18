"""Testes da Etapa 1: cada tipo de sujeira encontrada nos dados brutos."""
import json

import pytest

from src import config
from src.etapa1_limpeza import executar, limpar_texto


@pytest.mark.parametrize("bruto, esperado", [
    ("<p>Infla&ccedil;&atilde;o</p>", "Inflação"),                    # entidade nomeada
    ("<p>Infla&#231;&#227;o</p>", "Inflação"),                        # entidade numérica
    ("<p>dados do <strong>Caged</strong>.</p>", "dados do Caged."),  # tag inline não quebra a frase
    ("<p>alta&nbsp;de   2%</p>", "alta de 2%"),                       # nbsp e espaços repetidos
    ("<p>Texto.</p><script>dataLayer.push({});</script>", "Texto."),  # script
    ("<p>Texto.</p><!-- espa&#231;o de publicidade -->", "Texto."),   # comentário
])
def test_html_e_entidades(bruto, esperado):
    """Entidades nomeadas e numéricas viram acentos, tags inline não quebram a frase, scripts e comentários somem."""
    assert limpar_texto(bruto)[0] == esperado


@pytest.mark.parametrize("linha", [
    "Por Redação | 1 de novembro de 2024",
    "Atualizado em 2024-09-27 16:50:00",
    "Publicado em: 14/11/2024 às 16h40",
    "[20/03/2024 14:40]",
    "30/10/2024 – Nota à Imprensa",
    "28/10/2024 - 21h00 | Economia",
    "31/10/2024",
    "Leia também: Dólar tem semana de forte oscilação com o cenário externo",
    "Fonte: Agência Mercado & Finanças",
    "Publicidade",
    "Receba as notícias no seu e-mail. Assine a newsletter.",
    "Compartilhe: Facebook | X | WhatsApp | LinkedIn",
    "Todos os direitos reservados. Proibida a reprodução sem autorização.",
])
def test_boilerplate_removido(linha):
    """Cada tipo de lixo de portal encontrado nos dados é removido, e só ele."""
    texto, removidas = limpar_texto(f"<p>{linha}</p><p>O PIB cresceu 0,8%.</p>")
    assert texto == "O PIB cresceu 0,8%."
    assert removidas == [linha]


def test_frase_com_data_no_meio_nao_e_removida():
    """Uma frase real com data no meio não é confundida com cabeçalho de data."""
    texto, _ = limpar_texto("<p>Em 31/10/2024 o Copom manteve a Selic.</p>")
    assert texto == "Em 31/10/2024 o Copom manteve a Selic."


@pytest.fixture(scope="module")
def limpos():
    executar(verbose=False)
    return json.loads(config.ARQ_LIMPO_JSON.read_text(encoding="utf-8"))


def test_corpus_limpo(limpos):
    """O corpus final tem 60 notícias, sem duplicatas nem o registro vazio, e nenhum resto de HTML ou boilerplate."""
    ids = {d["id"] for d in limpos}
    assert len(limpos) == 60
    assert not ids & {32, 47, 52}                  # 2 duplicatas e o registro vazio
    assert sum(d["categoria"] is None for d in limpos) == 12
    for d in limpos:
        assert not any(s in d["texto"] for s in ("<", "&", "Leia também", "Fonte:", "  "))


def test_json_valido_sem_nan():
    """O JSON limpo é válido e não tem NaN, que quebraria leitores de JSON estritos."""
    json.loads(config.ARQ_LIMPO_JSON.read_text(encoding="utf-8"),
               parse_constant=lambda c: pytest.fail(f"constante inválida no JSON: {c}"))

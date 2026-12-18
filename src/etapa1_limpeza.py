"""Etapa 1 — Limpeza e tratamento de texto.

Problemas encontrados nos dados brutos (detalhados no README):
  * HTML misturado ao texto: <p>, <br/>, <div>, <span>, <strong>, <em>, <a>;
  * blocos <script> (rastreamento de analytics) e comentários HTML;
  * entidades HTML nomeadas (&ccedil;) e numéricas (&#231;), além de &nbsp;,
    misturadas com acentos já em Unicode;
  * espaços múltiplos e quebras de linha espúrias;
  * "boilerplate" de portal: datas de publicação, "Leia também" (links para
    OUTRAS matérias — ex.: "Dólar tem semana de forte oscilação"), "Fonte:",
    "Publicidade", chamadas de newsletter, botões de compartilhamento e avisos
    de direitos autorais;
  * notícias duplicadas republicadas por outro veículo ("Replicado de ...");
  * um registro sem conteúdo útil (id 47, "Nota curta" / "Dólar.").

Saídas:
  dados/noticias_limpas.json e .csv  -> corpus limpo usado nas etapas 2, 3 e 4
  dados/registros_descartados.json   -> o que foi removido e por quê
"""
from __future__ import annotations

import html
import json
import re
import unicodedata

import pandas as pd

from src import config

# --------------------------------------------------------------------------
# 1. Remoção de HTML
# --------------------------------------------------------------------------
RE_SCRIPT = re.compile(r"<(script|style)\b.*?</\1\s*>", re.S | re.I)
RE_COMENTARIO = re.compile(r"<!--.*?-->", re.S)
# Tags de bloco viram quebra de parágrafo; tags inline (strong, em, a, span)
# são apenas removidas, para não quebrar frases como "do <strong>Caged</strong>."
RE_TAG_BLOCO = re.compile(r"<\s*(br|/p|p|/div|div|/li|li|/h\d|h\d)\b[^>]*>", re.I)
RE_TAG = re.compile(r"<[^>]+>")


def remover_html(texto: str) -> str:
    texto = RE_SCRIPT.sub(" ", texto)
    texto = RE_COMENTARIO.sub(" ", texto)
    texto = RE_TAG_BLOCO.sub("\n", texto)
    texto = RE_TAG.sub("", texto)
    # unescape depois de tirar as tags: resolve &ccedil;, &#231;, &nbsp;, &amp;...
    texto = html.unescape(texto)
    return texto


# --------------------------------------------------------------------------
# 2. Normalização de espaços e Unicode
# --------------------------------------------------------------------------
def normalizar_espacos(texto: str) -> str:
    texto = unicodedata.normalize("NFC", texto)
    texto = texto.replace(" ", " ")          # &nbsp; vira espaço comum
    texto = re.sub(r"[ \t\r\f\v]+", " ", texto)     # espaços repetidos
    texto = re.sub(r" *\n *", "\n", texto)
    texto = re.sub(r" +([,.;:!?)])", r"\1", texto)  # espaço antes de pontuação
    texto = re.sub(r"\n{2,}", "\n", texto)
    return texto.strip()


# --------------------------------------------------------------------------
# 3. Remoção de boilerplate (linha a linha, depois de tirar o HTML)
# --------------------------------------------------------------------------
PADROES_BOILERPLATE = [
    # cabeçalhos de data/autoria
    r"^Por Redação\b.*$",
    r"^(Atualizado|Publicado) em:?\s.*$",
    r"^\[?\d{2}/\d{2}/\d{4}(\s+\d{2}:\d{2})?\]?"
    r"(\s*[–-]\s*(Nota à Imprensa|\d{1,2}h\d{2}(\s*\|\s*\w+)?))?$",
    # navegação, publicidade e rodapé
    r"^Leia também:.*$",
    r"^Fonte:.*$",
    r"^Publicidade$",
    r"^Receba as notícias.*$",
    r"^Todos os direitos reservados.*$",
    r"^Compartilhe:.*$",
]
RE_BOILERPLATE = [re.compile(p, re.I) for p in PADROES_BOILERPLATE]


def eh_boilerplate(linha: str) -> bool:
    return any(p.match(linha) for p in RE_BOILERPLATE)


def limpar_texto(bruto: str) -> tuple[str, list[str]]:
    """Retorna (texto_limpo, linhas_removidas)."""
    texto = normalizar_espacos(remover_html(bruto or ""))
    mantidas, removidas = [], []
    for linha in texto.split("\n"):
        (removidas if eh_boilerplate(linha) else mantidas).append(linha)
    # Parágrafos viram um único bloco de texto corrido.
    return " ".join(mantidas).strip(), removidas


# --------------------------------------------------------------------------
# 4. Pipeline da etapa
# --------------------------------------------------------------------------
MIN_PALAVRAS = 10  # abaixo disso o registro não tem conteúdo útil


def chave_duplicata(titulo: str) -> str:
    t = unicodedata.normalize("NFKD", titulo.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"\W+", " ", t).strip()


def executar(verbose: bool = True) -> pd.DataFrame:
    brutos = json.loads(config.ARQ_BRUTO.read_text(encoding="utf-8"))

    registros, descartados = [], []
    for item in brutos:
        texto, removidas = limpar_texto(item["texto"])
        fonte = (item.get("fonte") or "").strip()
        replicado = fonte.lower().startswith("replicado de")
        registros.append({
            "id": item["id"],
            "titulo": normalizar_espacos(html.unescape(item["titulo"])),
            "texto": texto,
            "categoria": item.get("categoria"),
            "data": item["data"],
            "fonte": re.sub(r"(?i)^replicado de\s+", "", fonte),
            "replicado": replicado,
            "n_palavras": len(texto.split()),
            "_boilerplate_removido": removidas,
        })

    df = pd.DataFrame(registros)

    # (a) registros sem conteúdo
    curtos = df["n_palavras"] < MIN_PALAVRAS
    for _, r in df[curtos].iterrows():
        descartados.append({"id": int(r.id), "motivo": f"texto com menos de {MIN_PALAVRAS} palavras",
                            "titulo": r.titulo, "texto": r.texto})
    df = df[~curtos]

    # (b) duplicatas: mesmo título normalizado. Mantém a publicação original
    # (não replicada); em empate, o menor id. Duplicatas atrapalhariam a busca
    # (resultado repetido no top-3) e vazariam informação entre treino e teste
    # na validação cruzada da Etapa 4.
    df = df.assign(_chave=df["titulo"].map(chave_duplicata))
    df = df.sort_values(["_chave", "replicado", "id"])
    dup = df.duplicated("_chave", keep="first")
    for _, r in df[dup].iterrows():
        original = df[(df["_chave"] == r._chave) & ~dup].iloc[0]
        descartados.append({"id": int(r.id), "motivo": f"duplicata da notícia id {int(original.id)}",
                            "titulo": r.titulo, "texto": r.texto})
    df = df[~dup].drop(columns="_chave").sort_values("id").reset_index(drop=True)

    # Texto usado pelos modelos: título + corpo (o título é o resumo mais denso).
    df["texto_completo"] = df["titulo"] + ". " + df["texto"]

    # ------------------------------------------------------------------ saída
    colunas = ["id", "titulo", "texto", "texto_completo", "categoria", "data",
               "fonte", "replicado", "n_palavras"]
    saida = df[colunas]
    # categoria ausente vira null (e não NaN, que não é JSON válido)
    registros_json = [{k: (None if k == "categoria" and pd.isna(v) else v) for k, v in r.items()}
                      for r in saida.to_dict(orient="records")]
    config.ARQ_LIMPO_JSON.write_text(
        json.dumps(registros_json, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8")
    saida.to_csv(config.ARQ_LIMPO_CSV, index=False, encoding="utf-8")
    config.ARQ_DESCARTES.write_text(
        json.dumps(sorted(descartados, key=lambda d: d["id"]), ensure_ascii=False, indent=2),
        encoding="utf-8")

    if verbose:
        boiler = pd.Series([l for ls in df["_boilerplate_removido"] for l in ls])
        print(f"[Etapa 1] {len(brutos)} registros brutos -> {len(saida)} limpos "
              f"({len(descartados)} descartados)")
        for d in sorted(descartados, key=lambda d: d["id"]):
            print(f"  - id {d['id']}: {d['motivo']}")
        print(f"  Linhas de boilerplate removidas: {len(boiler)} "
              f"(ex.: {boiler.str[:40].value_counts().head(3).to_dict()})")
        print(f"  Com categoria: {saida['categoria'].notna().sum()} | "
              f"sem categoria: {saida['categoria'].isna().sum()}")
        print(f"  Palavras por notícia: mediana {saida['n_palavras'].median():.0f}, "
              f"mín {saida['n_palavras'].min()}, máx {saida['n_palavras'].max()}")
    return saida


if __name__ == "__main__":
    executar()

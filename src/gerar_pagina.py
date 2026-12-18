"""Gera a página de apresentação dos resultados (docs/index.html).

A página é estática (um único HTML, sem dependências externas), feita para o
GitHub Pages: o avaliador abre um link e explora os resultados sem instalar nada.
Todos os números vêm dos arquivos gerados pelas etapas anteriores; nada é
digitado à mão.

    python -m src.gerar_pagina      # também roda no final do main.py
"""
from __future__ import annotations

import ast
import base64
import datetime
import re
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


# Etapa do pipeline que cada teste protege (para agrupar os testes na página).
ETAPA_TESTE = {"test_limpeza.py": "Limpeza", "test_previsoes_csv": "Classificação",
               "test_metricas": "Busca", "test_julgamentos_apontam_para_noticias_existentes": "Busca",
               "test_bm25_acha_termo_exato": "Busca", "test_pagina_gerada": "Página"}

# O que o enunciado pede, e em que arquivo do repositório está cada entrega.
ENTREGAS = [
    ("Etapa 1", "Limpar e tratar o texto das notícias", "limpeza",
     ["dados/noticias_limpas.json", "dados/noticias_limpas.csv", "dados/registros_descartados.json"]),
    ("Etapa 2", "Gerar embeddings para cada notícia", "busca", ["src/etapa2_embeddings.py"]),
    ("Etapa 3", "Busca semântica: top-3 das consultas do enunciado e de uma consulta própria", "busca",
     ["resultados/busca.md"]),
    ("Extra", "Medir a busca com consultas anotadas e comparar métodos", "avaliacao",
     ["resultados/avaliacao_busca.md", "resultados/avaliacao_busca.json"]),
    ("Etapa 4", "Treinar e validar um classificador de temas com TF-IDF", "classificacao",
     ["resultados/classificacao.md", "resultados/matriz_confusao.csv"]),
    ("Bônus", "Testar outra representação no classificador", "classificacao", ["resultados/classificacao.md"]),
    ("Entrega", "Prever o tema das notícias sem categoria", "previsoes", ["previsoes.csv"]),
    ("Extra", "Testes automáticos e CI a cada push", "testes", ["tests/", ".github/workflows/ci.yml"]),
]


def _literal(no):
    try:
        return ast.literal_eval(no)
    except ValueError:
        return ast.unparse(no)


def catalogo_testes() -> list[dict]:
    """Lê os testes do código-fonte: nome, docstring e casos de cada parametrize."""
    testes = []
    for arq in sorted((config.RAIZ / "tests").glob("test_*.py"), reverse=True):
        for no in ast.parse(arq.read_text(encoding="utf-8")).body:
            if not (isinstance(no, ast.FunctionDef) and no.name.startswith("test_")):
                continue
            casos = []
            for dec in no.decorator_list:
                if isinstance(dec, ast.Call) and ast.unparse(dec.func).endswith("parametrize"):
                    casos = [_literal(e) for e in dec.args[1].elts]
            testes.append({"arquivo": arq.name, "nome": no.name, "doc": ast.get_docstring(no) or "",
                           "etapa": ETAPA_TESTE.get(no.name) or ETAPA_TESTE.get(arq.name, "Outros"),
                           "casos": casos, "n": max(1, len(casos))})
    return testes


def passos_ci() -> list[dict]:
    """Passos do workflow do GitHub Actions, lidos do ci.yml (sem depender de PyYAML)."""
    arq = config.RAIZ / ".github" / "workflows" / "ci.yml"
    if not arq.exists():
        return []
    passos = []
    for linha in arq.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*- (uses|name): (.+)", linha)
        if m:
            passos.append({"tipo": m[1], "nome": m[2].strip(), "run": []})
        elif passos and (m := re.match(r"\s*(?:run: )?((?:pip|python|pytest) .+)", linha)):
            passos[-1]["run"].append(m[1].strip())
        elif passos and (m := re.match(r"\s*python-version: \"?([\d.]+)", linha)):
            passos[-1]["run"].append(f"Python {m[1]}")
    return passos


def entregas() -> list[dict]:
    return [{"tipo": t, "pedido": p, "secao": sec,
             "arquivos": [{"caminho": a, "existe": (config.RAIZ / a).exists()} for a in arqs]}
            for t, p, sec, arqs in ENTREGAS]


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
        mapa = {"dim": int(emb.shape[1]), "variancia": round(float((sv[:2] ** 2).sum() / (sv ** 2).sum()), 4),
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
        "queries_extras": config.QUERIES_EXTRAS,
        "testes": catalogo_testes(),
        "ci": passos_ci(),
        "entregas": entregas(),
    }


def _br(v: float, casas: int = 2) -> str:
    return f"{v:.{casas}f}".replace(".", ",")


def cartoes_readme(d: dict) -> str:
    """SVG com os números principais, usado no topo do README (gerado, não digitado)."""
    busca, clf = d["busca"], d["classificacao"]
    cartoes = [("ETAPA 1 · LIMPEZA", str(len(d["noticias"])), f"de {d['n_brutos']}", "notícias limpas",
                f"{len(d['descartes'])} registros descartados")]
    if busca:
        g = busca["geral"]
        cartoes.append(("ETAPA 3 · BUSCA", _br(g["Semântica (E5)"]["nDCG@5"]), "nDCG@5", "da busca semântica",
                        f"contra {_br(g['TF-IDF']['nDCG@5'])} do TF-IDF ({len(busca['julgamentos'])} consultas)"))
    if clf:
        acaso = next(r for r in clf["comparacao"] if "sorteio" in r["modelo"])["f1_macro"]
        t = clf["aninhada_tfidf"]
        cartoes.append(("ETAPA 4 · CLASSIFICAÇÃO", _br(t["f1"]), f"± {_br(t['f1_dp'])}", "F1-macro com TF-IDF",
                        f"CV aninhada; o acaso fica em {_br(acaso)}"))
        e = clf.get("aninhada_embeddings")
        if e:
            melhor = sum(b > a + 1e-9 for a, b in zip(t["folds_f1"], e["folds_f1"]))
            cartoes.append(("BÔNUS · EMBEDDINGS", _br(e["f1"]), f"± {_br(e['f1_dp'])}", "F1-macro com embeddings",
                            f"melhor em {melhor} de {len(e['folds_f1'])} folds"))
    W, gap, H = 1200, 16, 196
    cw = (W - gap * (len(cartoes) - 1)) / len(cartoes)
    fonte = "Inter, 'Segoe UI', 'Helvetica Neue', Helvetica, Arial, sans-serif"
    partes = []
    for i, (rot, val, uni, desc, ctx) in enumerate(cartoes):
        x = i * (cw + gap)
        partes.append(
            f'<g transform="translate({x:.1f},0)"><rect x="1" y="1" width="{cw - 2:.1f}" height="{H - 2}" rx="16" '
            f'fill="#fff" stroke="#e4e4e4"/>'
            f'<text x="24" y="40" font-size="13" letter-spacing=".6" fill="#6b6b6b">{rot}</text>'
            f'<text x="24" y="98" font-size="46" font-weight="600" fill="#262626" letter-spacing="-1">{val}'
            f'<tspan font-size="16" font-weight="400" fill="#6b6b6b" letter-spacing="0" dx="8">{uni}</tspan></text>'
            f'<text x="24" y="132" font-size="16" fill="#262626">{desc}</text>'
            f'<line x1="24" x2="{cw - 24:.1f}" y1="150" y2="150" stroke="#dedede" stroke-dasharray="3 4"/>'
            f'<text x="24" y="174" font-size="13.5" fill="#525252">{ctx}</text></g>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
            f'font-family="{fonte}" role="img" aria-label="Resultados principais">{"".join(partes)}</svg>\n')


def executar(verbose: bool = True) -> None:
    dados_dict = montar_dados()
    img = SAIDA.parent / "img"
    img.mkdir(parents=True, exist_ok=True)
    (img / "numeros.svg").write_text(cartoes_readme(dados_dict), encoding="utf-8")
    dados = json.dumps(dados_dict, ensure_ascii=False, separators=(",", ":"))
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

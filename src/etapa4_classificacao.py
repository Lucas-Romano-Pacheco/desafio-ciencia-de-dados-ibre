"""Etapa 4 — Classificação de temas com TF-IDF + scikit-learn.

Desenho da avaliação (justificado no README):
  * só 48 notícias rotuladas (8 por classe, 6 classes) -> nada de split único
    treino/teste: o resultado dependeria demais da sorte do sorteio;
  * validação cruzada estratificada repetida (4 folds x 25 repetições): cada
    fold de teste tem 2 notícias de cada classe e a repetição reduz a variância
    da estimativa;
  * o TF-IDF fica DENTRO do Pipeline, então vocabulário e IDF são aprendidos só
    com o fold de treino (sem vazamento);
  * a escolha de hiperparâmetros também é feita por validação cruzada e, para
    estimar o desempenho do *procedimento completo* sem viés de seleção, usamos
    validação cruzada aninhada;
  * métrica principal: F1-macro (classes balanceadas e todas igualmente
    importantes); também reportamos acurácia e comparamos com baselines triviais.

Saídas: previsoes.csv, resultados/classificacao.md, resultados/matriz_confusao.csv
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import (GridSearchCV, LeaveOneOut, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_predict, cross_validate)
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src import config
from src.texto import preprocessar, tokenizar

import os

warnings.filterwarnings("ignore", category=UserWarning)
# Os processos paralelos do joblib não herdam o filtro acima, só variáveis de ambiente.
os.environ.setdefault("PYTHONWARNINGS", "ignore::UserWarning")

N_SPLITS, N_REPEATS = 4, 25

# O scikit-learn 1.10 trocou o parâmetro C da LogisticRegression por alpha = 1/C.
# Este helper mantém o código compatível com versões antigas e novas.
_USA_ALPHA = "alpha" in LogisticRegression().get_params()
PARAM_REG = "clf__alpha" if _USA_ALPHA else "clf__C"


def logreg(C: float = 1.0) -> LogisticRegression:
    kw = {"alpha": 1.0 / C} if _USA_ALPHA else {"C": C}
    return LogisticRegression(max_iter=5000, **kw)


def valores_reg(Cs):
    return [1.0 / c for c in Cs] if _USA_ALPHA else list(Cs)
SCORING = {"f1_macro": "f1_macro", "acuracia": "accuracy"}


# --------------------------------------------------------------------------
# Representações TF-IDF
# --------------------------------------------------------------------------
def tfidf_palavras(ngram=(1, 1)):
    return TfidfVectorizer(preprocessor=preprocessar, tokenizer=tokenizar, token_pattern=None,
                           ngram_range=ngram, sublinear_tf=True, min_df=1)


def tfidf_caracteres():
    # n-gramas de caracteres dentro das palavras: robusto a flexões
    # ("inflação"/"inflacionária", "fiscal"/"fiscais") num vocabulário minúsculo.
    return TfidfVectorizer(preprocessor=preprocessar, analyzer="char_wb", ngram_range=(3, 5),
                           sublinear_tf=True, min_df=2)


def tfidf_combinado():
    return FeatureUnion([("palavras", tfidf_palavras()), ("caracteres", tfidf_caracteres())])


REPRESENTACOES = {
    "palavras (1-grama)": lambda: tfidf_palavras((1, 1)),
    "palavras (1-2-gramas)": lambda: tfidf_palavras((1, 2)),
    "caracteres (3-5)": tfidf_caracteres,
    "palavras + caracteres": tfidf_combinado,
}
MODELOS = {
    "Regressão Logística": lambda: logreg(10),
    "SVM linear": lambda: LinearSVC(C=1.0),
    "Naive Bayes (Complement)": lambda: ComplementNB(alpha=0.3),
}


def pipeline(rep: str, modelo: str) -> Pipeline:
    return Pipeline([("tfidf", REPRESENTACOES[rep]()), ("clf", MODELOS[modelo]())])


def cv_repetida(seed=config.SEMENTE):
    return RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=seed)


def avaliar(estimador, X, y) -> dict:
    r = cross_validate(estimador, X, y, cv=cv_repetida(), scoring=SCORING, n_jobs=config.N_JOBS)
    return {"f1_macro": r["test_f1_macro"].mean(), "f1_macro_dp": r["test_f1_macro"].std(),
            "acuracia": r["test_acuracia"].mean(), "acuracia_dp": r["test_acuracia"].std()}


# --------------------------------------------------------------------------
# Modelo final: busca de hiperparâmetros
# --------------------------------------------------------------------------
def busca_hiperparametros(cv) -> GridSearchCV:
    pipe = Pipeline([("tfidf", tfidf_palavras()), ("clf", logreg())])
    grade = [
        {"tfidf": [tfidf_palavras((1, 1)), tfidf_palavras((1, 2)), tfidf_caracteres(),
                   tfidf_combinado()],
         "clf": [logreg()], PARAM_REG: valores_reg([1, 10, 100])},
        {"tfidf": [tfidf_palavras((1, 1)), tfidf_palavras((1, 2)), tfidf_caracteres(),
                   tfidf_combinado()],
         "clf": [LinearSVC()], "clf__C": [0.1, 1, 10]},
        {"tfidf": [tfidf_palavras((1, 1)), tfidf_palavras((1, 2))],
         "clf": [ComplementNB()], "clf__alpha": [0.1, 0.3, 1.0]},
    ]
    return GridSearchCV(pipe, grade, scoring="f1_macro", cv=cv, n_jobs=config.N_JOBS)


def descrever(pipe: Pipeline) -> str:
    tf, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    if isinstance(tf, FeatureUnion):
        rep = "palavras + caracteres"
    elif tf.analyzer == "char_wb":
        rep = "caracteres (3-5)"
    else:
        rep = f"palavras {tf.ngram_range}"
    p = clf.get_params()
    if isinstance(clf, LogisticRegression):
        hp = {"C": round(1 / p["alpha"], 3) if _USA_ALPHA else p["C"]}
    elif isinstance(clf, LinearSVC):
        hp = {"C": p["C"]}
    else:
        hp = {"alpha": p["alpha"]}
    return f"TF-IDF {rep} + {type(clf).__name__} {hp}"


def confianca(pipe: Pipeline, X) -> np.ndarray:
    """Probabilidade da classe prevista. Para o SVM (sem predict_proba), usa um
    softmax das margens: serve para ORDENAR a confiança, não é calibrado."""
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(X).max(axis=1)
    d = pipe.decision_function(X)
    e = np.exp(d - d.max(axis=1, keepdims=True))
    return (e / e.sum(axis=1, keepdims=True)).max(axis=1)


def termos_por_classe(pipe: Pipeline, n=8) -> dict[str, list[str]]:
    tf, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    nomes = tf.get_feature_names_out()
    pesos = clf.coef_ if hasattr(clf, "coef_") else clf.feature_log_prob_
    return {c: [nomes[i].split("__")[-1] for i in np.argsort(-pesos[k])[:n]]
            for k, c in enumerate(clf.classes_)}


# --------------------------------------------------------------------------
# Execução
# --------------------------------------------------------------------------
def executar(verbose: bool = True) -> pd.DataFrame:
    corpus = pd.read_json(config.ARQ_LIMPO_JSON)
    rot = corpus[corpus["categoria"].notna()].reset_index(drop=True)
    sem = corpus[corpus["categoria"].isna()].reset_index(drop=True)
    X, y = rot["texto_completo"], rot["categoria"]
    classes = sorted(y.unique())
    md = ["# Classificação de temas — resultados\n",
          f"Notícias rotuladas: **{len(rot)}** | sem categoria: **{len(sem)}**\n",
          "Distribuição das classes:\n", y.value_counts().to_frame("n").to_markdown(), ""]

    # 1) Comparação de representações x modelos (+ baselines) --------------
    linhas = []
    for nome, est in [("Baseline: classe mais frequente", DummyClassifier(strategy="most_frequent")),
                      ("Baseline: sorteio estratificado",
                       DummyClassifier(strategy="stratified", random_state=config.SEMENTE))]:
        linhas.append({"representação": "-", "modelo": nome, **avaliar(est, X, y)})
    for rep in REPRESENTACOES:
        for mod in MODELOS:
            linhas.append({"representação": f"TF-IDF {rep}", "modelo": mod,
                           **avaliar(pipeline(rep, mod), X, y)})

    # Bônus: embeddings da Etapa 2 como representação alternativa.
    if config.ARQ_EMBEDDINGS.exists():
        emb = np.load(config.ARQ_EMBEDDINGS)
        ids = json.loads(config.ARQ_EMBEDDINGS_IDS.read_text())
        pos = {i: k for k, i in enumerate(ids)}
        E = emb[[pos[i] for i in rot["id"]]]
        linhas.append({"representação": f"Embeddings ({config.MODELO_EMBEDDINGS})",
                       "modelo": "Regressão Logística",
                       **avaliar(logreg(10), E, y)})
    comp = pd.DataFrame(linhas).sort_values("f1_macro", ascending=False)
    md += [f"## 1. Comparação de modelos (CV estratificada {N_SPLITS} folds x {N_REPEATS} repetições)\n",
           "Média ± desvio-padrão entre os folds.\n",
           comp.assign(**{"F1-macro": comp.apply(lambda r: f"{r.f1_macro:.3f} ± {r.f1_macro_dp:.3f}", axis=1),
                          "Acurácia": comp.apply(lambda r: f"{r.acuracia:.3f} ± {r.acuracia_dp:.3f}", axis=1)})
           [["representação", "modelo", "F1-macro", "Acurácia"]].to_markdown(index=False), ""]

    # 2) Validação cruzada aninhada: estimativa honesta do procedimento ------
    #    (busca de hiperparâmetros refeita dentro de cada fold externo)
    externo = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=5, random_state=config.SEMENTE + 1)
    interno = StratifiedKFold(n_splits=3, shuffle=True, random_state=config.SEMENTE)
    aninhada = cross_validate(busca_hiperparametros(interno), X, y, cv=externo,
                              scoring=SCORING, n_jobs=config.N_JOBS)
    f1_an, ac_an = aninhada["test_f1_macro"], aninhada["test_acuracia"]
    md += ["## 2. Validação cruzada aninhada (estimativa sem viés de seleção)\n",
           f"Externa: {N_SPLITS} folds x 5 repetições; interna: 3 folds (GridSearchCV com "
           f"{sum(len(list(_expandir(g))) for g in busca_hiperparametros(interno).param_grid)} "
           "combinações).\n",
           f"- **F1-macro: {f1_an.mean():.3f} ± {f1_an.std():.3f}**",
           f"- **Acurácia: {ac_an.mean():.3f} ± {ac_an.std():.3f}**", ""]

    # 2b) Mesmo rigor para o bônus: embeddings com a busca de C refeita dentro
    #     de cada fold externo (comparação justa com o número do TF-IDF acima).
    if config.ARQ_EMBEDDINGS.exists():
        emb_all = np.load(config.ARQ_EMBEDDINGS)
        pos_all = {i: k for k, i in enumerate(json.loads(config.ARQ_EMBEDDINGS_IDS.read_text()))}
        E_rot = emb_all[[pos_all[i] for i in rot["id"]]]
        grade_emb = GridSearchCV(Pipeline([("clf", logreg())]),
                                 {PARAM_REG: valores_reg([0.1, 1, 10, 100])},
                                 scoring="f1_macro", cv=interno, n_jobs=config.N_JOBS)
        an_emb = cross_validate(grade_emb, E_rot, y, cv=externo, scoring=SCORING, n_jobs=config.N_JOBS)
        f1_emb, ac_emb = an_emb["test_f1_macro"], an_emb["test_acuracia"]
        md += [f"**Embeddings ({config.MODELO_EMBEDDINGS}) + Regressão Logística, mesma CV aninhada:**\n",
               f"- **F1-macro: {f1_emb.mean():.3f} ± {f1_emb.std():.3f}**",
               f"- **Acurácia: {ac_emb.mean():.3f} ± {ac_emb.std():.3f}**",
               f"- Diferença para o TF-IDF fold a fold (mesmos folds): F1 "
               f"{(f1_emb - f1_an).mean():+.3f}; embeddings melhores em "
               f"{(f1_emb > f1_an).sum()} de {len(f1_an)} folds, empate em {(f1_emb == f1_an).sum()}.", ""]

    # 3) Modelo final: hiperparâmetros escolhidos em todos os rotulados -----
    busca = busca_hiperparametros(cv_repetida()).fit(X, y)
    final = busca.best_estimator_
    md += ["## 3. Modelo final\n",
           f"Escolhido por GridSearchCV (CV repetida, F1-macro = {busca.best_score_:.3f}): "
           f"**{descrever(final)}**\n"]

    # 4) Análise de erros com previsões fora da amostra (leave-one-out) -----
    if hasattr(final, "predict_proba"):
        proba = cross_val_predict(clone(final), X, y, cv=LeaveOneOut(), n_jobs=config.N_JOBS,
                                  method="predict_proba")
        oof = np.array(final.classes_)[proba.argmax(axis=1)]
        conf_oof = proba.max(axis=1)
    else:
        oof = cross_val_predict(clone(final), X, y, cv=LeaveOneOut(), n_jobs=config.N_JOBS)
        conf_oof = None
    cm = pd.DataFrame(confusion_matrix(y, oof, labels=classes),
                      index=[f"real: {c}" for c in classes], columns=classes)
    cm.to_csv(config.RESULTADOS / "matriz_confusao.csv", encoding="utf-8")
    rel = pd.DataFrame(classification_report(y, oof, output_dict=True, zero_division=0)).T
    erros = rot.assign(prevista=oof)[lambda d: d["categoria"] != d["prevista"]]
    md += ["## 4. Análise de erros (previsões leave-one-out do modelo final)\n",
           f"Acurácia LOO: {accuracy_score(y, oof):.3f} | F1-macro LOO: "
           f"{f1_score(y, oof, average='macro'):.3f}\n",
           "### Matriz de confusão (linhas = real, colunas = previsto)\n", cm.to_markdown(), "",
           "### Métricas por classe\n", rel.round(3).to_markdown(), "",
           *(_tabela_confianca(conf_oof, oof == y.values) if conf_oof is not None else []),
           f"### Notícias classificadas errado ({len(erros)})\n",
           erros[["id", "titulo", "categoria", "prevista"]]
           .rename(columns={"categoria": "real"}).to_markdown(index=False), "",
           "### Termos com maior peso por classe (modelo final)\n"]
    md += [f"- **{c}**: {', '.join(t)}" for c, t in termos_por_classe(final).items()] + [""]

    # 5) Previsões para as notícias sem categoria ---------------------------
    prev = pd.DataFrame({"id": sem["id"], "titulo": sem["titulo"],
                         "categoria_prevista": final.predict(sem["texto_completo"]),
                         "confianca": confianca(final, sem["texto_completo"]).round(3)})
    if config.ARQ_EMBEDDINGS.exists():
        clf_emb = logreg(10).fit(E, y)
        prev["previsao_embeddings"] = clf_emb.predict(emb[[pos[i] for i in sem["id"]]])
        prev["modelos_concordam"] = prev["categoria_prevista"] == prev["previsao_embeddings"]
    prev[["id", "categoria_prevista", "confianca"]].to_csv(config.ARQ_PREVISOES, index=False,
                                                         encoding="utf-8")
    md += ["## 5. Previsões para as notícias sem categoria\n", prev.to_markdown(index=False), ""]

    (config.RESULTADOS / "classificacao.md").write_text("\n".join(md), encoding="utf-8")

    # Versão estruturada dos resultados, usada pela página de apresentação.
    resumo = {
        "comparacao": comp.round(4).to_dict(orient="records"),
        "aninhada_tfidf": {"f1": float(f1_an.mean()), "f1_dp": float(f1_an.std()),
                           "acuracia": float(ac_an.mean()), "acuracia_dp": float(ac_an.std()),
                           "folds_f1": [float(v) for v in f1_an]},
        "aninhada_embeddings": None,
        "modelo_final": descrever(final), "melhor_score_grade": float(busca.best_score_),
        "loo": {"acuracia": float(accuracy_score(y, oof)),
                "f1": float(f1_score(y, oof, average="macro"))},
        "classes": classes,
        "matriz": [[[int(i) for i in rot.loc[(y == r) & (oof == c), "id"]] for c in classes]
                   for r in classes],
        "por_classe": {c: {k: float(rel.loc[c, k]) for k in ("precision", "recall", "f1-score")}
                       for c in classes},
        "confianca_oof": ([{"id": int(i), "confianca": float(c), "acerto": bool(a)}
                           for i, c, a in zip(rot["id"], conf_oof, oof == y.values)]
                          if conf_oof is not None else []),
        "termos": termos_por_classe(final),
        "previsoes": prev.to_dict(orient="records"),
    }
    if config.ARQ_EMBEDDINGS.exists():
        resumo["aninhada_embeddings"] = {"f1": float(f1_emb.mean()), "f1_dp": float(f1_emb.std()),
                                         "acuracia": float(ac_emb.mean()),
                                         "folds_f1": [float(v) for v in f1_emb]}
    (config.RESULTADOS / "classificacao.json").write_text(
        json.dumps(resumo, ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8")
    if verbose:
        print("\n[Etapa 4] Comparação (F1-macro médio na CV repetida):")
        print(comp[["representação", "modelo", "f1_macro", "acuracia"]].round(3).to_string(index=False))
        print(f"  CV aninhada: F1-macro {f1_an.mean():.3f} ± {f1_an.std():.3f} | "
              f"acurácia {ac_an.mean():.3f} ± {ac_an.std():.3f}")
        if config.ARQ_EMBEDDINGS.exists():
            print(f"  CV aninhada (embeddings): F1-macro {f1_emb.mean():.3f} ± {f1_emb.std():.3f} | "
                  f"melhor que TF-IDF em {(f1_emb > f1_an).sum()}/{len(f1_an)} folds")
        print(f"  Modelo final: {descrever(final)}")
        print(f"  LOO: acurácia {accuracy_score(y, oof):.3f}, {len(erros)} erros")
        print(prev.drop(columns="titulo").to_string(index=False))
    return prev


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def _tabela_confianca(conf: np.ndarray, acerto: np.ndarray) -> list[str]:
    """A probabilidade prevista separa acertos de erros? (fora da amostra)"""
    linhas = ["### Acurácia por faixa de confiança (leave-one-out)\n",
              f"Confiança média nos acertos: {conf[acerto].mean():.3f} | "
              f"nos erros: {conf[~acerto].mean():.3f}\n",
              "| confiança mínima | n notícias | acurácia |", "|---|---|---|"]
    for t in (0.0, 0.25, 0.30):
        m = conf >= t
        linhas.append(f"| {t:.2f} | {m.sum()} | {acerto[m].mean():.3f} |")
    return linhas + [""]


def _expandir(grade: dict):
    from sklearn.model_selection import ParameterGrid
    return ParameterGrid(grade)


if __name__ == "__main__":
    executar()

"""Pré-processamento leve usado pelas representações lexicais (TF-IDF).

Os embeddings (Etapa 2) recebem o texto limpo *sem* essas transformações:
modelos de linguagem se beneficiam de acentos, maiúsculas e stopwords.
"""
import re
import unicodedata
import warnings

# Este módulo é importado também pelos processos paralelos do joblib (ao
# desserializar o TfidfVectorizer), então o filtro abaixo vale neles. Ele
# silencia um aviso interno e inofensivo do scikit-learn >= 1.10.
warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")

# Lista de stopwords do português (baseada na lista do NLTK), embutida aqui para
# evitar downloads extras na hora de rodar o projeto. Já sem acentos, pois o
# pré-processamento remove acentos antes da tokenização.
STOPWORDS_PT = frozenset("""
a ao aos aquela aquelas aquele aqueles aquilo as ate com como da das de dela delas dele deles
depois do dos e ela elas ele eles em entre era eram essa essas esse esses esta estas este estes
eu foi fomos for foram fosse fossem fui ha isso isto ja la lhe lhes mais mas me mesmo meu meus
minha minhas muito na nas nao nem no nos nossa nossas nosso nossos num numa o os ou para pela
pelas pelo pelos por qual quando que quem se sem ser sera seu seus so sua suas tambem te tem
tinha tu tua tuas um uma umas uns voce voces vos ainda apos ano anos mes segundo cerca sobre
ate pelo esta estao foi sao seja sido tendo ter teve tinha via contra desde enquanto onde
""".split())


def remover_acentos(texto: str) -> str:
    nfkd = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def preprocessar(texto: str) -> str:
    """minúsculas, sem acentos, sem números e sem pontuação."""
    texto = remover_acentos(texto.lower())
    texto = re.sub(r"\d+([.,]\d+)*", " ", texto)  # números (valores, datas, %)
    texto = re.sub(r"[^\w\s-]|_", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def tokenizar(texto: str) -> list[str]:
    """Tokenizador para o TfidfVectorizer: remove stopwords e tokens de 1 letra."""
    return [t for t in re.findall(r"[a-z][a-z-]+", texto) if t not in STOPWORDS_PT]

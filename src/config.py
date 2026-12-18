"""Caminhos e parâmetros compartilhados por todas as etapas."""
import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DADOS = RAIZ / "dados"
RESULTADOS = RAIZ / "resultados"

ARQ_BRUTO = DADOS / "noticias_brutas.json"
ARQ_LIMPO_JSON = DADOS / "noticias_limpas.json"
ARQ_LIMPO_CSV = DADOS / "noticias_limpas.csv"
ARQ_DESCARTES = DADOS / "registros_descartados.json"
ARQ_EMBEDDINGS = DADOS / "embeddings.npy"
ARQ_EMBEDDINGS_IDS = DADOS / "embeddings_ids.json"
ARQ_PREVISOES = RAIZ / "previsoes.csv"

# Modelo de embeddings (Etapa 2). Ver README para a justificativa.
MODELO_EMBEDDINGS = "intfloat/multilingual-e5-base"
# A família E5 foi treinada com prefixos que distinguem consulta de documento.
PREFIXO_CONSULTA = "query: "
PREFIXO_DOCUMENTO = "passage: "

SEMENTE = 42

QUERIES_OBRIGATORIAS = [
    "déficit fiscal e endividamento do governo",
    "queda da atividade industrial",
    "valorização do dólar e impacto nas exportações",
]
# Queries extras escolhidas para testar o motor (comentadas no README).
QUERIES_EXTRAS = [
    "aumento do custo de vida das famílias",
    "sondagens de confiança da FGV",
]

# Processos paralelos na validação cruzada (Etapa 4). O padrão é baixo para não
# esgotar a memória em máquinas modestas ou no WSL; use N_JOBS=-1 para todos os núcleos.
N_JOBS = int(os.environ.get("N_JOBS", "2"))

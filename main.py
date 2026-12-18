"""Executa o pipeline completo do desafio, da limpeza às previsões.

    python main.py                 # etapas 1 a 4
    python main.py --sem-embeddings  # só etapas 1 e 4 (sem baixar o modelo)
"""
import argparse
import time

from src import config, etapa1_limpeza, etapa4_classificacao


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sem-embeddings", action="store_true",
                        help="pula as etapas 2 e 3 (útil sem internet para baixar o modelo)")
    args = parser.parse_args()
    config.RESULTADOS.mkdir(exist_ok=True)
    t0 = time.time()

    etapa1_limpeza.executar()
    if not args.sem_embeddings:
        from src import etapa2_embeddings, etapa3_busca
        etapa2_embeddings.executar()
        etapa3_busca.executar()
        from src import avaliacao_busca
        avaliacao_busca.executar()
        etapa2_embeddings.liberar_modelo()
    etapa4_classificacao.executar()
    from src import gerar_pagina
    gerar_pagina.executar()

    print(f"\nPipeline concluído em {time.time() - t0:.0f}s. Resultados em "
          f"'{config.RESULTADOS.name}/' e previsões em '{config.ARQ_PREVISOES.name}'.")


if __name__ == "__main__":
    main()

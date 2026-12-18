# Avaliação quantitativa da busca

12 consultas com relevância anotada manualmente (ver `src/avaliacao_busca.py`).

## Todas as consultas

| método                   |   P@3 |   MRR |   nDCG@5 |
|:-------------------------|------:|------:|---------:|
| TF-IDF                   | 0.667 | 0.881 |    0.701 |
| BM25                     | 0.639 | 0.881 |    0.689 |
| Semântica (E5)           | 0.833 | 1     |    0.85  |
| Híbrida (E5 + BM25, RRF) | 0.722 | 0.944 |    0.735 |

## Só as 7 consultas novas (escritas depois, várias paráfrases)

| método                   |   P@3 |   MRR |   nDCG@5 |
|:-------------------------|------:|------:|---------:|
| TF-IDF                   | 0.571 | 0.795 |    0.654 |
| BM25                     | 0.524 | 0.795 |    0.646 |
| Semântica (E5)           | 0.762 | 1     |    0.818 |
| Híbrida (E5 + BM25, RRF) | 0.619 | 0.905 |    0.723 |

## nDCG@5 por consulta

| consulta                                       |   TF-IDF |   BM25 |   Semântica (E5) |   Híbrida (E5 + BM25, RRF) |
|:-----------------------------------------------|---------:|-------:|-----------------:|---------------------------:|
| déficit fiscal e endividamento do governo      |     0.84 |   0.75 |             0.85 |                       0.7  |
| queda da atividade industrial                  |     0.93 |   0.93 |             1    |                       0.96 |
| valorização do dólar e impacto nas exportações |     0.94 |   0.94 |             0.87 |                       1    |
| aumento do custo de vida das famílias          |     0.19 |   0.19 |             0.87 |                       0.2  |
| sondagens de confiança da FGV                  |     0.94 |   0.94 |             0.89 |                       0.9  |
| decisões do Copom sobre a taxa básica de juros |     0.78 |   0.78 |             0.96 |                       0.96 |
| geração de empregos com carteira assinada      |     0.67 |   0.67 |             0.85 |                       0.84 |
| pessoas sem trabalho                           |     0.83 |   0.8  |             0.51 |                       0.7  |
| comércio exterior com a China                  |     0.57 |   0.57 |             0.95 |                       0.91 |
| preço da comida                                |     0    |   0    |             0.97 |                       0.13 |
| reforma dos impostos                           |     1    |   1    |             0.96 |                       1    |
| Banco Central intervém no mercado de câmbio    |     0.74 |   0.71 |             0.52 |                       0.52 |

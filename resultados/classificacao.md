# Classificação de temas — resultados

Notícias rotuladas: **48** | sem categoria: **12**

Distribuição das classes:

| categoria              |   n |
|:-----------------------|----:|
| Contas Públicas        |   8 |
| Mercado de Trabalho    |   8 |
| Política Monetária     |   8 |
| Setor Externo e Câmbio |   8 |
| Inflação               |   8 |
| Atividade Econômica    |   8 |

## 1. Comparação de modelos (CV estratificada 4 folds x 25 repetições)

Média ± desvio-padrão entre os folds.

| representação                              | modelo                          | F1-macro      | Acurácia      |
|:-------------------------------------------|:--------------------------------|:--------------|:--------------|
| Embeddings (intfloat/multilingual-e5-base) | Regressão Logística             | 0.908 ± 0.092 | 0.915 ± 0.083 |
| TF-IDF palavras + caracteres               | Naive Bayes (Complement)        | 0.817 ± 0.106 | 0.830 ± 0.098 |
| TF-IDF caracteres (3-5)                    | Naive Bayes (Complement)        | 0.811 ± 0.118 | 0.827 ± 0.103 |
| TF-IDF palavras + caracteres               | Regressão Logística             | 0.801 ± 0.108 | 0.816 ± 0.100 |
| TF-IDF palavras (1-2-gramas)               | Regressão Logística             | 0.793 ± 0.102 | 0.807 ± 0.096 |
| TF-IDF palavras (1-grama)                  | Regressão Logística             | 0.790 ± 0.101 | 0.802 ± 0.096 |
| TF-IDF palavras + caracteres               | SVM linear                      | 0.790 ± 0.112 | 0.805 ± 0.103 |
| TF-IDF caracteres (3-5)                    | Regressão Logística             | 0.788 ± 0.119 | 0.805 ± 0.105 |
| TF-IDF palavras (1-2-gramas)               | Naive Bayes (Complement)        | 0.786 ± 0.110 | 0.801 ± 0.105 |
| TF-IDF palavras (1-2-gramas)               | SVM linear                      | 0.786 ± 0.105 | 0.801 ± 0.098 |
| TF-IDF caracteres (3-5)                    | SVM linear                      | 0.784 ± 0.121 | 0.802 ± 0.106 |
| TF-IDF palavras (1-grama)                  | Naive Bayes (Complement)        | 0.779 ± 0.110 | 0.793 ± 0.103 |
| TF-IDF palavras (1-grama)                  | SVM linear                      | 0.775 ± 0.106 | 0.791 ± 0.099 |
| -                                          | Baseline: sorteio estratificado | 0.142 ± 0.098 | 0.151 ± 0.100 |
| -                                          | Baseline: classe mais frequente | 0.048 ± 0.000 | 0.167 ± 0.000 |

## 2. Validação cruzada aninhada (estimativa sem viés de seleção)

Externa: 4 folds x 5 repetições; interna: 3 folds (GridSearchCV com 30 combinações).

- **F1-macro: 0.761 ± 0.116**
- **Acurácia: 0.783 ± 0.107**

**Embeddings (intfloat/multilingual-e5-base) + Regressão Logística, mesma CV aninhada:**

- **F1-macro: 0.873 ± 0.095**
- **Acurácia: 0.883 ± 0.085**
- Diferença para o TF-IDF fold a fold (mesmos folds): F1 +0.112; embeddings melhores em 15 de 20 folds, empate em 4.

## 3. Modelo final

Escolhido por GridSearchCV (CV repetida, F1-macro = 0.811): **TF-IDF palavras + caracteres + LogisticRegression {'C': 1.0}**

## 4. Análise de erros (previsões leave-one-out do modelo final)

Acurácia LOO: 0.708 | F1-macro LOO: 0.702

### Matriz de confusão (linhas = real, colunas = previsto)

|                              |   Atividade Econômica |   Contas Públicas |   Inflação |   Mercado de Trabalho |   Política Monetária |   Setor Externo e Câmbio |
|:-----------------------------|----------------------:|------------------:|-----------:|----------------------:|---------------------:|-------------------------:|
| real: Atividade Econômica    |                     3 |                 1 |          1 |                     2 |                    1 |                        0 |
| real: Contas Públicas        |                     1 |                 6 |          0 |                     1 |                    0 |                        0 |
| real: Inflação               |                     1 |                 0 |          6 |                     1 |                    0 |                        0 |
| real: Mercado de Trabalho    |                     0 |                 0 |          1 |                     7 |                    0 |                        0 |
| real: Política Monetária     |                     0 |                 1 |          0 |                     0 |                    7 |                        0 |
| real: Setor Externo e Câmbio |                     1 |                 1 |          0 |                     0 |                    1 |                        5 |

### Métricas por classe

|                        |   precision |   recall |   f1-score |   support |
|:-----------------------|------------:|---------:|-----------:|----------:|
| Atividade Econômica    |       0.5   |    0.375 |      0.429 |     8     |
| Contas Públicas        |       0.667 |    0.75  |      0.706 |     8     |
| Inflação               |       0.75  |    0.75  |      0.75  |     8     |
| Mercado de Trabalho    |       0.636 |    0.875 |      0.737 |     8     |
| Política Monetária     |       0.778 |    0.875 |      0.824 |     8     |
| Setor Externo e Câmbio |       1     |    0.625 |      0.769 |     8     |
| accuracy               |       0.708 |    0.708 |      0.708 |     0.708 |
| macro avg              |       0.722 |    0.708 |      0.702 |    48     |
| weighted avg           |       0.722 |    0.708 |      0.702 |    48     |

### Acurácia por faixa de confiança (leave-one-out)

Confiança média nos acertos: 0.286 | nos erros: 0.219

| confiança mínima | n notícias | acurácia |
|---|---|---|
| 0.00 | 48 | 0.708 |
| 0.25 | 27 | 0.926 |
| 0.30 | 11 | 1.000 |

### Notícias classificadas errado (14)

|   id | titulo                                                                                  | real                   | prevista            |
|-----:|:----------------------------------------------------------------------------------------|:-----------------------|:--------------------|
|    6 | Real tem a maior desvalorização entre moedas emergentes em 2024                         | Setor Externo e Câmbio | Política Monetária  |
|    8 | Expectativa de inflação dos consumidores recua em setembro, aponta sondagem             | Inflação               | Atividade Econômica |
|   11 | Banco Central ajusta regras de depósito compulsório sobre depósitos à vista             | Política Monetária     | Contas Públicas     |
|   20 | Inflação de serviços segue resistente e preocupa analistas                              | Inflação               | Mercado de Trabalho |
|   23 | Reajustes salariais em negociações coletivas superam a inflação pelo décimo mês seguido | Mercado de Trabalho    | Inflação            |
|   25 | Arrecadação federal bate recorde para o mês de julho e soma R$ 201 bilhões              | Contas Públicas        | Mercado de Trabalho |
|   34 | Safra recorde de soja eleva a projeção de crescimento do PIB agropecuário               | Atividade Econômica    | Contas Públicas     |
|   35 | Câmara aprova regulamentação da reforma tributária e define alíquota de referência      | Contas Públicas        | Atividade Econômica |
|   38 | Importações de bens de capital caem 5% e refletem juros elevados                        | Setor Externo e Câmbio | Atividade Econômica |
|   43 | IBC-Br indica expansão de 0,3% da atividade econômica em setembro                       | Atividade Econômica    | Política Monetária  |
|   44 | Taxa de investimento atinge 17,8% do PIB e acende otimismo sobre a oferta               | Atividade Econômica    | Mercado de Trabalho |
|   48 | Produção industrial recua 0,9% em abril e interrompe sequência de altas                 | Atividade Econômica    | Inflação            |
|   50 | Déficit em transações correntes soma US$ 3,9 bilhões em setembro                        | Setor Externo e Câmbio | Contas Públicas     |
|   55 | Volume de serviços sobe 0,5% em agosto e atinge patamar recorde                         | Atividade Econômica    | Mercado de Trabalho |

### Termos com maior peso por classe (modelo final)

- **Atividade Econômica**: pib, industria, capacidade, trimestre, nivel, producao, cresceu, instalada
- **Contas Públicas**: primario, deficit, governo, despesas, bilhoes, arrecadacao, tesouro, federal
- **Inflação**: precos, indice, inflacao, consumidor, consumidores, alimentos, alta, ipca
- **Mercado de Trabalho**: vagas, trabalho, trabalhadores, formais, caged, mil, salariais, saldo
- **Política Monetária**: selic, copom, expectativas, monetaria, banco, politica, central, ciclo
- **Setor Externo e Câmbio**: us, bilhoes, pais, importacoes, principais, exportacoes, direto, acumulado

## 5. Previsões para as notícias sem categoria

|   id | titulo                                                                                | categoria_prevista     |   confianca | previsao_embeddings    | modelos_concordam   |
|-----:|:--------------------------------------------------------------------------------------|:-----------------------|------------:|:-----------------------|:--------------------|
|    4 | Vendas no varejo avançam 0,7% em julho com impulso do comércio de supermercados       | Atividade Econômica    |       0.222 | Inflação               | False               |
|   16 | Juros futuros sobem após fala de dirigente do Banco Central                           | Política Monetária     |       0.423 | Política Monetária     | True                |
|   22 | Dólar fecha acima de R$ 5,50 com aversão a risco no exterior                          | Setor Externo e Câmbio |       0.305 | Setor Externo e Câmbio | True                |
|   27 | Tesouro capta R$ 31 bilhões em leilão de títulos públicos com alta nas taxas          | Contas Públicas        |       0.288 | Contas Públicas        | True                |
|   29 | Número de trabalhadores por aplicativo passa de 1,7 milhão, aponta IBGE               | Mercado de Trabalho    |       0.378 | Mercado de Trabalho    | True                |
|   31 | Confiança do comércio cai pelo segundo mês seguido, aponta sondagem                   | Inflação               |       0.233 | Inflação               | True                |
|   33 | Taxa de desocupação cai para 6,6% no trimestre encerrado em abril                     | Mercado de Trabalho    |       0.351 | Mercado de Trabalho    | True                |
|   37 | Fed mantém juros nos EUA e Copom avalia impacto sobre a política monetária brasileira | Política Monetária     |       0.377 | Política Monetária     | True                |
|   41 | INCC-M sobe 0,62% e custo da construção reflete reajuste da mão de obra               | Inflação               |       0.304 | Inflação               | True                |
|   42 | IPA agropecuário recua e reduz pressão sobre os preços ao consumidor                  | Inflação               |       0.326 | Inflação               | True                |
|   60 | Dívida bruta do governo geral sobe para 78,1% do PIB                                  | Contas Públicas        |       0.282 | Contas Públicas        | True                |
|   61 | Banco Central faz leilão de linha de US$ 2 bilhões para conter volatilidade do câmbio | Setor Externo e Câmbio |       0.253 | Política Monetária     | False               |

# Desafio Técnico — Estágio em Ciência de Dados (FGV IBRE)

Mini motor de busca semântico e classificador de temas para notícias econômicas.

[![CI](https://github.com/Lucas-Romano-Pacheco/desafio-ciencia-de-dados-ibre/actions/workflows/ci.yml/badge.svg)](https://github.com/Lucas-Romano-Pacheco/desafio-ciencia-de-dados-ibre/actions/workflows/ci.yml)

**Além do pedido:** a busca é avaliada com números (12 consultas com relevância anotada, MRR e
nDCG) e comparada com BM25 e com uma busca híbrida; o pipeline gera uma **página interativa de
resultados** (`docs/index.html`, publicada no GitHub Pages) e há testes automáticos que rodam no
GitHub Actions a cada push.

**👉 Página de resultados: [lucas-romano-pacheco.github.io/desafio-ciencia-de-dados-ibre](https://lucas-romano-pacheco.github.io/desafio-ciencia-de-dados-ibre/)** (abre no navegador,
sem instalar nada: compare o texto antes e depois da limpeza, teste a busca, explore a matriz de
confusão e as previsões).

```
                                          ┌─→ Etapa 2: Embeddings ─→ Etapa 3: Busca semântica
noticias_brutas.json → Etapa 1: Limpeza ──┤
                                          └─→ Etapa 4: Classificação de temas (TF-IDF)
```

**Resumo dos resultados**

| Etapa | Resultado |
|---|---|
| 1. Limpeza | 63 registros → **60 notícias limpas** (2 duplicatas e 1 registro vazio removidos; 135 linhas de boilerplate retiradas) |
| 2. Embeddings | `intfloat/multilingual-e5-base` (768 dimensões, roda em CPU, sem chave de API) |
| 3. Busca | top-3 por similaridade de cosseno; resultados em [`resultados/busca.md`](resultados/busca.md) |
| 4. Classificação | TF-IDF (palavras + n-gramas de caracteres) + Regressão Logística. **F1-macro 0,76 ± 0,12** em validação cruzada aninhada (baseline: 0,14) |
| Bônus | Embeddings E5 + Regressão Logística: **F1-macro 0,87 ± 0,10** na mesma CV aninhada (melhor que o TF-IDF em 15 de 20 folds) |
| Extra: avaliação da busca | 12 consultas anotadas: a semântica vence TF-IDF, BM25 e a híbrida (**nDCG@5 0,85** contra 0,70 do TF-IDF) |
| Extra: página e testes | Página estática interativa gerada pelo pipeline (GitHub Pages); testes `pytest` + CI no GitHub Actions |

---

## Como rodar

Requer Python 3.10+.

```bash
git clone https://github.com/lucas-romano-pacheco/desafio-ciencia-de-dados-ibre.git
cd desafio-ciencia-de-dados-ibre
python -m venv .venv
# Linux/macOS: source .venv/bin/activate   |   Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # opcional, recomendado
pip install -r requirements.txt
python main.py
```

A linha do `torch` é opcional: ela instala a versão só para CPU (~200 MB). Sem ela, o `pip` no Linux
baixa a versão com CUDA, que traz vários GB de bibliotecas NVIDIA que este projeto não usa.

Na primeira execução o modelo de embeddings (~1 GB) é baixado do Hugging Face Hub
(público, sem token) e fica em cache. O pipeline completo leva de 3 a 10 minutos em CPU, quase todo na validação cruzada da Etapa 4. O número de processos paralelos da
validação cruzada é 2 por padrão, para não pesar em máquinas com pouca memória (como WSL); para usar
mais núcleos, defina a variável de ambiente `N_JOBS` (ex.: `N_JOBS=-1 python main.py`).

Outros comandos úteis:

```bash
python main.py --sem-embeddings                 # só etapas 1 e 4 (não baixa o modelo)
python -m src.etapa3_busca "sua consulta aqui"  # busca livre no corpus
python -m src.etapa1_limpeza                    # qualquer etapa pode rodar isoladamente
python -m src.gerar_pagina                      # só regenera a página docs/index.html
pytest -q                                       # testes (rode main.py antes)
```

Os resultados são determinísticos (sementes fixas).

## Estrutura

```
├── main.py                       # roda as 4 etapas em sequência
├── docs/                         # página de resultados (gerada; servida pelo GitHub Pages)
│   ├── index.html
│   └── vendor/                   # GSAP, copiado de src/pagina_assets (sem CDN)
├── requirements.txt
├── previsoes.csv                 # Etapa 4: id, categoria_prevista, confianca
├── dados/
│   ├── noticias_brutas.json      # dado original
│   ├── noticias_limpas.json/.csv # Etapa 1: corpus limpo
│   └── registros_descartados.json# Etapa 1: o que foi removido e por quê
├── resultados/
│   ├── busca.md                  # Etapa 3: top-3 de cada query (semântica x TF-IDF)
│   ├── avaliacao_busca.md        # Extra: métricas da busca por método e por consulta
│   ├── classificacao.md          # Etapa 4: métricas, matriz de confusão, erros
│   └── matriz_confusao.csv
└── src/
    ├── config.py                 # caminhos, modelo, queries
    ├── texto.py                  # pré-processamento para TF-IDF (stopwords, acentos)
    ├── etapa1_limpeza.py
    ├── etapa2_embeddings.py
    ├── etapa3_busca.py           # busca semântica, TF-IDF, BM25 e híbrida
    ├── avaliacao_busca.py        # Extra: consultas anotadas + métricas
    ├── gerar_pagina.py           # Extra: monta docs/index.html com os resultados
    ├── pagina_template.html      # HTML/CSS/JS da página
    ├── pagina_assets/            # fontes e GSAP servidos localmente (licenças em LICENCAS.md)
    └── etapa4_classificacao.py
├── tests/                        # pytest: limpeza, previsões, métricas, página
└── .github/workflows/ci.yml      # CI: roda pipeline + testes a cada push (ver "Testes e CI/CD")
```

Os embeddings (`dados/embeddings.npy`) não são versionados: são gerados pela Etapa 2.

---

## Etapa 1 — Limpeza e tratamento de texto

### O que encontrei nos dados

Inspecionei os 63 registros antes de escrever o código. Os problemas foram:

1. **HTML misturado ao texto**: `<p>`, `<br/>`, `<div>`, `<span>`, `<strong>`, `<em>`, `<a>`.
   Tags inline aparecem no meio de frases (`dados do <strong>Caged</strong>.`).
2. **Código e comentários**: 11 blocos `<script>` de analytics e 12 comentários
   `<!-- espaço de publicidade -->`.
3. **Entidades HTML em dois formatos**, misturadas com acentos já em Unicode no mesmo arquivo:
   nomeadas (`&ccedil;`, `&atilde;`) e numéricas (`&#231;`, `&#227;`), além de 81 `&nbsp;`.
4. **Espaços múltiplos e quebras de linha** espúrias.
5. **Boilerplate de portal** em praticamente todas as notícias:
   - cabeçalhos de data em 7 formatos diferentes (`Por Redação | 1 de novembro de 2024`,
     `Atualizado em 2024-09-27 16:50:00`, `[20/03/2024 14:40]`, `28/10/2024 - 21h00 | Economia`...);
   - `Leia também: ...` com o título de **outra** matéria;
   - `Fonte: ...`, `Publicidade`, `Receba as notícias no seu e-mail`, `Compartilhe: Facebook | X ...`,
     `Todos os direitos reservados...`.
6. **Duplicatas**: as notícias 52 e 32 são republicações (`fonte: "Replicado de ..."`) das notícias 9 e 55.
7. **Registro sem conteúdo**: id 47, título "Nota curta", texto "Dólar.", fonte "Desconhecida", sem categoria.

### Decisões

| Problema | Tratamento | Por quê |
|---|---|---|
| Scripts e comentários | removidos com o conteúdo | não são texto da notícia |
| Tags de bloco (`p`, `br`, `div`) | viram quebra de parágrafo | preserva os limites para o filtro de boilerplate |
| Tags inline (`strong`, `em`, `a`, `span`) | removidas sem inserir espaço | não quebrar frases como "do Caged." |
| Entidades | `html.unescape` + normalização Unicode NFC | resolve os dois formatos de uma vez; NFC evita que "ç" composto e decomposto sejam strings diferentes |
| Boilerplate | removido linha a linha com regex ancoradas no início da linha | é ruído comum a todas as notícias |
| Duplicatas | mantida a publicação original (não replicada) | ver abaixo |
| id 47 | descartado (menos de 10 palavras) | não há conteúdo para buscar nem classificar |

Duas decisões merecem destaque:

- **O "Leia também" não é só ruído: ele contamina o conteúdo.** O link mais comum é
  *"Dólar tem semana de forte oscilação com o cenário externo"*, presente em 10 notícias de
  inflação, juros, emprego e contas públicas. Se ficasse no texto, uma busca por "dólar"
  traria essas notícias e o classificador aprenderia que "dólar" aparece em qualquer tema.
- **Duplicatas vazariam informação na avaliação.** Se uma cópia fica no treino e a outra
  no teste da validação cruzada, o modelo "acerta" porque já viu o texto. Na busca, a mesma
  matéria ocuparia duas posições do top-3. A detecção é por título normalizado; também
  verifiquei a similaridade TF-IDF entre todos os pares de textos (maior valor restante: 0,37),
  então não há quase-duplicatas com título diferente.

Os campos de metadados (`data`, `fonte`) estavam consistentes; da fonte só retirei o prefixo
"Replicado de" (guardado na coluna booleana `replicado`). Cada registro limpo tem `texto` (corpo
limpo) e `texto_completo` (título + corpo), que é o que os modelos usam, já que o título é o
resumo mais denso da notícia. As notícias limpas têm entre 45 e 75 palavras (mediana 60).

O que é removido fica registrado em `dados/registros_descartados.json`, e a etapa imprime um
resumo das linhas de boilerplate retiradas, para que a limpeza seja auditável.

---

## Etapa 2 — Embeddings

**Modelo escolhido: [`intfloat/multilingual-e5-base`](https://huggingface.co/intfloat/multilingual-e5-base)**

- **Português**: é multilíngue (o corpus é todo em português). Modelos como `all-MiniLM-L6-v2`
  foram treinados quase só em inglês.
- **Feito para busca**: a família E5 foi treinada para recuperação *assimétrica*, ou seja, uma
  consulta curta contra documentos mais longos, que é exatamente a Etapa 3. Ela usa prefixos
  distintos (`query:` para a consulta e `passage:` para os documentos), que o código aplica.
  O `paraphrase-multilingual-MiniLM-L12-v2`, alternativa popular, foi treinado para similaridade
  entre frases parecidas (simétrica) e costuma ir pior em recuperação.
- **Tamanho adequado**: 278 M de parâmetros, roda em CPU em segundos para 60 textos, sem GPU,
  sem API paga e sem chave. O `BAAI/bge-m3` seria um pouco melhor, mas tem o dobro do tamanho
  (~2,2 GB), o que pesa para quem vai avaliar o projeto.
- **Sem truncamento**: os textos têm até ~75 palavras, bem abaixo do limite de 512 tokens do modelo.

Os vetores são normalizados (norma L2 = 1), então o produto interno já é a similaridade de cosseno.
Embeddings usam o texto limpo **sem** remover acentos ou stopwords: o modelo foi treinado com
texto natural e se beneficia dele. O nome do modelo fica em `src/config.py` e pode ser trocado.

---

## Etapa 3 — Motor de busca semântico

A consulta é codificada com o mesmo modelo e comparada a todos os documentos por similaridade de
cosseno. Com 60 documentos a busca exata é instantânea; um índice aproximado (FAISS etc.) só faria
sentido com milhares de documentos. Para cada query também calculo o top-3 de uma busca lexical
TF-IDF, como referência para mostrar onde os embeddings acrescentam valor.

Saída obtida com `python main.py` (scores de cosseno; tabelas completas, com o baseline TF-IDF, em
`resultados/busca.md`):

**"déficit fiscal e endividamento do governo"**

| # | id | score | título | TF-IDF (comparação) |
|---|---|---|---|---|
| 1 | 57 | 0,859 | Governo bloqueia R$ 15 bilhões do Orçamento para cumprir meta fiscal | 40 |
| 2 | 40 | 0,855 | Governo central tem déficit primário de R$ 18,4 bilhões em maio | 57 |
| 3 | 39 | 0,852 | Projeção de déficit primário para 2025 sobe para 0,7% do PIB | 39 |

Os três são de Contas Públicas e relevantes; os dois métodos concordam. Faltou o lado do
*endividamento*: "Dívida bruta do governo geral sobe para 78,1% do PIB" (id 60) e "Despesa com juros
da dívida pública" (id 1) seriam respostas igualmente boas e ficaram logo abaixo do top-3.

**"queda da atividade industrial"**

| # | id | score | título | TF-IDF (comparação) |
|---|---|---|---|---|
| 1 | 48 | 0,885 | Produção industrial recua 0,9% em abril e interrompe sequência de altas | 48 |
| 2 | 63 | 0,874 | Indústria fecha vagas em dois meses seguidos, mostram dados do Caged | 43 |
| 3 | 42 | 0,850 | IPA agropecuário recua e reduz pressão sobre os preços ao consumidor | 38 |

O 1º lugar é a resposta exata ("queda" ≈ "recua", sem palavra em comum além de "industrial").
O 2º é um bom acerto semântico: fala de fechamento de vagas *na indústria* (tema Mercado de Trabalho),
algo que a busca lexical não encontra. O 3º é um **erro**: o IPA agropecuário não tem relação com
indústria; o modelo se apoiou na ideia de "recuo". O TF-IDF erra de outro jeito: traz o IBC-Br
(atividade em *expansão*) só pela palavra "atividade".

**"valorização do dólar e impacto nas exportações"**

| # | id | score | título | TF-IDF (comparação) |
|---|---|---|---|---|
| 1 | 6 | 0,840 | Real tem a maior desvalorização entre moedas emergentes em 2024 | 22 |
| 2 | 22 | 0,835 | Dólar fecha acima de R$ 5,50 com aversão a risco no exterior | 18 |
| 3 | 24 | 0,830 | Balança comercial tem superávit de US$ 8,3 bilhões em agosto | 7 |

Aqui a busca semântica mostra seu valor: o 1º lugar fala de **desvalorização do real**, que é a
mesma coisa que valorização do dólar, sem conter a palavra "dólar" no título. O TF-IDF não encontra
essa notícia. O 3º (balança comercial, com as exportações do mês) cobre a segunda metade da query.
Nenhuma notícia do corpus trata dos dois assuntos juntos, então o top-3 mistura câmbio e comércio
exterior, o que é razoável.

**Query de minha escolha: "aumento do custo de vida das famílias"**

Escolhi uma consulta em linguagem coloquial, sem nenhum termo técnico ("inflação", "IPCA", "preços"),
para testar se o modelo entende o conceito.

| # | id | score | título | TF-IDF (comparação) |
|---|---|---|---|---|
| 1 | 58 | 0,851 | Energia elétrica puxa a alta do IPCA-15 de agosto | 41 |
| 2 | 51 | 0,849 | IPC-S acelera na segunda quadrissemana de julho com alta dos alimentos in natura | 30 |
| 3 | 41 | 0,845 | INCC-M sobe 0,62% e custo da construção reflete reajuste da mão de obra | 8 |

Funcionou bem: as duas primeiras são índices de preços ao consumidor em alta (conta de luz e
alimentos), exatamente o que "custo de vida" significa. O 3º (custo da construção) é um acerto
parcial, puxado pela palavra "custo". O TF-IDF, sem os termos técnicos, se perde: traz o INCC pela
palavra "custo" e o **PIB** pela palavra "famílias" (consumo das famílias), que não tem nada a ver.

**Query extra: "sondagens de confiança da FGV"**

| # | id | score | título |
|---|---|---|---|
| 1 | 19 | 0,861 | Confiança da indústria sobe 1,6 ponto em outubro, aponta FGV IBRE |
| 2 | 8 | 0,846 | Expectativa de inflação dos consumidores recua em setembro, aponta sondagem |
| 3 | 31 | 0,837 | Confiança do comércio cai pelo segundo mês seguido, aponta sondagem |

Os três são sondagens da FGV IBRE, de temas diferentes (Atividade, Inflação e uma sem categoria).
Mostra que a busca recupera por *tipo de fonte/produto*, algo que a classificação por tema não captura.

**Observações gerais**

- **Os scores ficam todos entre 0,83 e 0,89.** É uma característica conhecida da família E5: as
  similaridades ficam concentradas numa faixa estreita. O que importa é a ordem, não o valor absoluto,
  então um score de 0,85 não deve ser lido como "85% relevante", e um limiar fixo de relevância
  precisaria ser calibrado.
- A diferença entre o 1º e o 3º colocado costuma ser de poucos centésimos, então a ordem dentro do
  top-3 é pouco robusta.
- Busca semântica ganha quando a consulta usa sinônimos ou paráfrases (desvalorização do real,
  custo de vida); a lexical é competitiva quando a consulta repete os termos das notícias (déficit
  fiscal). Isso motivou a busca híbrida da seção seguinte.

### Extra: avaliação quantitativa da busca

Comentar o top-3 "no olho" não diz se um método é melhor que outro. Para medir, anotei
manualmente, para **12 consultas**, quais notícias são relevantes (2 = muito, 1 = parcialmente;
lista em `src/avaliacao_busca.py`) e comparei quatro métodos:

- **TF-IDF** e **BM25** (o ranking lexical clássico de motores de busca, implementado em ~20 linhas);
- **Semântica** (E5, a da Etapa 3);
- **Híbrida**: junta os rankings da semântica e do BM25 por *Reciprocal Rank Fusion*, que usa só as
  posições e por isso dispensa calibrar escalas de score diferentes.

Métricas: **P@3** (fração do top-3 relevante, o que o usuário vê), **MRR** (1 / posição do primeiro
relevante) e **nDCG@5** (qualidade da ordem dos 5 primeiros; 1 = perfeita).

| Método | P@3 | MRR | nDCG@5 | nDCG@5 só nas 7 consultas novas |
|:--|--:|--:|--:|--:|
| TF-IDF | 0,667 | 0,881 | 0,701 | 0,654 |
| BM25 | 0,639 | 0,881 | 0,689 | 0,646 |
| **Semântica (E5)** | **0,833** | **1,000** | **0,850** | **0,818** |
| Híbrida (E5 + BM25, RRF) | 0,722 | 0,944 | 0,735 | 0,723 |

(nDCG@5 de cada consulta e cada método em [`resultados/avaliacao_busca.md`](resultados/avaliacao_busca.md))

**A busca semântica vence nas três métricas**, tanto no conjunto todo quanto nas consultas novas, e
é a única que põe uma notícia relevante em 1º lugar nas 12 consultas (MRR = 1). A vantagem vem das
paráfrases: em "preço da comida" e "aumento do custo de vida das famílias" a busca lexical quase não
acha nada (nDCG 0,00 e 0,19) e a semântica fica acima de 0,85. Ela não ganha sempre: perde para a
lexical quando a consulta repete os termos das notícias ("Banco Central intervém no mercado de
câmbio", 0,52 contra 0,74) e, um resultado que eu não esperava, em "pessoas sem trabalho" (0,51
contra 0,83).

**A híbrida não combinou o melhor dos dois: ficou entre eles.** O RRF dá o mesmo peso aos dois
rankings, então, quando o BM25 só acerta por coincidência de uma palavra, ele puxa notícias erradas
para o topo ("preço da comida": 0,97 na semântica, 0,13 na híbrida). Com documentos curtos e
consultas em linguagem natural, como aqui, a semântica sozinha é a melhor escolha; uma híbrida
precisaria dar peso menor ao BM25 ou entrar só quando a consulta tem termos raros (siglas, nomes
de índices).

**Limitação honesta:** fui eu que anotei a relevância, e as 5 primeiras consultas são as que eu já
tinha visto. Por isso o arquivo `resultados/avaliacao_busca.md` traz também as métricas só das 7
consultas novas, escritas depois e várias sem palavras em comum com as notícias ("pessoas sem
trabalho", "preço da comida", "reforma dos impostos"). Com 12 consultas, diferenças pequenas entre
métodos não são conclusivas; o valor do exercício é ter um **procedimento** de avaliação que passa a
valer para qualquer mudança futura no motor (outro modelo, outro pré-processamento).

---

## Etapa 4 — Classificação de temas

### Os dados

48 notícias rotuladas, **perfeitamente balanceadas** (8 por classe, 6 classes), e 12 sem categoria.
(Eram 50 rotuladas; as 2 duplicatas removidas na Etapa 1 eram ambas rotuladas.)

### Escolhas de validação

- **Nada de split único treino/teste.** Com 48 exemplos, um teste de 20% teria ~10 notícias: errar
  uma a mais muda a acurácia em 10 pontos. O resultado dependeria da sorte do sorteio.
- **Validação cruzada estratificada repetida (4 folds × 25 repetições).** Com 4 folds, cada teste
  tem exatamente 2 notícias de cada classe e o treino mantém 6 por classe. Repetir com embaralhamentos
  diferentes reduz a variância da estimativa, e reporto média ± desvio-padrão.
- **TF-IDF dentro do `Pipeline`.** Vocabulário e IDF são aprendidos só no fold de treino. Ajustar o
  TF-IDF no corpus inteiro antes de separar os folds vazaria informação do teste.
- **Validação cruzada aninhada para o número final.** Testei 12 combinações e uma grade de 30
  hiperparâmetros; escolher a melhor e reportar o próprio score dela é otimista (viés de seleção).
  Na CV aninhada, a busca de hiperparâmetros é refeita dentro de cada fold externo, então a
  estimativa externa mede o *procedimento* inteiro, incluindo a escolha do modelo.
- **Métrica principal: F1-macro.** Todas as classes importam igualmente. Como as classes são
  balanceadas, acurácia e F1-macro ficam próximas; reporto as duas. Comparo também com baselines
  triviais (classe mais frequente e sorteio) para mostrar que o modelo aprende algo de fato.

### Comparação de representações e modelos

CV estratificada repetida, 4 folds × 25 repetições (média ± desvio entre folds):

| Representação | Modelo | F1-macro | Acurácia |
|:--|:--|:--|:--|
| TF-IDF palavras + caracteres | Naive Bayes (Complement) | 0,817 ± 0,106 | 0,830 ± 0,098 |
| TF-IDF caracteres (3-5) | Naive Bayes (Complement) | 0,811 ± 0,118 | 0,827 ± 0,103 |
| TF-IDF palavras + caracteres | Regressão Logística | 0,801 ± 0,108 | 0,816 ± 0,100 |
| TF-IDF palavras (1-2-gramas) | Regressão Logística | 0,793 ± 0,102 | 0,807 ± 0,096 |
| TF-IDF palavras (1-grama) | Regressão Logística | 0,790 ± 0,101 | 0,802 ± 0,096 |
| TF-IDF palavras + caracteres | SVM linear | 0,790 ± 0,112 | 0,805 ± 0,103 |
| TF-IDF palavras (1-grama) | SVM linear | 0,775 ± 0,106 | 0,791 ± 0,099 |
| — | Baseline: sorteio estratificado | 0,142 ± 0,098 | 0,151 ± 0,100 |
| — | Baseline: classe mais frequente | 0,048 ± 0,000 | 0,167 ± 0,000 |

(tabela completa, com as 12 combinações, em [`resultados/classificacao.md`](resultados/classificacao.md))

Leitura: **todos os modelos lineares ficam entre 0,77 e 0,82, e o desvio-padrão (~0,10) é maior
que a diferença entre eles.** Com 48 exemplos não dá para afirmar que um é melhor que o outro. O
que se nota é uma tendência consistente: incluir n-gramas de caracteres ajuda um pouco, porque
captura flexões ("fiscal"/"fiscais", "inflação"/"inflacionária") num vocabulário muito pequeno.

Pré-processamento do TF-IDF: minúsculas, remoção de acentos, de números (valores e datas não
indicam tema) e de stopwords do português; `sublinear_tf=True`.

### Estimativa honesta (CV aninhada) e modelo final

| | F1-macro | Acurácia |
|---|---|---|
| **CV aninhada** (4 folds × 5 repetições externas, 3 folds internos) | **0,761 ± 0,116** | **0,783 ± 0,107** |

O modelo final é escolhido pela busca de hiperparâmetros em todas as 48 notícias:
**TF-IDF (palavras + n-gramas de caracteres 3-5) + Regressão Logística (C = 1)**. A queda de ~0,81
(melhor score da grade) para 0,76 (aninhada) é o viés de seleção que a CV aninhada corrige.
**A minha estimativa de desempenho real é F1 em torno de 0,70 a 0,80.**

### Onde o modelo erra

Previsões *leave-one-out* do modelo final (cada notícia prevista por um modelo treinado nas outras 47):
acurácia 0,708, F1-macro 0,702.

| real \ previsto | Ativ. Econ. | Contas Públ. | Inflação | Merc. Trab. | Pol. Monet. | Setor Ext. |
|:--|--:|--:|--:|--:|--:|--:|
| **Atividade Econômica** | **3** | 1 | 1 | 2 | 1 | 0 |
| **Contas Públicas** | 1 | **6** | 0 | 1 | 0 | 0 |
| **Inflação** | 1 | 0 | **6** | 1 | 0 | 0 |
| **Mercado de Trabalho** | 0 | 0 | 1 | **7** | 0 | 0 |
| **Política Monetária** | 0 | 1 | 0 | 0 | **7** | 0 |
| **Setor Externo e Câmbio** | 1 | 1 | 0 | 0 | 1 | **5** |

Padrões dos 14 erros:

1. **"Atividade Econômica" é a classe mais difícil (recall 3/8).** É um tema "guarda-chuva": PIB,
   indústria, serviços, agro, investimento. Cada notícia fala de um setor diferente, com vocabulário
   que se sobrepõe a outras classes: "Volume de serviços sobe" virou Mercado de Trabalho (serviços
   também aparece nas notícias do Caged), "Safra recorde de soja" virou Contas Públicas,
   "Taxa de investimento atinge 17,8% do PIB" virou Mercado de Trabalho.
2. **Notícias que de fato tocam dois temas.** "Inflação de serviços segue resistente" (rótulo:
   Inflação) explica a persistência pelo mercado de trabalho aquecido; "Reajustes salariais superam
   a inflação" (rótulo: Mercado de Trabalho) fala de INPC e inflação de serviços. O modelo trocou
   uma pela outra. "Real tem a maior desvalorização" (Setor Externo) fala de juros e risco fiscal e
   foi para Política Monetária. São erros "razoáveis": um humano também hesitaria.
3. **Palavras genéricas com peso alto.** Entre os termos mais fortes de Setor Externo estão "us"
   (de US$), "bilhões" e "acumulado", que também aparecem em Contas Públicas. Por isso
   "Déficit em transações correntes" (Setor Externo) foi para Contas Públicas: "déficit" e
   "bilhões" puxam para lá.
4. **"Banco Central" é ambíguo.** Aparece em Política Monetária, Setor Externo (reservas,
   transações correntes), Contas Públicas (dívida) e Atividade (IBC-Br, que foi previsto como
   Política Monetária).

Lista completa de erros e termos de maior peso por classe em [`resultados/classificacao.md`](resultados/classificacao.md).

### Previsões para as notícias sem categoria (`previsoes.csv`)

| id | título | categoria prevista | confiança |
|--:|:--|:--|--:|
| 4 | Vendas no varejo avançam 0,7% em julho com impulso do comércio de supermercados | Atividade Econômica | 0,222 ⚠️ |
| 16 | Juros futuros sobem após fala de dirigente do Banco Central | Política Monetária | 0,423 |
| 22 | Dólar fecha acima de R$ 5,50 com aversão a risco no exterior | Setor Externo e Câmbio | 0,305 |
| 27 | Tesouro capta R$ 31 bilhões em leilão de títulos públicos com alta nas taxas | Contas Públicas | 0,288 |
| 29 | Número de trabalhadores por aplicativo passa de 1,7 milhão, aponta IBGE | Mercado de Trabalho | 0,378 |
| 31 | Confiança do comércio cai pelo segundo mês seguido, aponta sondagem | Inflação | 0,233 ⚠️ |
| 33 | Taxa de desocupação cai para 6,6% no trimestre encerrado em abril | Mercado de Trabalho | 0,351 |
| 37 | Fed mantém juros nos EUA e Copom avalia impacto sobre a política monetária brasileira | Política Monetária | 0,377 |
| 41 | INCC-M sobe 0,62% e custo da construção reflete reajuste da mão de obra | Inflação | 0,304 |
| 42 | IPA agropecuário recua e reduz pressão sobre os preços ao consumidor | Inflação | 0,326 |
| 60 | Dívida bruta do governo geral sobe para 78,1% do PIB | Contas Públicas | 0,282 |
| 61 | Banco Central faz leilão de linha de US$ 2 bilhões para conter volatilidade do câmbio | Setor Externo e Câmbio | 0,253 |

O registro 47 ("Nota curta" / "Dólar.") não recebe previsão: não há texto para classificar, e
qualquer rótulo seria um chute.

**O quanto confio nessas previsões.** A "confiança" é a probabilidade da classe prevista. Os valores
parecem baixos (0,22 a 0,42) porque o modelo é fortemente regularizado e divide a probabilidade entre
6 classes (o acaso seria 0,167). Não são probabilidades calibradas, mas **ordenam bem a confiança**:
nas previsões leave-one-out,

| confiança mínima | notícias | acurácia |
|---|---|---|
| qualquer | 48 | 0,708 |
| ≥ 0,25 | 27 | 0,926 |
| ≥ 0,30 | 11 | 1,000 |

Dez das 12 previsões estão acima de 0,25, faixa em que o modelo acertou ~93% fora da amostra.
As duas abaixo disso merecem revisão humana:

- **id 31, "Confiança do comércio cai"** → previsto **Inflação**, que eu acho errado. Pela lógica
  do próprio acervo, a notícia irmã "Confiança da indústria sobe" está rotulada como
  **Atividade Econômica**. O modelo provavelmente se apoiou em "consumidores" e "sondagem", que
  aparecem na notícia de expectativa de inflação dos consumidores (rótulo Inflação).
- **id 4, "Vendas no varejo avançam"** → Atividade Econômica, que considero correto, mas com
  confiança baixa: não há nenhuma notícia de varejo no treino.

Como checagem adicional, li as 12 notícias e classifiquei manualmente: concordo com 11 das 12
previsões (todas menos a 31). Duas são legitimamente ambíguas: a 37 (Fed e Copom, entre Política
Monetária e Setor Externo) e a 61 (leilão de câmbio do Banco Central, entre Setor Externo e Política
Monetária). Isso é coerente com a acurácia esperada de 70% a 80%, e as notícias sem rótulo parecem
um pouco mais "fáceis" que as rotuladas.

### Bônus: outras representações

- **N-gramas de caracteres** (já na tabela): iguais ou ligeiramente melhores que palavras.
- **Embeddings da Etapa 2 (`multilingual-e5-base`) + Regressão Logística (C = 10)**, avaliados na
  mesma CV repetida (4 folds × 25 repetições):

  | Representação | F1-macro | Acurácia |
  |---|---|---|
  | **Embeddings E5 + Regressão Logística** | **0,908** | **0,915** |
  | Melhor TF-IDF (palavras + caracteres, Naive Bayes) | 0,817 | 0,830 |

  **É o melhor resultado do projeto, cerca de 9 pontos acima do melhor TF-IDF.** Faz sentido: com
  8 exemplos por classe, o TF-IDF só reconhece palavras que já viu no treino, enquanto o embedding
  traz conhecimento prévio da língua (sabe que "recua" ≈ "cai", que "desocupação" ≈ "desemprego").
  Para a comparação ser justa com o número oficial do TF-IDF, os embeddings também passam pela
  **mesma CV aninhada** (mesmos folds externos, busca de C refeita dentro de cada fold), o que
  permite comparar os dois fold a fold:

  | CV aninhada (4 folds × 5 repetições externas) | F1-macro | Acurácia |
  |---|---|---|
  | **Embeddings E5 + Regressão Logística** | **0,873 ± 0,095** | **0,883 ± 0,085** |
  | TF-IDF (modelo oficial) | 0,761 ± 0,116 | 0,783 ± 0,107 |

  Nos mesmos folds, os embeddings ficam em média **0,11 acima** do TF-IDF no F1 e são melhores em
  **15 dos 20 folds** (empate em 4, pior em 1). Como as duas estimativas usam exatamente as mesmas
  divisões, a comparação pareada é bem mais confiável que comparar duas médias com desvio de ~0,10:
  a vantagem dos embeddings não parece ser ruído.

  Mantive o TF-IDF como modelo oficial do `previsoes.csv` porque é o que o enunciado pede, e uso os
  embeddings como **segunda opinião**. Nas 12 notícias sem categoria, os dois concordam em 10:

  | id | título | TF-IDF | Embeddings |
  |---|---|---|---|
  | 4 | Vendas no varejo avançam 0,7% em julho | Atividade Econômica | Inflação |
  | 61 | Banco Central faz leilão de linha de US$ 2 bilhões para conter volatilidade do câmbio | Setor Externo e Câmbio | Política Monetária |

  As duas divergências são exatamente casos que eu já tinha marcado como de baixa confiança ou
  ambíguos. Já o id 31 ("Confiança do comércio cai") foi classificado como Inflação **pelos dois**
  modelos, o que mostra que concordância não garante acerto: ambos se apoiam no mesmo viés dos dados
  (a única outra sondagem com "consumidores" e "sondagem" no texto é de Inflação).

---

## Avaliação crítica

**O que funcionou**

- A inspeção manual antes do código: o "Leia também" e as duplicatas passariam despercebidos numa
  limpeza genérica de HTML e prejudicariam as duas tarefas.
- Classificador simples e interpretável: os termos de maior peso fazem sentido econômico
  (Selic e Copom, primário e déficit, vagas e Caged, IPCA e preços).
- Os embeddings: na busca, encontraram paráfrases que o TF-IDF não acha ("desvalorização do real"
  para "valorização do dólar"); na classificação (bônus), superaram todas as variantes de TF-IDF.
- A avaliação: CV aninhada e baselines dão um número honesto, e a probabilidade prevista
  separa bem acertos de erros, o que permite usar o modelo com revisão humana nos casos incertos.

**O que não funcionou tão bem**

- Com 8 exemplos por classe, as diferenças entre modelos ficam dentro do ruído da estimativa.
  A escolha do modelo final é razoável, mas não é "a melhor" com significância estatística.
- Atividade Econômica é heterogênea demais para ser aprendida com 8 exemplos.
- As probabilidades não são calibradas (calibrar exigiria mais dados).
- A busca híbrida, que eu esperava que juntasse o melhor dos dois mundos, ficou abaixo da semântica
  pura: com pesos iguais no RRF, os acertos por coincidência de palavra do BM25 atrapalham.

**O que eu faria com mais tempo**

1. **Mais dados rotulados**, em especial de Atividade Econômica, que é o maior gargalo. Aprendizado
   ativo: rotular primeiro as notícias em que o modelo tem menos confiança.
2. **Revisar o esquema de categorias com especialistas**: algumas notícias são legitimamente
   multitemáticas; uma classificação multirrótulo seria mais fiel à realidade.
3. **Adotar os embeddings no classificador**, testando ajuste fino com poucos exemplos (SetFit) ou
   combinando TF-IDF e embeddings na mesma representação.
4. **Mais consultas anotadas, por mais de uma pessoa**, para que a avaliação da busca tenha poder
   estatístico; depois, testar uma híbrida com peso menor para o BM25 e reranking com um
   cross-encoder, sempre medidos com essas mesmas métricas.

## Página de resultados (GitHub Pages)

O último passo do `main.py` gera `docs/index.html`: um único arquivo HTML com todos os números lidos
dos resultados do pipeline (nada digitado à mão). As fontes vão embutidas no arquivo e a biblioteca de
animação (GSAP) fica em `docs/vendor/`, então a página funciona sem internet e sem CDN, inclusive
aberta direto do disco. Ela segue a ordem do enunciado, como um roteiro: cada etapa explica o que foi
feito, mostra o resultado e fecha com um resumo do que ele significa. Nela dá para:

- comparar o HTML bruto e o texto limpo de qualquer notícia;
- rodar as 12 consultas anotadas com cada método (TF-IDF, BM25, semântica, híbrida), ver a relevância
  de cada resultado e navegar pelas notícias mais parecidas segundo os embeddings;
- fazer consultas livres (com BM25 no navegador; a busca semântica de texto livre exige o modelo e
  roda com `python -m src.etapa3_busca "consulta"`);
- explorar a comparação de modelos, a matriz de confusão (clicando nas células para ver quais
  notícias foram confundidas) e as previsões com a confiança de cada uma.

A publicação está descrita em [Testes e CI/CD](#testes-e-cicd).

## Testes e CI/CD

### Integração contínua (CI)

O workflow [`.github/workflows/ci.yml`](.github/workflows/ci.yml) roda no GitHub Actions a cada push e a
cada pull request:

| Passo | O que faz |
|---|---|
| Ambiente | `ubuntu-latest`, Python 3.12, com cache do `pip` |
| Dependências | instala o PyTorch só de CPU (bem menor que o padrão) e depois o `requirements.txt` + `pytest` |
| Pipeline | `python main.py --sem-embeddings`: roda a limpeza (Etapa 1), a classificação (Etapa 4), grava o `previsoes.csv` e gera a página |
| Testes | `pytest -q`: os 27 testes descritos abaixo |

O CI pula a Etapa 2 de propósito: baixar o `multilingual-e5-base` (~1 GB) a cada push deixaria a
execução lenta e dependente da rede. O que precisa dos embeddings (busca semântica, avaliação da
busca e o bônus de classificação) foi verificado na execução completa local, descrita mais abaixo.
A primeira execução no GitHub passou em cerca de 4 minutos; o selo no topo deste README mostra o
estado da última.

### Publicação (CD)

A página de resultados é publicada pelo GitHub Pages a partir da branch `main`, pasta `/docs`
(**Settings → Pages → Deploy from a branch**). Cada push na `main` atualiza o site automaticamente em
<https://lucas-romano-pacheco.github.io/desafio-ciencia-de-dados-ibre/>.

O CI não sobrescreve a página: o `docs/index.html` versionado é o gerado pela execução completa, com
os embeddings. Para atualizá-la, rode `python main.py` e faça commit de `docs/`.

### Testes automáticos (`pytest`)

São 27 testes em dois arquivos. Nenhum baixa o modelo de linguagem.

| Arquivo | Teste | O que garante |
|---|---|---|
| `tests/test_limpeza.py` | `test_html_e_entidades` (6 casos) | Entidades nomeadas (`&ccedil;`) e numéricas (`&#231;`) viram acentos; tags inline não quebram a frase; `&nbsp;` e espaços repetidos são normalizados; scripts e comentários HTML somem |
| | `test_boilerplate_removido` (13 casos) | Cada tipo de lixo de portal encontrado nos dados (bylines, datas soltas, "Leia também", "Fonte:", "Publicidade", newsletter, botões de compartilhar, direitos reservados) é removido, e só ele |
| | `test_frase_com_data_no_meio_nao_e_removida` | Uma frase real com data no meio ("Em 31/10/2024 o Copom...") não é confundida com lixo |
| | `test_corpus_limpo` | O corpus final tem 60 notícias, sem as 2 duplicatas e o registro vazio (ids 32, 47 e 52), com 12 sem categoria e nenhum resto de HTML, entidade ou boilerplate |
| | `test_json_valido_sem_nan` | O JSON limpo é válido e não tem `NaN` (que quebraria leitores de JSON estritos) |
| `tests/test_classificacao_e_busca.py` | `test_previsoes_csv` | O `previsoes.csv` tem as colunas pedidas, prevê exatamente as notícias sem categoria e só usa as 6 categorias válidas |
| | `test_metricas` | P@k, reciprocal rank e nDCG@k batem com valores calculados à mão |
| | `test_julgamentos_apontam_para_noticias_existentes` | Toda relevância anotada nas 12 consultas aponta para uma notícia que existe no corpus |
| | `test_bm25_acha_termo_exato` | O BM25 encontra a notícia certa para uma consulta com termos exatos ("Caged vagas formais") |
| | `test_pagina_gerada` | A página é gerada com os dados injetados, sem `</script>` vazando dos textos, com as fontes embutidas e o GSAP local (sem CDN) |

Para rodar localmente: `python main.py` (ou `--sem-embeddings`) e depois `pytest -q`.

### Verificações feitas além dos testes

- **Execução completa local** (`python main.py`, com embeddings): terminou sem erros em cerca de 10
  minutos no WSL, sem avisos do scikit-learn, e os números do `previsoes.csv` e de `resultados/` batem
  com os citados neste README.
- **Página de resultados:** revisada em capturas de tela no desktop (1440 px) e no celular (390 px),
  com e sem animações, conferindo gráficos, rótulos sobrepostos e rolagem horizontal; o JavaScript roda
  sem erros no console. A limpeza animada foi conferida contra o texto limpo nas 60 notícias.
- **Publicação:** depois do primeiro push, a página respondeu no GitHub Pages com os arquivos de
  `docs/vendor/` acessíveis, e a primeira execução do CI passou.

## Como isso serviria ao FGV IBRE

O IBRE publica dezenas de notas técnicas por mês. O mesmo pipeline, aplicado a esse acervo, permitiria
(1) que pesquisadores achassem notas antigas por assunto, mesmo sem lembrar as palavras exatas
("notas sobre desemprego de mulheres"); (2) etiquetar automaticamente cada nova publicação por tema,
mandando para revisão humana só as de baixa confiança, como foi feito aqui com o limiar de 0,25; e
(3) acompanhar quanto se publica sobre cada tema ao longo do tempo. A avaliação com consultas
anotadas seria o primeiro passo antes de pôr qualquer versão em uso.

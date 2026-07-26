# ragas-project — avaliando um pipeline RAG com Ragas

> **Abstract (English).** A minimal RAG (Retrieval-Augmented Generation) system
> built over recent bills (PLs) from the Brazilian Chamber of Deputies and
> evaluated end-to-end with [Ragas](https://docs.ragas.io), using Claude as the
> LLM-as-judge. The RAG itself is deliberately tiny (cosine retrieval over a
> local embedded Chroma collection) — the subject of study is the **evaluation**: measuring
> faithfulness, answer relevancy, retrieval precision/recall and noise
> robustness, then running ablation experiments (no-retrieval, k-sweep, noise
> injection, hybrid retrieval) to watch the metrics catch real failures. The
> corpus is in Portuguese and post-dates every model's training cutoff, so
> correct answers are attributable to retrieval — not to the model's memory.

[![Coding Giant Codes](docs/coding-giant-codes.png)](https://codinggiant.codes/)

Um sistema RAG (Retrieval-Augmented Generation) mínimo construído sobre
**projetos de lei (PLs) recentes da Câmara dos Deputados**, avaliado de ponta a
ponta com [Ragas](https://docs.ragas.io) usando **Claude como juiz
(LLM-as-judge)**.

O objetivo não é o RAG em si (ele é propositalmente pequeno — busca por
cosseno num banco vetorial local embutido, o [Chroma](https://www.trychroma.com/)).
O objetivo é a **avaliação**: medir
fidelidade, relevância, precisão/recall da recuperação e robustez a ruído, e
rodar experimentos de ablação para ver as métricas capturando falhas reais.

Estudo completo (conceitos, desenho dos experimentos, resultados e
conclusões): **[STUDY.md](STUDY.md)**.

## Por que esse corpus

PLs apresentados em junho–julho de 2026 são **mais recentes que os dados de
treino de qualquer modelo** — se a resposta está certa, foi a recuperação que
trabalhou, não a memória do modelo. Os fatos são verificáveis (número do PL,
autor, situação), e o experimento exercita avaliação de RAG em **português**.
API gratuita, sem chave: `https://dadosabertos.camara.leg.br/api/v2`.

## Arquitetura

Dois processos desacoplados — **carga** (o único que escreve no banco vetorial)
e **execução** (só leitura do que já foi sincronizado):

```
CARGA
  sync_corpus.py       API da Câmara → data/corpus.json + coleção Chroma (todos os
                       PLs do ano, ~3.400; incremental: só embeda o que mudou)
  fetch_corpus.py      helpers da API (compartilhados com o sync)

EXECUÇÃO (lê apenas a coleção Chroma)
  rag.py               embeddings (Ollama bge-m3) → top-k por cosseno → Claude responde em PT
  run_eval.py          6 métricas do Ragas sobre 16 perguntas escritas à mão → results/<nome>.csv
  visualize_store.py   mapa 2D interativo do acervo; --serve adiciona pergunta ao vivo,
                       geração no navegador (WebLLM) e avaliação Ragas opcional
  experiments/         DiscreteMetric customizada ("a resposta cita o número do PL?")
```

## Como funciona — exemplo

Uma pergunta aberta ("existe algum PL que pode ser considerado polêmico por
algum grupo?"): as quatro linhas `[score] PL` são os projetos recuperados por
similaridade de cosseno; em seguida o Claude responde com base neles — e
observa explicitamente que "polêmico" é leitura dele, já que o contexto nunca
rotula nenhum PL assim:

![exemplo do rag.py ask: scores de recuperação seguidos de resposta fundamentada em português](docs/example-ask.png)

- **Gerador / juiz**: `claude-opus-4-8` (API da Anthropic) — ambos trocáveis por Ollama local, veja abaixo
- **Embeddings**: `bge-m3` via Ollama local (a Anthropic não tem API de embeddings)
- **Ragas**: 0.4.3, API nova (`ragas.metrics.collections`)

## Pré-requisitos

1. **Python 3.11** (o ragas ainda não suporta 3.14)
2. **Ollama** rodando localmente com o modelo de embeddings:
   ```sh
   ollama serve            # se ainda não estiver rodando
   ollama pull bge-m3      # ~1.2GB; nomic-embed-text funciona como fallback
   ```
3. **Chave da API da Anthropic** — copie `.env.example` para `.env` e preencha
   `ANTHROPIC_API_KEY` (o arquivo está no .gitignore). Só é necessária para
   gerar respostas/avaliar com Claude; o modo 100% local (Ollama) dispensa chave.

## Instalação

```sh
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Como rodar

```sh
# 1. SINCRONIZAR (processo de carga): baixa TODOS os PLs do ano (~3.400,
#    ~30-40 min) e carrega na coleção Chroma, de forma incremental e
#    idempotente (só embeda o que mudou; remove o que sumiu da API)
.venv/bin/python sync_corpus.py
.venv/bin/python sync_corpus.py --limit 20   # smoke test rápido (não apaga nada)

# 2. PERGUNTAR (só leitura do que já foi sincronizado)
.venv/bin/python rag.py ask "Há algum PL recente sobre celulares em presídios?"

# 3. AVALIAR (16 perguntas × 6 métricas, juiz Claude — custa ~US$1-2 por execução)
.venv/bin/python run_eval.py --out baseline
.venv/bin/python run_eval.py --limit 2 --out smoke   # smoke test barato
```

Cada execução grava `results/<nome>.csv` e imprime a média de cada métrica.

## Mapa interativo do acervo

`visualize_store.py` projeta todos os embeddings em 2D (PCA), agrupa por
k-means e gera um HTML autocontido com hover, busca e legenda de clusters:

```sh
.venv/bin/python visualize_store.py          # -> results/store_map.html (abra no navegador)
.venv/bin/python visualize_store.py --serve  # mesmo mapa em http://localhost:8765, ao vivo
```

No modo `--serve` a página ganha uma caixa de pergunta:

- **`/ask`** — embeda a pergunta via Ollama e mostra onde ela cai no mapa,
  com os PLs mais próximos;
- **`/answer`** — gera uma resposta com o contexto recuperado. Por padrão a
  geração acontece **no navegador do visitante** (WebLLM/WebGPU — a GPU de quem
  visita paga a conta, o servidor não gasta nada); se nenhum modelo rodar na
  GPU do visitante, o Ollama do servidor serve de último recurso;
- **`/history`** — botão "Histórico": toda pergunta é registrada em
  `data/questions.json` (gitignored) com PLs selecionados, resposta e scores.

Variáveis de ambiente do servidor (todas opcionais):

| Variável | Default | Efeito |
|---|---|---|
| `RAGAS_EVAL` | *(desligado)* | `true` liga a avaliação Ragas ao vivo de cada resposta (Faithfulness + AnswerRelevancy, sem referência) |
| `LLM_TOPTIER` | *(desligado)* | `true` libera geração no servidor (`mode: anthropic/ollama`); desligado = só navegador |
| `OLLAMA_FALLBACK` | `true` | `false` recusa o resgate via Ollama do servidor quando a GPU do visitante falha |
| `LLM_PROVIDER` / `LLM_MODEL` | `anthropic` / `claude-opus-4-8` | gerador (rag.py e servidor) |
| `JUDGE_PROVIDER` / `JUDGE_MODEL` | `anthropic` / `claude-opus-4-8` | juiz do Ragas (run_eval.py e servidor) |
| `OLLAMA_URL` | `http://localhost:11434` | endereço do Ollama |

> **Atenção ao expor o servidor publicamente:** não há rate limiting. Com
> `LLM_TOPTIER=true` ou `RAGAS_EVAL=true` + juiz Anthropic, qualquer visitante
> consegue gastar seus créditos de API. O default (geração no navegador, sem
> avaliação) não gasta nada no servidor.

## Usando um LLM local (Ollama) — sem custo de API

Tanto o **gerador** quanto o **juiz** podem rodar 100% locais via variáveis de
ambiente (default continua sendo a Anthropic):

```sh
# gerador local (qualquer modelo que você tenha no ollama: mistral, deepseek-r1, ...)
LLM_PROVIDER=ollama LLM_MODEL=mistral .venv/bin/python rag.py ask "sua pergunta"

# avaliação com gerador local + juiz Claude (bom p/ comparar geradores)
LLM_PROVIDER=ollama LLM_MODEL=mistral .venv/bin/python run_eval.py --out local_gen

# 100% local: juiz também no ollama (experimental — modelos pequenos são
# juízes menos confiáveis; usa o endpoint OpenAI-compatível do ollama)
LLM_PROVIDER=ollama LLM_MODEL=mistral \
JUDGE_PROVIDER=ollama JUDGE_MODEL=mistral \
.venv/bin/python run_eval.py --out full_local
```

Isso também habilita o experimento de **comparação de juízes**: rode o mesmo
conjunto com `JUDGE_PROVIDER=anthropic` e `JUDGE_PROVIDER=ollama` e compare os
scores — quanto o juiz local concorda com o Claude?

## Experimentos

```sh
.venv/bin/python run_eval.py --no-retrieval --out no_retrieval  # ablação: sem contexto nenhum
.venv/bin/python run_eval.py --k 1  --out k1                    # varredura da largura de recuperação
.venv/bin/python run_eval.py --k 10 --out k10
.venv/bin/python run_eval.py --noise 2 --out noise2             # injeta 2 docs irrelevantes
.venv/bin/python run_eval.py --hybrid --out hybrid              # match exato de nº de PL + vetorial
.venv/bin/python experiments/custom_metric.py                   # requer results/baseline.csv antes
```

O `--hybrid` existe porque a busca vetorial pura falha em consultas por número
de projeto ("O que propõe o PL 3452/2026?") — um número não tem conteúdo
semântico para o modelo de embeddings. A flag adiciona uma busca exata por
menções a `PL NNNN/AAAA` antes de cair na similaridade de cosseno.

## Docker

Imagem all-in-one: Ollama (embeddings/LLM local) + o app num único container.

```sh
docker build -t pl-ragas .
docker run -d --name pl-ragas -p 8765:8765 \
  -v "$PWD/data:/app/data" -v ollama-models:/root/.ollama \
  --env-file .env pl-ragas
```

Na primeira execução o container baixa o `bge-m3` (~1.2GB) para o volume
`ollama-models`; depois o servidor do mapa sobe em `http://localhost:8765`.
O volume `data/` reaproveita o banco construído no host — nada é re-embedado.
Qualquer outro comando do projeto roda na mesma imagem (o entrypoint sempre
sobe o Ollama antes):

```sh
docker run --rm -v "$PWD/data:/app/data" -v ollama-models:/root/.ollama \
  pl-ragas python sync_corpus.py
```

**Juiz local num servidor pequeno (8GB):** um juiz 7B (mistral, ~4.5GB) +
`bge-m3` (~1.2GB) não cabem juntos ao lado do servidor Python — o Ollama fica
recarregando modelos a cada avaliação e o julgamento leva minutos. Use um juiz
3B e deixe tudo residente:

```sh
JUDGE_MODEL=qwen2.5:3b EMBED_MODEL_PULL=bge-m3,qwen2.5:3b OLLAMA_KEEP_ALIVE=-1
```

(~3.1GB residentes, zero reloads; a avaliação cai de minutos para ~15-30s.)

## Métricas medidas

| Métrica | Que falha ela captura |
|---|---|
| Faithfulness | afirmações da resposta sem suporte no contexto recuperado (alucinação) |
| Answer relevancy | resposta que não endereça a pergunta |
| Context precision | recuperador retornando lixo |
| Context recall | recuperador deixando de buscar o que a referência precisa |
| Factual correctness | divergência afirmação a afirmação contra a resposta de referência |
| Noise sensitivity | afirmações erradas induzidas por contexto (ir)relevante |
| `cita_pl` (customizada) | regra de domínio: respostas devem citar o número do PL que as sustenta |

## Pegadinhas encontradas (ragas 0.4.3 + Claude Opus 4.8)

- O `llm_factory()` agora **exige** uma instância de `client=`
  (`anthropic.AsyncAnthropic()` para os caminhos assíncronos das métricas).
- O Ragas manda por padrão `temperature=0.01, top_p=0.1` em `model_args` — o
  Opus 4.7+ **rejeita os dois com erro 400**. Remova-os após a construção:
  ```python
  llm = llm_factory("claude-opus-4-8", provider="anthropic", client=..., max_tokens=4096)
  for k in ("temperature", "top_p"):
      llm.model_args.pop(k, None)
  ```
- O `langchain-community` precisa ser `<0.4`, senão `import ragas` quebra
  (`ModuleNotFoundError: langchain_community.chat_models.vertexai`).

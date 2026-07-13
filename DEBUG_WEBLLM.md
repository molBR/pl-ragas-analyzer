# Investigação: `mapAsync: Buffer was unmapped` no modo navegador (WebGPU)

Registro do bisect. O erro só aparece **na página do mapa**, num Samsung S25
(Chrome, Adreno 8xx). Serve de referência para não repetir hipóteses já mortas.

## Sintoma

Ao gerar a resposta no navegador (WebLLM/WebGPU), todo modelo falha com:

```
Failed to execute 'mapAsync' on 'GPUBuffer': Buffer was unmapped before mapping was resolved.
```

## Hipóteses testadas — e o que cada uma provou

| # | Hipótese | Teste | Resultado |
|---|---|---|---|
| 1 | Falta de memória / modelo grande demais | modelos de 1.5B até 135M | ❌ **falso** — 135M (≈100MB) falha igual |
| 2 | Cota de armazenamento do celular (`cache.add`) | modelo menor | ❌ **falso** — o erro mudou para GPU, não some |
| 3 | Driver sem `shader-f16` | ler `adapter.features` | ❌ **falso** — o S25 **tem** f16 (e 2GB de buffer) |
| 4 | Kernels quantizados (`q4`) quebram no Adreno | builds `q0` (sem quantização) | ❌ **falso** — falham igual |
| 5 | Driver mente sobre f16 → usar `q4f32` | Llama-3.2-1B q4f32 | ⚠️ **parcial** — funciona na demo oficial, **falha no nosso site** |
| 6 | LLM na thread principal disputa com o canvas | mover para Web Worker | ❌ **falso** — continua falhando no mapa |
| 7 | Versão do WebLLM (esm.run entrega `latest`) | `/test` com 0.2.79 fixa | ❌ **falso** — passa nas duas versões |
| 8 | Canvas do mapa consome a memória de GPU | `/test` pintando canvas idêntico (DPR, 3302 pontos) antes de carregar | ❌ **falso** — passa mesmo assim |
| 9 | Ambiente da página do mapa (2MB de JSON, observers) | `?selftest=1` — WebLLM cru **dentro da página do mapa** | ❌ **falso** — **passa** |
| 10 | O defeito está no código da cadeia (`buildModelChain` etc.) | níveis 2–4 (adapter retido, DOM a cada tick, worker) e nível 6 (prompt real **sem nada da cadeia**) | ❌ **falso** — 2–4 passam; **nível 6 falha sem a cadeia**. O gatilho é o **prompt real (~1k tokens)**, não o código em volta |
| 11 | KV-cache dimensionado pelo contexto default (128k) | nível 7: `context_window_size: 2048` + `prefill_chunk_size: 256` | ❌ **falso** — falha igual (o commit `0bed745` dizia que o cap resolvia; o nível 7 desmentiu) |

## Conclusão do bisect (revisada)

- ~~O defeito está no código que eu envolvi em volta do WebLLM~~ — **desmentido pela
  hipótese 10**: o nível 6 falha sem nenhum código da cadeia.
- O aparelho, o driver, o modelo, a quantização, a versão, a página **e a cadeia**
  estão OK. O único fator que separa o que passa do que falha é o **tamanho do
  prompt**: 5 tokens gera; sistema + 4 PLs (~1k tokens) mata o device.

## Opinião crítica (Claude, 2026-07-12) — o que está certo e o que está errado

**Certo:**

- O método do bisect está correto e as hipóteses 1–9 estão bem mortas; não revisitar.
- A leitura do `27ebbb7` (duração como suspeita principal) é razoável e os knobs
  `docs=`/`max=`/`model=` são exatamente o instrumento certo para o desempate.

**Errado ou impreciso:**

- A conclusão original ("o defeito está no código que eu envolvi") sobreviveu no
  documento depois de já ter sido desmentida pelo nível 6 — corrigida acima.
- O commit `0bed745` ("the cap fixes it") afirmou a correção **antes** de o nível 7
  rodar; o resultado real foi falha. Cuidado com commits que declaram vitória antes
  do teste no aparelho.
- Ressalva técnica: `prefill_chunk_size` no MLC é propriedade **de compilação**
  (baked no WASM do modelo); o override em runtime pode ser parcial ou ignorado.
  Ou seja, o nível 7 talvez tenha testado só o cap de `context_window_size`. Não
  salva a teoria do KV-cache (o cap de contexto sozinho já encolheria o KV-cache e
  não ajudou), mas aquele knob pode ser um no-op.
- **Como ler o erro:** `mapAsync: Buffer was unmapped` é **sintoma, não causa**.
  Ele aparece sempre que o device/contexto WebGPU morre com um readback pendente
  (o WebLLM lê logits de volta a cada passo). A pergunta certa não é "quem
  desmapeou o buffer", e sim "**quem matou o device no meio do trabalho**".

**Hipóteses sobreviventes (em ordem de plausibilidade):**

- **(A) Duração** — ~1k tokens de prefill f32 num Adreno + até 512 tokens de decode
  são dezenas de segundos a minutos de GPU quase contínua. O Android/Adreno tem
  detecção de "GPU hang", e o Chrome derruba o device quando a aba perde
  visibilidade. Caso mundano e muito plausível: **a tela apaga** durante a geração
  (timeout de 30s–1min no S25) → Chrome suspende a página → device lost. Os testes
  curtos passam porque terminam antes do timeout.
- **(B) Forma/tamanho de kernel** — o prefill de batch grande despacha shapes
  (workgroup/shared memory) que o prompt de 5 tokens nunca exercita; driver Adreno
  quebrando num shape específico é um clássico. Assinatura: um **limiar fixo de
  tokens** onde começa a falhar, igual nos dois modelos.

**Plano de desempate (rodar no S25, nesta ordem):**

1. `/?selftest=6&docs=4&max=16` — prompt real, decode mínimo. Falha → o assassino é
   o *prefill*. Passa → é o *decode* longo (aponta direto para A).
2. `/?selftest=6&docs=1&max=512` — espelho do teste 1 (prompt curto, decode longo).
3. Se o prefill for o culpado: varrer `docs=1,2,3` com `max=16` para achar o limiar,
   e repetir com `model=small` (0.5B, ~3× menos computação por token).
   **Mesmo limiar em tokens** nos dois modelos → B (shape/driver).
   **Limiar maior (ou some) no modelo pequeno** → A (duração).

Acréscimos baratos ao harness antes de rodar — **feitos** (selftest do
`store_map_template.html`): `navigator.wakeLock.request("screen")` durante o teste
(com log do release — se a falha coincidir com ele, era a tela apagando), log de
`visibilitychange` com timestamp, e todas as linhas do painel carimbadas com o
instante relativo ao início. A geração agora usa `stream: true` só no selftest: o
primeiro token é a fronteira prefill→decode, então a falha sai carimbada como
"falhou aos Xs na fase prefill/decode" (o desempate A×B depende disso).

**Mitigações prováveis** se A confirmar: wake lock durante a geração, `max_tokens`
512 → ~192 (as respostas citam 1–2 PLs), contexto 4 → 2 PLs no celular, escada
mobile começando pelo 0.5B. Se B: encolher o prompt para baixo do limiar (mesmos
knobs, motivo diferente).

## Resultados do desempate no S25 (2026-07-12)

| Teste | Prefill | Decode | Resultado |
|---|---|---|---|
| `docs=1&max=16` (curto + curto) | pequeno | curto | ✅ passa |
| `docs=3..4&max=16` | grande | curto | ❌ falha |
| `docs=1&max=512` | pequeno | longo | ❌ falha |
| `docs=4&max=192&model=small` (0.5B) | grande | médio | ❌ falha |

**Leitura:** a hipótese **B (shape de kernel) morreu** — o decode despacha os
mesmos kernels a cada token, então 512 passos usam os mesmos shapes que 16;
um bug de shape não distinguiria `max=16` de `max=512` com prompt idêntico.
O único fator comum às falhas é o **trabalho acumulado de GPU** (prefill grande
OU decode longo) → **A (duração) é a sobrevivente**.

**O log carimbado da linha 4 matou a duração de vez:** falha aos **6.9s**, em
**prefill**, com wake lock ativo, sem `visibilitychange` (o `wake lock
LIBERADO` aos 6.9s é o próprio harness soltando no `finally` após a falha).
Nada de watchdog de 30–60s, nada de tela apagando. **A morreu.**

**E a hipótese B ressuscitou, corrigida:** o argumento que a "matou" ("o decode
despacha os mesmos kernels a cada token") estava **errado** — o kernel de
atenção cresce com o comprimento do KV: no passo 500 do decode a sequência tem
~700 tokens, shape diferente do passo 16. A teoria que explica **todas** as
linhas é um **limiar de comprimento de sequência** no driver Adreno: prefill
grande cruza o limiar de uma vez; decode longo cruza token a token; modelo
menor não ajuda porque o limiar é em tokens, não em FLOPs.

O harness agora carimba a posição na sequência: prompt total estimado no
início, e na falha do decode o token exato (`seq ≈ prompt+decoded`). Predição
falsificável: o token de morte do decode e o limiar do prefill devem **bater
no mesmo comprimento de sequência**.

**Limiar de sequência também rachou:** `docs=1&max=512` morre **no prefill** —
mas o mesmo prompt de ~200 tokens passa com `max=16`. `max_tokens` não deveria
mudar nada antes do primeiro token. Duas leituras sobram:

- **(C) Morte ancorada no tempo (~4–7s após criar o device)** — a falha
  documentada foi aos 6.9s; "prefill" no painel só significa "antes do 1º token
  chegar". `max=16` com prompt curto TERMINA antes da janela; o resto é pego no
  meio, em qualquer fase.
- **(D) Flakiness / estado do aparelho** (térmico, memória entre rodadas) —
  exige teste de reprodutibilidade antes de acreditar em qualquer limiar.

**Instrumentos novos no harness** (além dos carimbos): um **device SENTINELA**
(nível ≥2) que só escuta o próprio `lost` — se morrer junto do WebLLM é reset
global do driver e o `reason` sai carimbado; se sobreviver, a perda é local ao
device do WebLLM. E o decode agora loga progresso a cada 32 tokens.

**Próximas rodadas no S25 (reportar o painel inteiro, os carimbos importam):**

1. `/?selftest=6&docs=1&max=16` **duas vezes** — o caso que passava; se agora
   falhar, (D) contamina tudo e o aparelho precisa esfriar/reiniciar o Chrome.
2. `/?selftest=6&docs=0&max=512&model=small` — prompt mínimo (~120 tokens de
   sistema), decode longo. Morrer ~6–7s → (C); sobreviver além de 10s → tempo
   descartado.
3. `/?selftest=6&docs=4&max=192&model=small&map=off` — ainda pendente
   (confirmar a linha "mapa DERRUBADO" no painel).

Em toda falha, olhar se a linha `⚠ SENTINELA perdido` aparece e com que
`reason` — é o dado que separa reset global de kill local.

### Rodada de 2026-07-12: `docs=0&max=512&model=small&map=off` ✅ PASSOU

- Prompt ~96 tokens, prefill 4.4s (warmup de shaders), gerou 19 tokens (EOS
  natural — o decode longo **não** foi exercitado), total 7.6s, sentinela quieto.
- **Enfraquece (C)**: sobreviveu além dos 6.9s da falha documentada, e um
  prefill de 4.4s passou enquanto o teste que falhou morreu aos 4.1s de prefill
  — duração de prefill sozinha não mata.
- **Confundido**: `docs=0` E `map=off` mudaram juntos — não separa "prompt
  pequeno salvou" de "derrubar o mapa salvou". O teste 3 acima (docs=4 +
  map=off) é o desempate.
- Novo knob `&long=1`: pergunta que força o decode até `max_tokens` (a pergunta
  normal morre em ~20 tokens por EOS). Teste de decode longo de verdade:
  `/?selftest=6&docs=0&max=512&model=small&map=off&long=1`.

### Mitigação adicional em produção (mesma data)

`browserGenerate` agora **suspende o mapa** durante a geração no celular
(`suspendMap()`: canvas 0×0 libera a superfície de GPU, observers desligados)
e restaura no `finally` (`resumeMap()`). Cobre a hipótese do canvas de graça —
o painel de resposta cobre o mapa nesse momento de qualquer jeito.

## VEREDICTO (2026-07-12, par de rodadas decisivo)

| Rodada (0.5B, `map=off`) | Prompt | Decode | Resultado |
|---|---|---|---|
| `docs=4&max=192` | ~422 tokens | — | ❌ morreu aos 6.7s, no prefill |
| `docs=0&max=512&long=1` | ~106 tokens | 349 tokens, até seq ≈ 455 | ✅ 18.9s, sentinela quieto |

- **Mapa absolvido em definitivo** (falha com o mapa derrubado) e **duração
  morta em definitivo** (18.9s de corrida, 16.4s de decode contínuo, passou).
- **Causa raiz:** o driver Adreno mata o device quando **um único despacho de
  prefill** excede um limiar de tokens — entre **~106 e ~422** no 0.5B. O
  decode (1 token por despacho) é **seguro**: caminhou até seq ≈ 455, além do
  comprimento de sequência que o prefill não atravessa. É a hipótese B na forma
  final: shape do kernel de prefill em lote, não sequência, não tempo, não
  página. Explica o `docs=1&max=512` errático no 1B (~200 tokens × dispatch 2×
  maior por token = beira do limiar; flaky).
- **Consequência de produto:** só o **prompt** precisa caber sob o limiar;
  respostas longas são livres.

**Mitigações aplicadas** (além das anteriores): system prompt móvel curto
(`SYSTEM_PT_MOBILE`, ~⅓ do tamanho) e escada móvel re-dimensionada — começa em
**2 PLs clipados + system curto (~240 tokens)** e desce para 1 PL; `max_tokens`
subiu (decode é seguro).

**Limiar cercado pela varredura (0.5B, S25):** `docs=1` (~180 tokens) **passa**,
`docs=2` (~260) **morre**. O limiar está entre os dois. O degrau móvel de
2 PLs clipados + system curto (~230 tokens) apostaria em cima da linha — cada
aposta perdida custa reload + retry lentos para o usuário. Decisão: **escada
móvel vai de 1 PL** (0.5B · 1 PL clipado · system curto ≈ 145 tokens, folga
confortável), degraus menores idem. `max_tokens` 256 no primeiro degrau —
decode é seguro.

Consequência honesta para o estudo: no celular a resposta cita no máximo o
PL top-1 da recuperação — se a resposta certa estiver no top-2..4, o modo
navegador não a verá. Desktop segue com k=4 completo.

**Pergunta em aberto: modelo menor compraria mais docs?** Provavelmente não —
1B e 0.5B têm limiares parecidos **em tokens** (~200–260), sugerindo que o
driver limita a dimensão de tokens do despacho, não o trabalho total. Predição
falsificável com o knob estendido (`model=360m` / `model=135m`):
`/?selftest=6&docs=2&max=16&model=135m` — se passar, o limiar escala com o
modelo e vale reavaliar; se morrer (~260 tokens de novo), está selado. Ressalva:
SmolLM2 é fraco em português — mesmo passando, o doc extra pode não compensar a
queda de qualidade da resposta.

**Pendente para fechar:** os carimbos do harness — em quantos segundos cada
falha ocorreu e em qual fase, e se as linhas `wake lock LIBERADO` /
`visibilitychange: hidden` apareceram antes da falha. Se as falhas se agrupam
num tempo de parede parecido (~30–60s), é watchdog/timeout; se coincidem com
perda de visibilidade, é a tela/aba — correção de produto trivial.

## Mitigações implementadas (2026-07-12, `browserGenerate`)

O orçamento é de **tempo de GPU**, não de número de leis — então dá para manter
4 PLs no celular gastando menos por lei:

1. **Escada por tentativa, não por modelo** (`buildAttempts`): cada degrau reduz
   o **trabalho total** (modelo × prefill × decode), não só o modelo. Mobile:
   0.5B·4 PLs·192tok → 0.5B·2 PLs·160 → 360M·2 PLs·128 → 135M·1 PL·96.
   Desktop segue como era (4 PLs, 512 tokens, cadeia de modelos existente).
2. **4 PLs continuam no contexto móvel** porque (a) o 0.5B gasta ~3× menos tempo
   por token que o 1B — o orçamento que cabia 1 doc no 1B cabe ~4 no 0.5B — e
   (b) as ementas são **clipadas em 280 chars** no prompt móvel (`docText(p,
   clip)`): número do PL e assunto sobrevivem; 4 clipadas custam menos que 2
   inteiras.
3. **Wake lock durante a geração inteira** (adquirido no início do
   `browserGenerate`, solto no `finally`) — tela apagando durante decode lento
   era um dos jeitos plausíveis de o Chrome derrubar o device.

O prompt agora é montado **por degrau** (docs variam), e a engine é reutilizada
entre degraus do mesmo modelo (`loadedModelId`). O fallback para o Ollama do
servidor quando tudo falha continua igual.

## O que o código do mapa faz e o selftest não faz

1. `buildModelChain()` chama `navigator.gpu.requestAdapter()` só para ler
   `shader-f16` — e **nunca solta esse adaptador** antes de o WebLLM pedir o dele.
2. Cria a engine numa **Web Worker** (blob + `import` do esm.run) e só cai para a
   thread principal se a worker falhar.
3. O `initProgressCallback` escreve no DOM (`evalBtn.textContent`) a **cada tick**
   de progresso — centenas de vezes durante a carga.
4. `resize()` **reatribui `canvas.width/height` incondicionalmente** a cada disparo
   do `ResizeObserver` — o que **realoca a superfície de GPU do canvas**. Se isso
   ocorrer durante o upload dos pesos, é um mecanismo plausível para destruir o
   buffer no meio do `mapAsync`.

## Ferramentas de diagnóstico (ficam no projeto)

- **`/test`** — banco de reprodução isolado: main thread × worker, `latest` ×
  `0.2.79`, com/sem canvas, seletor de modelo, inspeção da GPU.
- **`/?selftest=N`** — roda WebLLM dentro da página real do mapa, com N níveis de
  código meu ativados (bisect fino).
- Painel de diagnóstico na tela quando a cadeia falha (celular não tem devtools).

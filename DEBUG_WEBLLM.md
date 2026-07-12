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

## Conclusão do bisect

- O aparelho, o driver, o modelo, a quantização, a versão e a página **estão OK**.
- `/test` (todos os modos) passa. `?selftest=1` (WebLLM cru dentro do mapa) **passa**.
- Logo: **o defeito está no código que eu envolvi em volta do WebLLM** —
  `buildModelChain()` / `browserGenerate()` / worker / `disposeEngine()`.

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

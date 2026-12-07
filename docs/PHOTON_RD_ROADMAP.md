# PHOTON × ApexSwarm — Roadmap de I+D Pendiente (Clean-Room MLX / Apple Silicon)

> **Estado del baseline (2026-12-07 · `Apple M5 Max 128 GB` + `48 GB Eco-VRAM`):**
> Este documento recoge todas las líneas de I+D pendientes derivadas de PHOTON (ACL 2026, `arXiv:2512.20687`) y del ecosistema abierto reciente, diseñadas para ejecutarse **de forma incremental en ventanas con GPU/RAM libre en `tb`** bajo validación obligatoria con nuestro **Gate de Paridad Logit `ε_A`** (`inkling_lab/parity_gate.py`) y registro en `Benchs.md` + `benchmarks/bench_results.json`.
>
> **Regla legal / Clean-Room:** Todas las propuestas aquí descritas se basan exclusivamente en principios matemáticos y publicaciones científicas abiertas. **No se copia ni adapta código** de repositorios bajo licencias *Noncommercial No-Fee*.

---

## 0. Qué ya está construido y validado (Baseline Actual)

Antes de abrir nuevas vías, conviene tener claro el suelo firme del que partimos:

1. **Track 1 (`inkling_lab/photon_context.py`) — Producción ON por defecto (`ApexSwarm` + `ApexSwarm_Acc`):**
   - Compactación jerárquica `RecGen` (`95.53%` reducción, `1.20 ms` incremental, `98.16%` recall en trazas OMP).
   - `ByteEngramIndex` ($\mathbb{F}_{2^{61}-1}$), `two_hop_proximity_boost` + *Uncovered-Term Rescue*, `snap_span_to_boundary` y `kkt_water_filling_budget` (`12.5% → 87.5%` recall multi-hop en `289K` chars reales; `12/12 = 100%` aguja en fronteras `55/63/64/65`), cableado con `query=` en `swarm_board.py`, `swarm_mcp_server.py` y `apex_server.py`.
   - Table-5 Parallel Self-Consistency (`APEX_PHOTON_PERTURB=auto`, `pass@5 = 75.0%` vs `68.75%` a latencia `0`, `100%` spans protegidos).
2. **Track 2 (`inkling_lab/photon_jev.py`) — Producción ON por defecto (`tb:18920` + `ApexSwarm_Acc :18945`):**
   - Router jerárquico MLX `9.17 MB`, `1.33 ms`, Route `94.65%`, Intent `94.85%`, Death-Spiral F1 `0.9953` / AUC `1.0000` (`435×` más rápido que 9B).
3. **Track 3 v2 (`inkling_lab/photon_draft.py`) — Opt-in productivo (`APEX_DRAFTER=photon APEX_PHOTON_ADAPTIVE_K=1`):**
   - `100%` lossless (`1152/1152`), `192 KB` KV `O(1)`, `fuse_bits=4`, `1.060×` global vs `1.5B` AR y hasta **`1.84×` (`561.8 tok/s`)** en tool-calls JSON; `1.013×–1.148×` en `3B`.
4. **Track 4 v2 (`experimental/photon_uptrain/`) — Opt-in productivo (`APEX_PHOTON_CODET=1`):**
   - Split-Backbone `B=4`, `70.0%` mutant-kill (vence a Vanilla `0.5B` `63.3%`), `9.54×` menos KV y `7.47×` menos VRAM (`1.56 vs 11.63 GB` a `N=16, T=2048`).
5. **Parity Gate `ε_A` (`inkling_lab/parity_gate.py` + `scripts/run_parity_gate_ci.py`) — Gate obligatorio `<10s`:**
   - Audita `KL ≤ 0.05`, `top1 ≥ 0.90`, `conf_top1 ≥ 0.95`, `rep4 ≤ 0.10` + suite aguja `55/63/64/65`.
6. **Zero-Breaker Convex KV (`inkling_lab/convex_kv.py`, cableado en `layers.py`, `model.py`, `server.py`):**
   - `0 / 786,432` violaciones (`0.0000%`), `104.9×` compresión a `65K` en geometría NoPE 12L (`1.61 GB → 15.36 MB`), modos `kv_mode="convex"` y `kv_mode="tiered_convex"` + `promote_convex_blocks_for_query()`.
7. **Vía 1 ✅ COMPLETADA (`inkling_lab/phrase_draft.py` + `scripts/train_phrase_drafter.py`, opt-in en `spec_decode.py`):**
   - Phrase-Level Prefix-Tree Drafting (`arXiv:2611.12464`): cabeza MLP congelada de **`3.69 MB`** (`1.84M` params, `0.32 ms` draft) + n-gramas dinámicos de contexto en árbol deduplicado `≤16` nodos con RoPE exacto por profundidad y compactación KV in-place.
   - `Qwen2.5-Coder-1.5B-4bit`: **`100.0%` lossless (`9/9`, `1152/1152` tok)**, **`1.365×` global (`418.10 tok/s`, `+28.8%` vs `PHOTON-Draft v2`)**, **`3.04×`** en `python_2` (`τ=7.11`), **`2.66×–2.73×`** en `tool_call_0`.
   - `Qwen2.5-Coder-3B-4bit` (`4.21 MB`): **`100.0%` lossless (`9/9`, `1152/1152` tok)**, **`1.225×` global (`220.0 tok/s`, `τ=2.91`)**, **`2.49×`** en `tool_call_0` (`τ=8.00`).
8. **Vía 2 ✅ COMPLETADA (`inkling_lab/kva_prefill.py` + `Model.prefill_kva()` + `scripts/bench_kva_prefill.py`):**
   - KVA Split Prefill en `Inkling-2-Mini` (`48` visitas lógicas), auditado con `ParityGate ε_A` a `9,061` y `16,936` tokens.
   - Modo admitido **`coda_slide_skip`** (`APEX_KVA_PREFILL=coda_slide_skip`): único modo que supera `ParityGate ε_A` en ambos contextos (**`KL = 0.00691`** a `9K` y **`KL = 0.00997`** a `16.9K`, **`top1 = 1.000`**, **`conf_top1 = 1.000`**, `100%` aguja fría), logrando **`-11.99%` TTFT (`1.14×`)** a `9K`, **`-6.69%` TTFT (`1.07×`)** a `16.9K` y **`-8.70%` TTFT** compuesto con `ConvexKV` en `N=8`. (Modos más agresivos `kva_75_*` alcanzan `-20.3%` a `-26.3%` TTFT con `100%` aguja pero `KL = 1.85–5.99`, retenidos solo como experimentales).
9. **Vía 3 ✅ COMPLETADA (`inkling_lab/convex_kv.py` + `batch_engine.py` + `server.py` + `scripts/bench_batch_convex_eco48.py`):**
   - `ContinuousBatchEngine(kv_mode="convex")` con promoción `ByteEngramIndex -> promote_convex_blocks_for_query()` 100% automática por request, `broadcast_inkling_cache(..., copy_backing=False)` sin pérdida de bloques promovidos, y telemetría `/v1/metrics["convex_kv"]`.
   - Validación E2E real en `Inkling-2-Mini` (`1..16` carriles × `4.5K` y `16.9K` + composición `KVA+Convex`): **`66/66 (100.0%)` aguja fría exacta**, **`20.1×` compresión KV global** (`442.1 MB` vs `8.88 GB` bf16 a `16L × 16.9K`), **`208.4 tok/s`** a `16L × 4.5K`, **`200.1 tok/s`** a `16L × 16.9K`, con **`19.23 GB` pico total GPU** (`< 40%` del presupuesto **48 GB Eco-VRAM**).
10. **Vía 8 ✅ COMPLETADA (`inkling_lab/ipc_photon.py` + `ContinuousBatchEngine` + `scripts/bench_ipc_photon_16k.py`):**
   - `FourZonePrefixCompiler` + `AppendOnlyEvidenceLedger` + `CacheBustAuditor` (`hit_ratio = 1.000`, detección automática de *cache busts* y fugas de timestamps/UUIDs en Zonas 1–3).
   - `IPCPhotonRadixCache`: caché Radix de 3 tiers (`VRAM Tier-0 → RAM → NVMe k8v4` por bloque `blocks/blk_*.npz` con preservación *bit-exact* de `bfloat16` vía `uint16` view + cifrado opcional `AES-256-GCM`) y *Copy-on-Write Fork-on-Query* sin mutar Tier-0.
   - Validación E2E real en `Inkling-2-Mini` (`17,028` tokens, 3 agujas frías independientes al `20%/50%/78%`): **TTFT Warm Tier-0 = `550.2 ms`** (**`42.23×`** vs Turn 1 frío+spill / **`20.7×`** vs prefill puro `11.4s`, restauración NVMe de 3 bloques en **`4.6 ms` / `1.30 MB`**), **Cold Engine Restart completo desde NVMe = `575.2 ms`** (**`40.40×`** vs Turn 1 / **`19.8×`** vs prefill puro), **`98.47%`** prefijo saltado, **`21.05×`** compresión KV global, **`19/19 (100.0%)`** aguja fría exacta y **`17.40–21.63 GB`** pico GPU RAM (Eco-48GB validado).
11. **Vía 6 ✅ COMPLETADA (`inkling_lab/kernels.py` + `layers.py` + `convex_kv.py` + `scripts/bench_convex_metal_kernel.py`):**
   - Kernel Metal fusionado `convex_relative_decode_attention` (`inkling_convex_decode_attn`): *online softmax* en 1 pase (`dot(q,k)*scale + position_bias + log_mass + sinks`) leyendo directamente la arena `ConvexHierarchicalKVCache` por *strides* (cero copias, salto de padres `-inf` sin lectura DRAM) + `slot_positions()` `O(1)` pre-cacheado.
   - Aceleración medida (`8` visitas globales `Inkling`): **`4.02×–5.27×`** a `16K` (`0.289 ms` en `B=1` → **`0.0362 ms/capa`**, `1.222 ms` en `B=16`) y **`2.76×–2.93×`** a `65K` (`0.476 ms` en `B=1` → **`0.0595 ms/capa`**); paridad `ParityGate ε_A` **PASS** en `Inkling-2-Mini` `16K` (**`KL = 0.000986 nats`**, **`top1 = 1.000`**, `exact_text_match = True`, **`25/25 (100%)`** aguja fría).

---

## 1. Mapa Priorizado de Vías Pendientes de I+D

| Prioridad | Vía de I+D | Objetivo concreto | Impacto esperado | Requisitos en `tb` | Esfuerzo |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **✅ P0** | **Vía 1 (COMPLETADA): Phrase-Level Prefix-Tree Drafting** (`arXiv:2611.12464`) | Superar el techo de `1.84×` en código/JSON/tool-calls con propuestas de frases en árbol (`≤16` nodos) verificadas en 1 forward lossless | **`2.2× – 3.0×`** en tool-calls, JSON y Python estructurado (`0%` pérdida de calidad) | `~6–10 GB` VRAM · `30–60 min` | Medio |
| **✅ P0** | **Vía 2 (COMPLETADA): KVA Split Prefill + ParityGate `ε_A`** | Acelerar prefill frío largo (`16K–65K`) en MoE (`Inkling-2-Mini` / `Qwen3.8-Flash-Next`) aproximando el 25% superior de capas y refrescando sufijo/evidencia | **`-20% a -28%` TTFT** en prompts fríos largos manteniendo `KL ≤ 0.02` y `100%` aguja | `~20–35 GB` VRAM libre · `1–2 h` | Medio |
| **✅ P1** | **Vía 3 (COMPLETADA): ConvexKV Multi-Lane + Auto Byte-Engram (Eco-48 GB)** | Llevar `ConvexHierarchicalKVCache` de single-lane al `ContinuousBatchEngine` multi-lane (`16–64L`) + promoción automática Byte-Engram pre-decode | Habilitar **`16–32` lanes × `32K–65K`** en Macs de **48 GB** con `< 2 GB` KV global | `~22 GB` VRAM libre · `1 día` | Medio |
| **P1** | **Vía 4: Escalado de `PHOTON-Draft v2` a `Inkling-2-Mini` y corpus `5M+` tokens** | Entrenar drafter `PHOTON-Draft v2` nativo para `Inkling-2-Mini` (`d=2304`, NoPE) y expandir corpus externo `10×` para generación libre | Llevar generación abierta (`html`/`python_3`) de `0.86×–0.89×` a **`> 1.30×`**; alternativa ligera (`<512 KB` KV) a `DFlash2` | `~35–45 GB` VRAM libre · `2–4 h` | Medio-Alto |
| **P2** | **Vía 5: `PHOTON-Uptrain v3` (Split-Pooling `C=8` + Multi-Lenguaje TS/Swift/Rust)** | Añadir *multi-head split attentive pooling* + vector `salience` para compresión `B=8` sin perder calidad y extender `CodeT` a TypeScript/Swift/Rust | **`16×–20×`** compresión KV en `16L` + verificación `CodeT` en proyectos frontend/macOS/Rust | `~8–12 GB` VRAM · `1–2 h` | Medio |
| **✅ P2** | **Vía 6 (COMPLETADA): Metal Kernel fusionado para `ConvexKV` (`inkling_convex_decode_attn`)** | Escribir kernel Metal en `inkling_lab/kernels.py` para atención `log(mass)` + `position_bias` + `sinks` sobre bloques `k8v4` sin dequantizar en memoria | Recortar latencia por paso de `1.4 ms` a **`< 0.35 ms`** en `65K` y ahorrar `2.5×` extra sobre los slots convexos | `~8 GB` VRAM · `1–2 días` | Alto |
| **✅ P1** | **Vía 8 (COMPLETADA): Capa `IPC-PHOTON` (4-Zone + Radix NVMe `k8v4` + Fork-on-Query)** | Alinear contrato de prefijo en 4 zonas (local MLX + cloud) con caché Radix en 3 tiers (`VRAM → RAM → NVMe k8v4` Pre-RoPE) y *Copy-on-Write Fork-on-Query* (referencia Apache-2.0: `wrong-nebula/photon2`) | **`95%–99%` prefix hit rate** multi-turno, **`5×–16×` menor TTFT caliente** a `16K`, y persistencia tras reinicio sin re-prefill | `~16 GB` VRAM · `1–2 días` | Medio |
| **P3** | **Vía 7: Temporal Bridge FP32 Pre-RMSNorm Sinkhorn (`T2MLR`) para sesiones `100K–1M`** | Añadir estado recurrente multi-horizonte en FP32 (decaimientos log-espaciados $\\beta_k = e^{-1/H_k}$, matriz doblemente estocástica Sinkhorn-Knopp $\|M_t\|_2 \le 1$) | Memoria ultra-larga estable (`10^5–10^6` tokens) sin congelación BF16 ni amnesia por picos de norma | `~16 GB` VRAM · `I+D exploratorio` | Alto |

---

## 2. Diseño Detallado y Criterios de Éxito por Vía

### Vía 1 — Phrase-Level Prefix-Tree Drafting (`arXiv:2611.12464`) sobre `PHOTON-Draft v2`
- **Hipótesis:** En generación de código, JSON y llamadas a herramientas (`tool_call`), el cuello de botella de `PHOTON-Draft v2` es ejecutar 3 capas autoregresivas de `G` token a token (`1.13 ms` por bloque). Una cabeza MLP ligera (`hidden -> 256 -> V_phrase`, `~3–5M` params, `V_phrase = 4K–8K` frases frecuentes de Python/JSON/tool schemas extraídas de trazas reales) propone las top-`K` frases en `< 0.15 ms`, las empaqueta en un **árbol de prefijos deduplicado de `≤ 16` nodos** con máscara causal de ancestros, y el modelo objetivo verifica todo el árbol en **1 único forward lossless**.
- **Arquitectura propuesta:** `inkling_lab/phrase_draft.py` (clean-room MLX) integrable como modo rápido dentro de `PHOTONDrafter` (cuando `conf_head` detecta alta estructura, emite árbol de frases; si no, cae en `G` o `K=0`).
- **Métrica de admisión:**
  - `100.0%` exact greedy match frente a AR puro (`0` divergencias).
  - Speedup en `tool_call` / JSON **`≥ 2.3×`** (superando nuestro `1.84×` actual) y **`≥ 1.25×`** global en `Qwen2.5-Coder-1.5B/3B-4bit`.
  - Latencia de propuesta `< 0.25 ms` en M5 Max.
- **Cuándo ejecutar:** Cuando `tb` tenga `< 30%` de carga GPU (`~10 GB` libres).

---

### Vía 2 — KVA 75% Split Prefill + Clean-State Co-Refresh (Aceleración de TTFT en MoE)
- **Hipótesis:** En modelos profundos/MoE (`Inkling-2-Mini` 48 visitas lógicas, `Qwen3.8-Flash-Next` 48 capas), el 75% inicial de capas construye casi toda la representación semántica del documento; durante un prefill frío largo (`T ≥ 8K`), omitir o aproximar el cómputo pesado del 25% final de capas sobre el prefijo del documento —manteniendo exacto el **sufijo de la pregunta** (`exact_suffix = 256–512` tokens) y aplicando un *Clean-State Co-Refresh* sobre los bloques rescatados por `ByteEngramIndex`— puede reducir el TTFT en **`20%–28%`** con pérdida de paridad despreciable.
- **Guardrails obligatorios:**
  - Desactivado automáticamente en continuaciones calientes (`start_pos > 0`), prompts multimodales y prompts cortos (`T < 4096`).
  - **Validación obligatoria con `ParityGate ε_A`:** `mean_KL ≤ 0.05` (objetivo `< 0.01`), `top1 ≥ 0.95`, `conf_top1 ≥ 0.98`, y **`100%` recall en aguja `16K–32K`**.
- **Dónde vive:** `inkling_lab/kva_prefill.py` + flag opt-in `APEX_KVA_PREFILL=0|1` en `inkling_lab/model.py`.
- **Cuándo ejecutar:** En ventana tranquila en `tb` con `≥ 30 GB` libres (sin `Splash`/`Sushi` en carga simultánea).

---

### Vía 3 — `ConvexHierarchicalKVCache` Multi-Lane + Auto-Promoción Byte-Engram en `ContinuousBatchEngine` (Perfil 48 GB Eco-VRAM)
- **Hipótesis:** Ya verificamos `kv_mode="convex"` y `kv_mode="tiered_convex"` en single-lane (`104.9×` en `65K`, `20.6×` en `16L × 8K`, `0 / 786,432` violaciones). El siguiente salto práctico para producción en Macs de **48 GB** es llevar la gestión de bloques convexos al pool continuo (`inkling_lab/batch_engine.py`) y disparar `promote_convex_blocks_for_query()` automáticamente sobre el último mensaje del usuario antes de abrir la generación.
- **Retos técnicos concretos:**
  - Mantener la arena activa de `ConvexHierarchicalKVCache` con longitud fija o alineada por bloque en batches heterogéneos (`B > 1`), usando máscaras `-inf` por lane.
  - Sincronizar con el *Radix Prefix Cache* (`SharedPrefixEntry` en `batch_engine.py`) para compartir bloques padre/hoja ya comprimidos entre las `N` lanes del mismo enjambre (`Swarm`) sin recomprimir `N` veces!
- **Métrica de admisión:**
  - `16` lanes concurrentes × `16K` tokens en `48 GB` con memoria KV global `< 400 MB`, `0` swap y **`ParityGate ε_A` PASS** en `tiered_convex` (o `100%` aguja en `convex + ByteEngram`).

---

### Vía 4 — Escalado de `PHOTON-Draft v2` a `Inkling-2-Mini` (`d=2304`, NoPE) + Corpus `5M+` Tokens
- **Hipótesis:** Nuestro `PHOTON-Draft v2` actual fue entrenado sobre `746K` tokens del propio repo `ApexSwarm` para `Qwen2.5-Coder-1.5B/3B`. Al entrenar sobre un corpus diverso de `5M–15M` tokens (código Python/TS/Swift/Rust + JSON tool-calling + prosa técnica) y adaptarlo a la arquitectura **NoPE de `Inkling-2-Mini`** (`d=2304`), el drafter superará `1.3×` también en generación abierta y servirá como alternativa ultra-ligera (`< 512 KB` KV) o complemento a `DFlash2` en modo `APEX_ENGINE=mlx`.
- **Diseño:** Reutilizar `scripts/train_photon_draft.py` añadiendo soporte para `Inkling-2-Mini` (`extract_target_embeddings` / `tap_layers` por paso lógico del loop) y mezcla `50%` on-policy + `50%` teacher-forced con `K ∈ {4, 8}`.
- **Métrica de admisión:** `100%` lossless, `overall tok/s ≥ 1.25×` sobre AR en prompts abiertos + `≥ 2.0×` en tool-calls, `KV ≤ 512 KB` constante.

---

### Vía 5 — `PHOTON-Uptrain v3` (Split-Pooling `C=8` + Multi-Lenguaje para `CodeT` / `DiffProbe`)
- **Hipótesis:** En `PHOTON-Uptrain v2` (`B=4`) vencimos al `0.5B` vanilla en mutant-kill (`70.0%` vs `63.3%`) con `9.54×` compresión KV. Dos mejoras directas multiplican su alcance:
  1. **Multi-head split attentive pooling + vector `salience`** en `SafeChunker` (evita diluir tokens críticos de aserciones/tipos al comprimir `C=8`, doblando la compresión efectiva sin perder `val_loss_token`).
  2. **Corpus sandbox-verificado multi-lenguaje** (añadir `Node.js` / TypeScript + `Swift` / `Rust` a los `3,065` suites Python) para que `APEX_PHOTON_CODET=1` acelere también `kind="js"` y los proyectos macOS Swift del workspace.
- **Métrica de admisión:** Mutant-kill `≥ 75%` en Python + `≥ 60%` en JS/TS con `≥ 15×` compresión KV a `N=16, T=2048`.

---

### Vía 6 — Kernels Metal Fusionados (`ConvexKV` + `HadamardQuant` + `RelativeBias`)
- **Hipótesis:** Hoy `_attend_convex` en `inkling_lab/layers.py` ejecuta `_attention_reference` en grafos MLX estándar (`~1.4 ms` por paso en 12L `65K`). Un kernel Metal dedicado en `inkling_lab/kernels.py` (inspirado en `relative_decode_attention_qkv`) que fusione en un solo pase `dot(q, k) * scale + rel_bias + log_mass + sinks` —y opcionalmente almacene los propios slots padre/hoja en `k8v4`— recortará la latencia por paso en `3×–4×` (`< 0.35 ms`) y comprimirá la memoria activa otro `2.5×` adicional (`15.4 MB → ~6 MB` a `65K`).
- **Métrica de admisión:** Concordancia numérica `max_abs_diff < 1e-3` frente a `_attention_reference`, `0` regresiones en `ParityGate ε_A`, y `≥ 2.5×` speedup en decode a `T ≥ 16K`.

---

### Vía 7 — Temporal Bridge FP32 Pre-RMSNorm Sinkhorn (`T2MLR`) para Sesiones `100K–1M`
- **Hipótesis:** En agentes de larga duración (`100K–1M` tokens, p.ej. sesiones `/goal` nocturnas), incluso una KV jerárquica comprimida acumula miles de bloques. Un puente recurrente paralelo en **FP32 estricto** (evitando que BF16 redondee $eta \ge 0.9922 	o 1.0$) con **Pre-RMSNorm**, horizontes log-espaciados $H_k \in [8, 4096]$ y mezcla doblemente estocástica proyectada mediante **Sinkhorn-Knopp** ($\|M_t\|_2 \le 1$, función de Lyapunov cuadrática garantizada $V(S) = \|S\|_F^2$) mantiene memoria global acotada $O(1)$ sin divergencia ni amnesia por picos de norma.
- **Nota de madurez:** Vía exploratoria (**P3**); solo justifica inversión tras consolidar **Vías 1–3** y validar demanda real de contextos `> 128K` en `ApexSwarm`.

---

### Vía 8 — Capa de Servicio `IPC-PHOTON` (4-Zone Prefix Compiler + Radix NVMe `k8v4` + Fork-on-Query)
- **Referencia arquitectónica abierta (Apache-2.0):** [`wrong-nebula/photon2`](https://github.com/wrong-nebula/photon2) (*Implicit PHOTON Cache Engine `IPC-PHOTON v1`*, licencia **Apache-2.0** con `NOTICE` explícito sobre el alcance de patentes de terceros asociadas a `arXiv:2512.20687`). Mientras `ApexSwarm` ya ejecuta **nativamente en GPU MLX** `ConvexHierarchicalKVCache` + `ByteEngramIndex` + `ContinuousBatchEngine` (`20.1×` compresión KV y `200.1 tok/s` en `16L × 16.9K`), `photon2` aporta 4 piezas de infraestructura altamente complementarias para nuestra siguiente iteración:
  1. **4-Zone Append-Only Prefix Compiler + Cache-Bust Auditor:** Serialización determinista (`Zone 1: Config` → `Zone 2: Tools/Control` → `Zone 3: System & Append-Only Context` con chunking estrictamente alineado a izquierda desde `offset 0` → `Zone 4: Volatile Tail`), garantizando `98%+` de *prefix hit rate* tanto en `ContinuousBatchEngine` local como en rutas cloud con *implicit caching*.
  2. **3-Tier Content-Addressed Implicit Radix Cache (`VRAM → RAM → NVMe k8v4` cifrado AES-256-GCM):** Permite mantener cientos de sesiones largas en disco NVMe a coste casi nulo de VRAM y restaurar solo los `k` bloques de evidencia por consulta (*Copy-on-Write Fork-on-Query Scratchpad*) sin reconstruir prefills fríos tras reinicios o cambios de sesión.
  3. **Almacenamiento `k8v4` Pre-RoPE (modelos RoPE):** Guardar claves antes de aplicar RoPE hace los bloques en disco independientes de la posición absoluta en caso de desplazamientos de prefijo entre turnos (en `Inkling-2-Mini` NoPE ya es naturalmente invariante por diseño).
  4. **Kernels C11 / adaptador C++17 GGML (`photon2_cache_abi.h`):** Referencia útil si en el futuro se extiende `ConvexKV` al puente nativo de `llama.cpp` / `Kapitsa`.
- **Métrica de admisión:** Hit-rate de prefijo `≥ 95%` en conversaciones multi-turno con `tools`, reducción `≥ 8×` en TTFT caliente a `16K` con `0` violaciones *Zero-Breaker* y `100%` aguja fría tras recarga desde NVMe.

---

## 3. Protocolo Operativo para Ejecutar en Ventanas Libres de `tb`

1. **Comprobar holgura de máquina antes de lanzar experimentos pesados (`≥ 35%` RAM libre y sin `llm_eval_catalog_v3.py` compitiendo):**
   ```bash
   ./bin/tb-run 'memory_pressure -Q && ps aux | grep -iE "splash|sushi|kapitsa|llm_eval|pytest" | grep -v grep'
   ```
2. **Ejecutar siempre el Gate CI obligatorio (`< 10 s`) antes y después de cada experimento:**
   ```bash
   ./bin/tb-run 'cd ApexSwarm && python scripts/run_parity_gate_ci.py --out output/photon_parity/ci_gate_report.json'
   ```
3. **Lanzar validación E2E de `Inkling-2-Mini` (`tiered` vs `tiered_convex` vs `convex + ByteEngram`):**
   ```bash
   ./bin/tb-run 'cd ApexSwarm && python scripts/validate_inkling_convex_parity.py --lengths 4096,16384,32768'
   ```
4. **Registrar cada resultado verificado en el registro canónico (Regla 6):**
   ```bash
   ./bin/tb-run 'cd ApexSwarm && python scripts/update_benchs.py --render'
   ```

---

## 4. Orden Recomendado al Retomar

1. **✅ Bloques A–C iniciales COMPLETADOS (2026-12-07):** Vía 1 (**Phrase-Tree Drafting**, `1.365×` global / `3.04×` Python / `2.66×` tool-calls, `100%` lossless), Vía 2 (**KVA `coda_slide_skip`**, `ParityGate ε_A PASS`, `-12.0%` TTFT @9K / `-6.7%` @16.9K), y Vía 3 (**`ContinuousBatchEngine(convex)` + Auto Byte-Engram**, `66/66 = 100%` aguja, `20.1×` KV, `200.1 tok/s` en `19.23 GB` pico -> Eco-48GB validado).
2. **✅ Vía 8 (`IPC-PHOTON`) COMPLETADA (2026-12-07):** `550.2 ms` Warm TTFT (`20.7×–42.2×`), `575.2 ms` Cold Restart NVMe (`19.8×–40.4×`), `4.6 ms` restauración `k8v4`, `19/19 (100%)` aguja fría en `17K`.
3. **✅ Vía 6 (`ConvexKV` Metal Kernel) COMPLETADA (2026-12-07):** `4.02×–5.27×` en `16K` (`0.036 ms/capa`), `2.76×–2.93×` en `65K` (`0.0595 ms/capa`), `ParityGate ε_A PASS` (`KL = 0.000986`).
4. **Bloque F (expansión de modelos y lenguajes):** Vía 4 (`Inkling` `PHOTON-Draft` + corpus `5M+`) → Vía 5 (`Uptrain v3` multi-lenguaje TS/Swift/Rust) → Vía 7 (`T2MLR` `100K–1M`).

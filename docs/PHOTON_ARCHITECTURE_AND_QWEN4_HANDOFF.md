# PHOTON × ApexSwarm — Resumen Completo de Implementación, Impacto Medido y Guía de Integración con `Qwen4-35B-A3B` (Agent Handoff)

> **Fecha:** `2026-12-07` · **Hardware de validación:** `Apple M5 Max · 128 GB (tb)` + espejo `48 GB Eco-VRAM` · **Motor:** `MLX 0.32.2 GPU` · **Suite verificada:** **`149/149 pytest PASS`** (`14` suites) + **CI `ParityGate ε_A` PASS**
>
> **Regla Clean-Room / IP:** Todo el código en `ApexSwarm` es implementación original *clean-room* sobre Apple Silicon MLX basada en publicaciones abiertas (`arXiv:2512.20687`, `arXiv:2611.12464`) y la especificación abierta Apache-2.0 `IPC-PHOTON v1` (`wrong-nebula/photon2`, respetando su `NOTICE` de alcance de patentes de terceros). **Cero código copiado** de repositorios bajo licencias *Noncommercial No-Fee*.

---

## 1. Mapa de Commits y Archivos Añadidos / Modificados

Todos los cambios están consolidados en la rama `main` de `tb:/Users/gomezvd/next-lm_v1.0/ApexSwarm` y sincronizados al espejo local `/Users/victor.d.gomez/Documents/next-lm_v1.0/ApexSwarm`:

| Commit | Alcance | Archivos clave |
|---|---|---|
| **`d01705d`** | **Stack PHOTON Base (Tracks 1–4, ParityGate `ε_A`, `ConvexKV`)** | `inkling_lab/photon_context.py`, `inkling_lab/photon_jev.py`, `inkling_lab/photon_draft.py`, `inkling_lab/parity_gate.py`, `inkling_lab/convex_kv.py`, `experimental/photon_uptrain/`, `scripts/run_parity_gate_ci.py`, `docs/PHOTON_RD_ROADMAP.md` |
| **`277d427`** | **Vías P0/P1 (1: Phrase-Tree · 2: KVA Split Prefill · 3: Multi-Lane `ConvexKV` Eco-48GB)** | `inkling_lab/phrase_draft.py`, `inkling_lab/spec_decode.py`, `inkling_lab/kva_prefill.py`, `inkling_lab/model.py`, `inkling_lab/convex_kv.py`, `inkling_lab/batch_engine.py`, `inkling_lab/server.py`, `scripts/train_phrase_drafter.py`, `scripts/bench_kva_prefill.py`, `scripts/bench_batch_convex_eco48.py`, `tests/test_{phrase_draft,kva_prefill,batch_convex_kv}.py` |
| **`2bf542c`** | **Vía 8 (`IPC-PHOTON`: 4-Zone Prefix Compiler + 3-Tier NVMe `k8v4` Radix Cache + Fork-on-Query)** | `inkling_lab/ipc_photon.py`, `inkling_lab/convex_kv.py`, `inkling_lab/batch_engine.py`, `scripts/bench_ipc_photon_16k.py`, `tests/test_ipc_photon.py` |
| **`f4051eb`** | **Vía 6 (Kernel Metal fusionado `convex_relative_decode_attention` + `slot_positions()` `O(1)`)** | `inkling_lab/kernels.py`, `inkling_lab/layers.py`, `inkling_lab/convex_kv.py`, `scripts/bench_convex_metal_kernel.py`, `tests/test_convex_metal_kernel.py` |

### Checkpoints ligeros y reportes JSON generados (no commiteados en git, presentes en `tb` y espejo 48 GB)
- `output/photon_phrase_draft/` (`3.69 MB`, `Qwen2.5-Coder-1.5B-4bit`, `1.84M` params) + `bench_results.json`
- `output/photon_phrase_draft_3b/` (`4.21 MB`, `Qwen2.5-Coder-3B-4bit`, `2.11M` params) + `bench_results.json`
- `output/photon_kva_prefill/bench_results.json`
- `output/photon_convex_kv/batch_eco48_bench.json`
- `output/photon_ipc/bench_16k_results.json`
- `output/photon_convex_metal/bench_results.json`
- Registro canónico actualizado en `benchmarks/bench_results.json` y `Benchs.md` (`113` mediciones totales).

---

## 2. Qué Aporta PHOTON a ApexSwarm (Resultados Reales Medidos)

| Módulo / Vía | Estado | Flag / Punto de Entrada | Qué resuelve en ApexSwarm | Métricas reales medidas (`Apple M5 Max · MLX 0.32.2`) |
|---|---|---|---|---|
| **Track 1 · `RecGen` + `ByteEngram` + Tabla 5** | ✅ **Default ON** | `inkling_lab/photon_context.py`, `swarm_board.py`, `apex_server.py`, `APEX_PHOTON_PERTURB=auto` | Compacta trazas largas de agentes sin perder identificadores/errores exactos y añade diversidad *self-consistency* a latencia 0. | **`95.53%`** menos chars (`2.64M → 118K`, `1.20 ms` inc, `98.16%` recall) · `ByteEngramIndex` ($\mathbb{F}_{2^{61}-1}$): **`12.5% → 87.5%`** recall multi-hop en `289K` chars, **`12/12 (100%)`** aguja en fronteras · Tabla 5 `pass@5`: **`75.0%` vs `68.75%`** (`+6.25 pp`). |
| **Track 2 · `PHOTON-JEV` Router** | ✅ **Default ON** | `inkling_lab/photon_jev.py` (`--jev-mode photon`) | Clasificación de ruta/intención y detección de *death-spiral* sin gastar llamadas al modelo 9B. | **`9.17 MB`**, **`1.33 ms`** (`12.19 ms` @16K), **`435.3×`** más rápido que 9B · Route **`94.65%`**, Intent **`94.85%`**, Death-Spiral **AUC `1.000`** (`0/118` FPs). |
| **Track 3 v2 + Vía 1 · `Phrase-Tree Drafting`** | 🟢 **Opt-In** | `inkling_lab/phrase_draft.py` + `spec_decode.py` (`drafter_kind="phrase"`) | Decodificación especulativa **100% lossless** mediante árbol deduplicado `≤16` nodos (cabeza MLP `3.69 MB` + n-gramas de contexto) verificado en 1 forward. | `Qwen2.5-Coder-1.5B-4bit`: **`100%` exact (`9/9`, `1152/1152` tok)**, **`1.365×` global (`418.1 tok/s`, `+28.8%` vs Draft v2)**, **`3.04×` en Python (`τ=7.11`)**, **`2.66×–2.73×` en tool-calls**, `0.32 ms` draft · `3B-4bit`: **`1.225×` global (`220 tok/s`)**, **`2.49×` tool-calls (`τ=8.00`)**. |
| **Track 4 v2 · `PHOTON-Uptrain v2`** | 🟢 **Opt-In Aux** | `experimental/photon_uptrain/` (`APEX_PHOTON_CODET=1`) | Generación masiva de tests/oráculos `CodeT`/`DiffProbe` en `16` carriles con mínima VRAM. | **Mutant-kill `70.0%`** (vence a Vanilla `0.5B` `63.3%`), **`9.54×` menos KV**, **`7.47×` menos RAM** (`1.56 vs 11.63 GB` a `16L × 2K`). |
| **Track B · `ParityGate ε_A`** | ✅ **CI Gate Obligatorio** | `inkling_lab/parity_gate.py`, `scripts/run_parity_gate_ci.py` | Impide aprobar compresiones o podas que degraden logits o pierdan agujas (`KL ≤ 0.05`, `top1 ≥ 0.90`, `conf_top1 ≥ 0.95`, `rep4 ≤ 0.10`). | Gate CI completo en **`1.1–5.5 s`**: `0 / 36,864` violaciones *Zero-Breaker*, `q8 KL = 0.00110`, `8/8` aguja, rechaza `q4` roto automáticamente. |
| **Vía 2 · KVA Split Prefill (`Inkling-2-Mini`)** | 🟢 **Opt-In** | `inkling_lab/kva_prefill.py` (`APEX_KVA_PREFILL=coda_slide_skip`) | Acelera prefill frío largo (`T ≥ 4K`) saltando las 5 visitas sliding evacuadas de la coda (`42..46`) preservando paridad exacta. | **`ParityGate ε_A PASS`**: **`KL = 0.00691`** (`9K`) y **`0.00997`** (`16.9K`), **`top1 = 1.000`**, `100%` aguja, **`-11.99%` TTFT (`1.14×`)** @9K, **`-6.69%` (`1.07×`)** @16.9K, **`-8.70%`** compuesto con `ConvexKV`. |
| **Vía 3 · `ConvexKV` Multi-Lane + Auto Byte-Engram (Eco-48GB)** | 🟢 **Opt-In** | `ContinuousBatchEngine(kv_mode="convex")` + `BatchRequest.query_text` | Comprime el KV global jerárquicamente (`Zero-Breaker`) y restaura automáticamente bloques fríos relevantes por pregunta en `1..16` carriles. | Real `Inkling-2-Mini` (`1..16L × 4.5K–16.9K`): **`66/66 (100%)` aguja fría automática**, **`20.1×` compresión KV global** (`442.1 MB` vs `8.88 GB` bf16 en `16L × 16.9K`), **`208.4 tok/s`** (`4.5K`) / **`200.1 tok/s`** (`16.9K`), **`19.23 GB` pico total GPU** (`<40%` de un Mac **48 GB**!). |
| **Vía 8 · Capa `IPC-PHOTON` (4-Zone + Radix NVMe `k8v4` + Fork-on-Query)** | 🟢 **Auto en `convex`** | `inkling_lab/ipc_photon.py` (`APEX_IPC_PHOTON_DIR`, `APEX_IPC_PHOTON_KEY`) | Elimina prefills repetidos entre turnos e **incluso tras reinicio completo del motor**, restaurando solo `~3` bloques `k8v4` por consulta desde NVMe sin mutar Tier-0. | Real `Inkling-2-Mini` (`17,028` tok, 3 agujas al `20%/50%/78%`): **Warm Tier-0 TTFT = `550.2 ms`** (**`42.23×`** vs Turn 1 frío+spill / **`20.7×`** vs `11.4s` prefill puro, `4.6 ms / 1.30 MB` restauración NVMe), **Cold Engine Restart desde NVMe = `575.2 ms`** (**`40.40×` / `19.8×`**), **`98.47%`** prefijo saltado, **`19/19 (100%)`** aguja, **`17.4–21.6 GB`** pico RAM. |
| **Vía 6 · Kernel Metal `convex_relative_decode_attention`** | ✅ **Default ON en `convex`** | `inkling_lab/kernels.py` (`APEX_CONVEX_METAL_KERNEL=1`, opt-out `=0`) | Reemplaza 15 kernels MLX + copias slice por **1 único kernel Metal** *online softmax* sobre arenas `ConvexKV` con `slot_positions()` `O(1)`. | Atención global (`8` visitas): **`4.02×–5.27×`** a `16K` (`0.289 ms` B=1 → **`0.0362 ms/capa`**, `1.222 ms` B=16) y **`2.76×–2.93×`** a `65K` (`0.476 ms` B=1 → **`0.0595 ms/capa`**) · **`ParityGate ε_A PASS`** (`KL = 0.000986`, `top1 = 1.000`, `100%` texto exacto, `25/25` aguja). |

---

## 3. Posibilidades de Integración con `Qwen4-35B-A3B`

### 3.1 Arquitectura real verificada en `tb`
En `tb` existen tanto los checkpoints MLX (`~/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-{4bit,8bit}`) como el GGUF en Splash (`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` sirviendo en `tb:18970` + `RadixArk/Qwen4-35B-A3B-Dflash2`).

Su `config.json` (`model_type = "qwen4_moe_text"`) define:
- **`40` capas** (`hidden_size = 2048`, `256` expertos, `top_k = 8` → ~3B activos por token).
- **Híbrido 3:1 (DeltaNet / SSM + Full Attention):**
  - **`30` capas `linear_attention`** (`linear_num_key_heads=16`, `linear_num_value_heads=32`, `head_dim=128`): estado recurrente `O(1)` en `ArraysCache` (**sin** KV cache lineal con $T$).
  - **Solo `10` capas `full_attention`** (índices `3, 7, 11, 15, 19, 23, 27, 31, 35, 39`): `num_attention_heads = 16`, **`num_key_value_heads = 2`**, **`head_dim = 256`**, **`partial_rotary_factor = 0.25`** (75% NoPE = `192` dims, 25% RoPE = `64` dims).
- Memoria KV `bf16` sin comprimir de las 10 capas `full_attention`: `~168 MB/lane` a `16K`, `~670 MB/lane` a `65K`, `~1.34 GB/lane` a `128K` (más `~45 MB/lane` fijos de los 30 estados `ArraysCache` `linear_attention`).

### 3.2 Matriz de compatibilidad exacta

| Componente PHOTON | Bajo **Splash (`:18970` GGUF)** | Bajo **MLX (`Qwen4-35B-4bit/8bit`)** | Acción recomendada |
|---|:---:|:---:|---|
| **Track 1 (`RecGen` + `ByteEngram` + Tabla 5)** | ✅ **Ya activo** (`:18980`) | ✅ **Directo** | Ninguna acción necesaria; ya aporta compresión y recall en el Triad. |
| **Track 2 (`PHOTON-JEV` Router)** | ✅ **Ya activo** (`:18980`) | ✅ **Directo** | Ninguna acción necesaria. |
| **Vía 8 Capa 1 (`FourZonePrefixCompiler` + `CacheBustAuditor`)** | ✅ **Listo (0 cambios en Splash)** | ✅ **Directo** | **Quick win inmediato:** cablear en `inkling_lab/apex_server.py` para garantizar `95%–99%` de *prefix cache hit* en Splash `:18970` / `:18951` y detectar *cache busts* en `/v1/metrics`. |
| **Vías 3 + 8 (`ConvexKV` + `IPC-PHOTON` NVMe `k8v4` + `Fork-on-Query`)** | ❌ No *(binario C++ cerrado)* | 🟢 **Alto ROI (~1 día)** | **Diseño exacto abajo (§3.3):** comprime las 10 capas `full_attention` (`670 MB → ~25 MB/lane` @65K) + guarda los 30 estados `ArraysCache` en `tier0.npz` (ya soportado *bit-exact* en `ipc_photon.py`!) para **Warm & Post-Restart `< 1s` TTFT a `16K–65K`**. |
| **Vía 6 (Kernel Metal `convex_relative_decode_attention`)** | ❌ No *(Splash)* | 🟢 **Trivial (~15 líneas)** | `head_dim = 256` ya es múltiplo de `32` (`ELEMS = 8`). Añadir flags de template `HAS_REL_BIAS` (`0|1`) y `HAS_SINKS` (`0|1`) en `inkling_lab/kernels.py` para acelerar las 10 capas `full_attention` de `Qwen4` (y cualquier modelo Llama/Qwen/Gemma!). |
| **Vía 1 (`Phrase-Tree Drafting`)** | ❌ No *(Splash usa `DFlash2`)* | 🟠 **Bajo ROI** | Las 30 capas `linear_attention` bloquean la verificación de árbol multi-rama sin *checkpointing* de estado recurrente, y `RadixArk/Qwen4-35B-A3B-Dflash2` ya rinde **`124 tok/s` (1L) / `646 tok/s` (8L)** en Splash. No priorizar sobre `DFlash2`. |
| **Vía 2 (`KVA coda_slide_skip`)** | ❌ No | ❌ **No aplica** | Específico del bucle 3-pass + coda *sliding-1024* de `Inkling-2-Mini`. En `Qwen4-35B` saltar capas recurrentes `linear_attention` corrompe el estado $S_t$; la aceleración de TTFT correcta en `Qwen4` es **Vía 8 (`IPC-PHOTON` Warm/NVMe)**. |

---

### 3.3 Plan Técnico Concreto para el Siguiente Agente (Integración `Qwen4-35B-A3B`)

#### Opción 1 — Quick Win para el Triad actual en Splash (`~2 horas`, cero riesgo)
1. **Conectar `FourZonePrefixCompiler` + `AppendOnlyEvidenceLedger` + `CacheBustAuditor`** (`inkling_lab/ipc_photon.py`) en el armado de prompts multi-turno / `Swarm` de `inkling_lab/apex_server.py`.
2. Asegurar que `tools` (Zona 2) estén ordenadas deterministamente, `system_instruction` (Zona 3) no incluya timestamps/UUIDs volátiles, y cualquier evidencia recuperada por `ByteEngramIndex` se anexe estrictamente al final de Zona 3.
3. Registrar las métricas de `CacheBustAuditor` (`prefix_hit_ratio`, `busted_zone`) en `/v1/metrics` y validar mejora de TTFT caliente en Splash `:18970` (`Qwen4-35B`) + `:18951` (`Inkling`).

#### Opción 2 — Integración Profunda `Qwen4-35B-A3B` en MLX (`ConvexKV` + `IPC-PHOTON` NVMe + Kernel Metal, `~1 día`)
1. **Generalizar el Kernel Metal (`inkling_lab/kernels.py`):**
   - Añadir parámetros de template `HAS_REL_BIAS` (`0` o `1`) y `HAS_SINKS` (`0` o `1`) a `_CONVEX_DECODE_SOURCE` (15 líneas).
   - Para `Qwen4` (`D = 256`, `ELEMS = 8`, `Hq = 16`, `Hkv = 2`, `HAS_REL_BIAS = 0`, `HAS_SINKS = 0`), el kernel fusiona `dot(q, k) * scale + log_mass` en 1 pase *online softmax* sin leer DRAM para slots `-inf`.
   - Validar paridad `< 1e-3` en `tests/test_convex_metal_kernel.py` para `D = 256, HAS_REL_BIAS = 0, HAS_SINKS = 0`.
2. **Hook `Qwen4` `mlx_lm` (`inkling_lab/qwen4_convex_adapter.py`):**
   - Cargar `mlx-community/Qwen4-35B-A3B-4bit` (`~20 GB` pesos → cabe sobrado en **48 GB Eco-VRAM** junto con KV comprimido!).
   - En los 10 bloques `full_attention` (`layer_types[i] == "full_attention"`):
     - Sustituir `KVCache` por `ConvexHierarchicalKVCache(sink_tokens=64, recent_window=512, block_size=32, parent_group_size=16, rope_mode="post_rope", backing_store="k8v4")` (o almacenar `k8v4` **Pre-RoPE** antes de aplicar RoPE en los 64 dims rotatorios para invariancia total ante desplazamientos de prefijo!).
     - Llamar a `convex_relative_decode_attention(..., has_rel_bias=False, has_sinks=False)` en decode (`L ≤ 32`) y a `convex_scaled_dot_product_attention` en prefill largo.
   - En los 30 bloques `linear_attention`: conservar intactos sus `ArraysCache` nativos de `mlx_lm` (almacenados en `CacheList(None, arrays_cache)` o adaptando `IPCPhotonRadixCache` para aceptar `ArraysCache` directo sin `CacheList` wrapper — ~25 líneas en `ipc_photon.py`!).
3. **Validación Obligatoria (`ParityGate ε_A` + `Benchs.md`):**
   - Ejecutar `ParityGate ε_A` (`KL ≤ 0.05`, `top1 ≥ 0.90`, `conf_top1 ≥ 0.95`) comparando `Qwen4-35B-4bit` Full-KV vs `ConvexKV + ByteEngram Fork-on-Query` a `16K` y `65K`.
   - Medir Cold vs Warm Tier-0 vs Cold Engine Restart desde NVMe con 3 agujas (`20%/50%/78%`) en `N = 1, 4, 8` carriles verificando pico GPU `< 42 GB` (perfil **48 GB Eco-VRAM**).
   - Registrar todo en `benchmarks/bench_results.json` y `Benchs.md` vía `scripts/update_benchs.py --render` (Regla 6).

---

## 4. Checklist Operativo para el Siguiente Agente

1. **Comprobar que no hay evaluaciones pesadas compitiendo en GPU en `tb` antes de lanzar benchmarks MLX:**
   ```bash
   ./bin/tb-run 'memory_pressure -Q && ps -Ao pid,pcpu,pmem,comm,args | grep -E "llm_eval|splash|pytest|python" | grep -v grep'
   ```
2. **Usar siempre el límite de caché MLX en benchmarks largos (`≥ 16K`)** para evitar *thrashing* de buffers Metal:
   ```python
   mx.set_cache_limit(2 * 1024**3)
   ```
3. **Verificar toda regresión con las 14 suites + CI ParityGate (`< 45 s`):**
   ```bash
   ./bin/tb-run 'cd ApexSwarm && python -m pytest -q tests/test_photon_context.py tests/test_parity_gate.py tests/test_convex_kv.py tests/test_convex_metal_kernel.py tests/test_engine_parity_ci.py tests/test_phrase_draft.py tests/test_kva_prefill.py tests/test_batch_convex_kv.py tests/test_ipc_photon.py tests/test_photon_jev.py tests/test_photon_draft.py tests/test_photon_uptrain.py tests/test_inkling_loopcd_and_moe.py tests/test_apex_swarm.py && python scripts/run_parity_gate_ci.py'
   ```
4. **Regla estricta de git en `tb:ApexSwarm`:** el árbol de trabajo contiene archivos no commiteados de otros frentes (`SwarmStudioView`, `x_viral_prompts_pack`, `design_craft`, etc.). **Nunca usar `git add -A`**; hacer *stage* solo de los archivos exactos del cambio y auditar privacidad sobre `git diff --cached` antes de commitear.
5. **Pendiente de push manual en terminal interactiva de `tb` (Keychain macOS):** subir los commits `f4051eb` y este documento con `cd /Users/gomezvd/next-lm_v1.0/ApexSwarm && git push origin main`.

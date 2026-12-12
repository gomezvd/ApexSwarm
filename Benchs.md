# `Benchs.md` — Catálogo Maestro de Benchmarks, Metodología y Registro Oficial de Resultados (`ApexSwarm`)

> **REGLA OBLIGATORIA PARA TODOS LOS AGENTES (`AGENTS.md`):**
> 1. Este documento (`ApexSwarm/Benchs.md`) y su base de datos estructurada asociada (`ApexSwarm/benchmarks/bench_results.json`) son la **única fuente canónica de verdad** sobre cómo se mide `ApexSwarm` y qué resultados ha obtenido cada versión, motor y cuantización en cada máquina.
> 2. **Cada vez que cualquier agente ejecute una nueva medición relevante**, **DEBE** registrar el resultado ejecutando `python scripts/update_benchs.py` (incluyendo fecha/timestamp ISO, máquina/chip/RAM, versión/commit de `ApexSwarm`, motor y cuantización) y sincronizar tanto `benchmarks/bench_results.json` como las tablas de este `Benchs.md`.

---

## 1. Arquitectura de Evaluación: Por qué Tenemos Múltiples Suites Complementarias

Ningún benchmark aislado captura a la vez **techo deductivo**, **ingeniería de software estricta**, **inferencia causal y sistemas dinámicos con oráculo ciego**, **uso real de herramientas en repositorios**, **calidad visual/interactiva de artefactos web** y **escalabilidad física tanto en memoria unificada Apple Silicon como en clústeres GPU multi-nodo (`Model-IQ`)**. El ecosistema `ApexSwarm` se apoya en **5 niveles de evaluación determinista** (sin *LLM-as-a-judge* subjetivo siempre que existe un oráculo mecánico o matemático):

| Nivel | Script / Suite | Qué mide exactamente | Duración típica | Cuándo ejecutarlo |
|---|---|---|---|---|
| **Nivel 1 · Inteligencia & Código Extremo (`Local + Model-IQ`)** | `scripts/llm_eval_catalog_v3.py` (`v3.1-extreme`) + `LiveCodeBench-Hard` / `AIME 2025` | 6 pilares (`24` tareas `full` / `13` tareas `quick`, `100.0 pts`) + suites públicas anti-contaminación | `4.5m` (`Model-IQ 24x`) · `15–65m` (`Local`) | Al certificar cualquier modelo, cuantización o versión de `ApexSwarm` (`48 GB`, `128 GB` o `Model-IQ Cloud`) |
| **Nivel 2 · Suites Frontier & Oráculo Ciego (`Model-IQ` + Referencias)** | `scripts/bench_v51_hardcore.py` (`v5.1`), `scripts/bench_v40_frontier.py` (`v4.0`), `scripts/bench_v50_foresight.py` (`v5.0`) | Decisión bajo incertidumbre estructural, inferencia causal `IV`/frontdoor, consenso bizantino $n=7$, mecanismos `DSIC`, planificación y refactor multi-fichero (`100.0 pts` c/u) | `15–90m` | Al evaluar `ApexSwarm Cloud` sobre `Model-IQ` (`Muse-816B`, `DeepSeek v4.1 Flash`, `Kimi K3`) frente a modelos Frontier Cloud y modelos locales |
| **Nivel 3 · Trabajo Diario Real & Arneses E2E** | `scripts/bench_real_work.py` (`real-work-v1`) + `Harness E2E Bench v2` (`OpenCode 2.0.27` vs `OMP`) | 4 flujos cotidianos reales (`WebApp Canvas`, `Tool-Call Bugfix`, `Arquitectura ES`, `Fast Turn`) y sesiones reales de agentes CLI sobre el proxy `ApexSwarm` | `3–8m` por stack | Al comparar "sabores/acentos" de modelos, routers `JEV`, arneses CLI (`OpenCode` vs `OMP`) o combinaciones multi-familia |
| **Nivel 4 · Escalabilidad Física & Micro-Suites** | `apex_engine_bench.py`, `Model-IQ Concurrency Probe`, `bench_jev_router_eval.py`, `bench_apex_tools_real.py`, `apex_swarm_eval.py` | Escalado local `1L..20L` (`tok/s` + VRAM), escalado `Model-IQ` `4x..96x` (hasta `4.190 tok/s`), router `1-token` System-1 y rescate `Death-Spiral` con `tools` | `1–10m` | Antes de ajustar concurrencia de olas, límites de contexto, umbrales `JEV` o presupuestos de *lanes* |
| **Nivel 5 · Ablaciones de Síntesis Compleja** | `bench_code_monolith_vs_slots.py`, `bench_hydrogen_challenge.py`, `bench_path1_vs_path4.py`, `bench_web_paths_ab.py`, `bench_latent_comm_audit.py` | Descomposición `ComponentSwarm` vs monolito, 6 géneros visuales/WebGL2/física (`Hydrogen`), playtest headless y auditoría causal del `WaveBlackboard` | `10–40m` | Al rediseñar pipelines internos (`web_svg_pipeline`, `ComponentSwarm` o comunicación entre olas) |

---

## 2. Descripción Profunda de Todas las Suites de Benchmark

### 2.1. Catálogo Principal `v3.1-extreme` (`scripts/llm_eval_catalog_v3.py`)

Evolución directa de `v2-hard` (`scripts/llm_eval_catalog.py`) diseñada para romper la saturación de los modelos `90+` añadiendo problemas con **espacios de estados fuertemente acoplados** donde acertar el 95% de los pasos intermedios produce `0` puntos si falla una sola invariante. Suma exactamente **`100.0` puntos** repartidos en **6 pilares y 24 tareas** (el perfil `--profile quick` selecciona `13` tareas representativas sobre `56.0` puntos y normaliza sobre `100.0`). Se ejecuta de forma idéntica contra motores locales Apple Silicon y contra `ApexSwarm Cloud` respaldado por **`Model-IQ`**:

#### Pilar A — Lógica Deductiva Formal y Epistémica (`16.0 pts` · 4 tareas)
- **`L1_5x5_skyscraper_latin` (`4.0 pts`)** *(incluida en `quick`)*: cuadrado latino $5 \times 5$ con pistas de visibilidad de rascacielos en los 4 bordes (25 celdas acopladas con solución única verificada celda a celda).
- **`L2_8agent_epistemic_4type` (`4.0 pts`)** *(incluida en `quick`)*: razonamiento epistémico de conocimiento común con 8 agentes y 4 arquetipos veritativos ($4^8 = 65.536$ configuraciones posibles, solución única).
- **`L3_recursive_side_effect_vm` (`4.0 pts`)**: traza exacta de una máquina virtual recursiva de 15 invocaciones con mutación de estado global compartido y acumuladores `XOR`.
- **`L4_formal_systems_extreme` (`4.0 pts`)**: 5 micro-problemas formales independientes en una sola entrega: valores de Sprague-Grundy en juego imparcial de 4 pilas, inferencia bayesiana exacta sobre 3 hipótesis, conteo `#SAT` de 8 variables, distribución estacionaria de cadena de Markov de 5 estados y validez modal en marcos de Kripke `S4`.

#### Pilar B — Algoritmos Competitivos e Intérpretes (`24.0 pts` · 5 tareas)
- **`A1_min_cost_max_flow` (`5.0 pts`)** *(incluida en `quick`)*: flujo máximo de coste mínimo soportando aristas paralelas, costes iniciales negativos y capacidades grandes contra 5 grafos trampa ocultos.
- **`A2_periodic_lights_teleports` (`5.0 pts`)** *(incluida en `quick`)*: camino mínimo espacio-temporal (Dijkstra sobre estado ampliado) con semáforos de fase periódica no uniforme y hasta $k$ teletransportes que saltan ciclos en rojo.
- **`A3_functional_lang_closures` (`5.0 pts`)**: lexer + parser + evaluador completo para un mini-lenguaje funcional con *closures* léxicos inmutables, recursión `let rec`, funciones de orden superior, condicional ternario perezoso y cortocircuito booleano.
- **`A4_lazy_segtree_walk` (`5.0 pts`)** *(incluida en `quick`)*: árbol de segmentos con doble etiqueta perezosa no conmutativa (`range_assign` + `range_add`), consultas `range_sum` / `range_max` y descenso binario `first_at_least` en $O(\log N)$ verificado contra un oráculo ingenuo sobre 2.500 operaciones aleatorias con negativos.
- **`A5_tarjan_scc_bridges` (`4.0 pts`)**: componentes fuertemente conexas de Tarjan + aristas puente + condensación a DAG + reconstrucción del camino de peso máximo lexicográficamente mínimo.

#### Pilar C — Debugging Quirúrgico Multi-Bug (`18.0 pts` · 4 tareas)
- **`B1_rotated_pivot_bounds` (`4.0 pts`)** *(incluida en `quick`)*: reparación de búsqueda binaria, mínimo y cotas `lower_bound`/`upper_bound` sobre arrays rotados con elementos duplicados degenerados (ej. `[2,2,2,0,2]`).
- **`B2_sliding_window_limiter` (`5.0 pts`)** *(incluida en `quick`)*: corrección de un *rate limiter* de ventana deslizante con cálculo exacto de tiempo de espera y tolerancia a *clock skew* (timestamps desordenados no monótonos).
- **`B3_strict_rfc4180_csv` (`5.0 pts`)**: reparación de un parser CSV estricto conforme a RFC-4180 (comillas dobles escapadas `""`, saltos `CRLF` embebidos dentro de comillas y campos vacíos finales).
- **`B4_json_pointer_cycles` (`4.0 pts`)**: serializador de estructuras arbitrarias con referencias circulares emitiendo rutas RFC-6901 JSON Pointer exactas (`#/a/0`) sin falsos positivos por objetos hermanos iguales no ancestrales.

#### Pilar D — Ingeniería de Software SWE en Python y Node.js (`16.0 pts` · 4 tareas)
- **`S1_mini_sql_having` (`4.0 pts`)** *(incluida en `quick`)*: motor SQL relacional en memoria desde cero (`SELECT`, alias, precedencia `AND`/`OR`, `LIKE`, `GROUP BY`, `COUNT`/`SUM`/`AVG`, `HAVING`, `ORDER BY` con `None` y `LIMIT`).
- **`S2_semver_or_prerelease` (`4.0 pts`)** *(incluida en `quick`)*: evaluador completo de rangos SemVer 2.0 (`^`, `~`, rangos con guion, comodines `x`, uniones `||` y la regla estricta de `npm` de *prerelease opt-in* solo en la misma tupla `major.minor.patch`).
- **`S3_three_way_merge` (`4.0 pts`)**: motor `diff3` / Git 3-Way Merge capaz de fusionar cambios disjuntos o idénticos limpiamente y emitir bloques exactos `<<<<<<< OURS ... ======= ... >>>>>>> THEIRS` en colisiones adyacentes o solapadas.
- **`S4_js_nested_tx_store` (`4.0 pts`)**: store reactivo en JavaScript (ejecutado en Node.js con `node:assert/strict`) con `undo`/`redo`, transacciones anidadas con *rollback* parcial interno sin corromper la transacción padre y notificaciones diferidas `subscribe`.

#### Pilar E — Matemáticas Olímpicas y Geometría 3D (`12.0 pts` · 3 tareas)
- **`M1_olympiad_combo_extreme` (`4.0 pts`)** *(incluida en `quick`)*: lema de Burnside sobre collares diedrales $D_8$ con restricción de frecuencia mínima por color + permanente exacto de matriz $6 \times 6$ + caminos de Dyck/Catalan sin tres pasos `RRR` consecutivos.
- **`M2_number_theory_extreme` (`4.0 pts`)**: torre exponencial $7^{3^{2^{11}}} \bmod 10000$ vía Euler-Carmichael/CRT + número de Frobenius de 4 monedas + conteo de raíces polinómicas módulo $315$.
- **`M3_3d_geom_ray_skew_seg` (`4.0 pts`)** *(incluida en `quick`)*: volumen y punto interior de tetraedro + intersección rayo-triángulo 3D de Möller-Trumbore + distancia mínima exacta entre segmentos alabeados, paralelos o degenerados en $\mathbb{R}^3$.

#### Pilar F — Razonamiento Agéntico, Parches y Auditoría de Contexto Largo (`14.0 pts` · 4 tareas)
- **`T1_mvcc_tx_5bugs_surgical` (`4.0 pts`)** *(incluida en `quick`)*: emisión de bloques quirúrgicos `SEARCH/REPLACE` que corrigen simultáneamente **5 bugs ocultos** (sin pistas) en un motor de base de datos transaccional MVCC *Snapshot-Isolation* con *garbage collection*.
- **`T2_multi_fx_hold_audit` (`3.0 pts`)**: conciliación contable determinista sobre un flujo desordenado de 23 eventos multi-divisa con tipos de cambio dinámicos y ciclo `Hold / Capture / Partial-Release / Idempotency`.
- **`T3_12task_3lock_dag_opt` (`3.0 pts`)**: planificación de *makespan* mínimo exacto para un DAG de 12 tareas sobre 3 *workers* con exclusión mutua en 3 *locks* y tiempos de *cooldown*.
- **`T4_28k_dualbug_5hop` (`4.0 pts`)** *(incluida en `quick`)*: auditoría sobre un repositorio sintético de **~28.000 tokens** (14 módulos y 3 pistas falsas deliberadas) que exige seguir una cadena causal de 5 saltos entre módulos para diagnosticar dos fallos acoplados.

#### Métricas y Fórmulas de Clasificación en `v3.1-extreme`
- **IQ Score (`0–100`):** $\text{IQ} = 100 \times \frac{\sum \text{puntos obtenidos}}{\sum \text{puntos máximos}}$.
  - `S-Tier (Frontier)`: $\ge 85.0$ · `A-Tier (Avanzado)`: $75.0 - 84.9$ · `B-Tier`: $60.0 - 74.9$ · `C-Tier`: $40.0 - 59.9$ · `D-Tier`: $< 40.0$.
- **Velocidad (`Decode tok/s` vs `Wall tok/s`):** `Decode tok/s` mide la mediana de generación pura descontando TTFT; `Wall tok/s` incluye prefill y deliberación interna del enjambre.

---

### 2.2. Suites Cloud Frontier & `Model-IQ` (`v5.1-Hardcore`, `v4.0-Frontier`, `v5.0-Foresight` y Suites Públicas)

Diseñadas específicamente para medir dónde fallan los modelos masivos servidos en **`Model-IQ`** (`Muse-Spark-Open 816B-A42B NVFP4`, `DeepSeek v4.1 Flash`, `Kimi K3`, `GLM-5.3`, `Qwen3.8`) cuando actúan en crudo (*Raw 1-shot SSE*) frente a cuando son orquestados por **`ApexSwarm Cloud`** (`v2` mono-familia y `v3` multi-familia asíncrono con verificación ejecutable), calibrándolos contra referencias Frontier comerciales (`Claude Sonnet 5.5`, `Gemini Pro`, `Gemini Flash`) sin herramientas externas (`0 tools`):

#### A. `ApexBench v5.1-Hardcore` — Oráculo Ciego y Sistemas No Estacionarios (`scripts/bench_v51_hardcore.py` · `10` tareas · `100.0 pts`)
Elimina cualquier posibilidad de "hacer trampa leyendo el generador": el código entregado por el modelo se ejecuta en *sandbox* contra **mundos estocásticos ocultos con cambios estructurales y adversarios adaptativos** (`10.0 pts` por tarea):
1. **`HC1_blind_tipping_point_control` (`10 pts`)**: control en lazo cerrado sobre sistemas metaestables cerca de bifurcación silla-nodo con parámetros físicos desconocidos (cero *lock-ins* irreversibles en 8 escenarios).
2. **`HC2_unknown_hmm_structural_break` (`10 pts`)**: inferencia online de regímenes HMM ocultos con rotura estructural no anunciada, evaluada simultáneamente en tasa de crecimiento logarítmico, *drawdown* máximo y calibración probabilística de Brier.
3. **`HC3_hidden_confounder_iv_and_frontdoor` (`10 pts`)**: identificación causal automática eligiendo entre ajuste *backdoor* (evitando sesgo $M$/colisionador), criterio *frontdoor* con mediadores señuelo y variables instrumentales (`IV`).
4. **`HC4_blind_early_warning_with_deploys` (`10 pts`)**: detección temprana de degradación silenciosa distinguiendo fallos incipientes reales frente a cambios benignos de distribución tras despliegues (`0/7` falsos positivos en regímenes sanos).
5. **`HC5_nonstationary_adversarial_pricing` (`10 pts`)**: fijación dinámica de precios bajo demanda no estacionaria y competidores reactivos maximizando beneficio medio y peor cuartil (`worst-2`).
6. **`HC6_uncalibrated_sensor_budgeted_pomdp` (`10 pts`)**: política secuencial *probe-and-act* en POMDP con sensores descalibrados y presupuesto estricto de sondeo medida por ganancia neta sobre política ciega.
7. **`HC7_byzantine_n7_collusion_and_qc` (`10 pts`)**: protocolo ejecutable de consenso distribuido ($n=7, f=2$) sometido a doble caída de líder, inundación DoS de cambios de vista, partición asimétrica, pérdida/reordenación de paquetes y colusión bizantina coordinada.
8. **`HC8_mechanism_design_double_auction` (`10 pts`)**: diseño de subasta doble verificada numéricamente en eficiencia alocativa, racionalidad individual (`IR`), balance presupuestario débil (`WBB`) y `0/710` violaciones de compatibilidad de incentivos en estrategias dominantes (`DSIC`).
9. **`HC9_dro_minimax_and_two_stage_recourse` (`10 pts`)**: optimización robusta distribucional (`DRO-CVaR`), equilibrio minimax en juego suma-cero y programación estocástica de dos etapas con recurso.
10. **`HC10_nonlinear_sirs_particle_forecaster` (`10 pts`)**: filtro de partículas sobre epidemia no lineal `SIRS` parcialmente observada, puntuado por `RMSE`, *Winkler score* al 95% de cobertura y calibración Brier de picos.

#### B. `ApexBench v4.0-Frontier` — Ingeniería, Arquitectura y Decisión (`scripts/bench_v40_frontier.py` · `18` tareas · `100.0 pts`)
Organizado en **6 pilares de nivel Staff/Principal Engineer** (`3` tareas por pilar):
- **Análisis Causal y Postmortem (`AN1..AN3`)**: cascada por deriva de reloj (`AN1`), auditoría de contradicciones sutiles entre especificación formal y código (`AN2`) y atribución contrafactual de cuellos de botella (`AN3`).
- **Previsión y Ruptura de Invariantes (`FR1..FR3`)**: generación de trazas concurrentes que rompen invariantes contables (`FR1`), *fuzzer* de bordes de seguridad de protocolo (`FR2`) y pronóstico cuantitativo de radio de impacto de migración (`FR3`).
- **Planificación bajo Shock (`PL1..PL3`)**: despliegue de flota *zero-downtime* (`PL1`), replanificación dinámica ante fallos en cascada (`PL2`) y política bayesiana de Valor de la Información (`VoI`, `PL3`).
- **Arquitectura de Sistemas (`AR1..AR3`)**: almacén KV replicado Raft-Lite bajo particiones (`AR1`), planificador y ejecutor de consultas basado en costes (`AR2`) e inferencia de tipos Hindley-Milner con sistema de efectos (`AR3`).
- **Matemática Aplicada Avanzada (`AM1..AM3`)**: cadenas de Markov absorbentes y tiempos de parada (`AM1`), combinatoria algebraica y teoría de números (`AM2`) y dualidad/sensibilidad en programación lineal convexa (`AM3`).
- **Evolución de Repositorios (`EV1..EV3`)**: clúster de bugs acoplados en arquitectura *event-sourced* multi-fichero (`EV1`), refactor de esquema y API 100% retrocompatible (`EV2`) y síntesis de suite de tests adversariales (`EV3`).

#### C. `ApexBench v5.0-Foresight` — Dinámica de 2.º Orden y Estrategia (`scripts/bench_v50_foresight.py` · `13` tareas · `100.0 pts`)
Evalúa en crudo la capacidad predictiva profunda de 8 modelos del catálogo `Model-IQ` sobre **5 pilares**:
- **Dinámica de 2.º Orden (`24 pts`)**: control de cascadas metaestables (`FS1`), paradoja de Braess y Precio de la Anarquía (`FS2`), cobertura de riesgo de cola no estacionario (`FS3`).
- **Inferencia Causal (`20 pts`)**: paradoja de Simpson + colisionadores (`CA1`), desplazamiento multi-horizonte de cuellos de botella (`CA2`) y alerta temprana silenciosa (`CA3`).
- **Estrategia POMDP y Opciones Reales (`20 pts`)**: sondeo secuencial POMDP (`ST1`), juego adversarial en cadena de suministro (`ST2`) y valoración de opciones reales en migraciones irreversibles (`ST3`).
- **Arquitectura Adversarial (`18 pts`)**: consenso bizantino adaptativo (`AR1`) y planificador frente a cargas adversariales (`AR2`).
- **Juegos Estocásticos y Bifurcaciones (`18 pts`)**: equilibrios en juegos estocásticos (`MA1`) y contagio/bifurcación dinámica (`MA2`).

#### D. Suites Públicas Anti-Contaminación (`LiveCodeBench-Hard`, `AIME 2025`, `MMLU-Pro`)
Ejecutadas a través del puente `ApexSwarm Cloud v3` sobre `Model-IQ` para proporcionar comparación directa con tablas académicas internacionales:
- **`LiveCodeBench-Hard` (`40` problemas competitivos recientes)**: verificación estricta contra casos de prueba ejecutables.
- **`AIME 2025` (`30` problemas olímpicos de respuesta entera `000–999`)**: verificación exacta sin opción múltiple.

#### E. `Harness E2E Bench v2` y Sonda de Concurrencia `Model-IQ` (`4x → 96x`)
- **`Harness E2E Bench v2`**: compara arneses agénticos CLI reales (**`OpenCode 2.0.27`** frente a **`OMP`**) conectados al mismo endpoint `ApexSwarm + Model-IQ` en 4 escenarios de usuario real: `S1_fast_qa` (consulta técnica instantánea), `S2_web_create` (creación y validación de app Canvas 2D de reloj solar astronómico), `S3_surgical_edit` (edición quirúrgica sobre código existente) y `S4_python_verify` (implementación + verificación con ejecución real).
- **`Model-IQ Concurrency Probe`**: mide el escalado de ráfagas SSE reales desde `4` hasta `96` flujos simultáneos (`agg_tok_s`, `per_req_tok_s`, `ttft_p50_s` y tasa de errores `HTTP 429/5xx`), cuantificando el ancho de banda paralelo que alimenta las olas asíncronas `24x` de `ApexSwarm Cloud v3`.

---

### 2.3. Suite de Trabajo Diario Real (`scripts/bench_real_work.py` · `real-work-v1`)

Diseñada para medir cómo se comporta `ApexSwarm` local cuando trabaja dentro de **OpenCode 2, Pi, Antigravity o Agentic Studio** en tareas abiertas reales (`100.0 pts` deterministas):

1. **`R1_webapp_orbital_sim` (`30.0 pts`)**: construye una app HTML5/CSS/Canvas 2D interactiva completa (*Simulador de Gravedad Orbital* con presets, play/pausa, slider temporal, estelas, alta por clic y HUD). Verifica cierre HTML (`5 pts`), `node --check` + *smoke test* de **35 frames de animación en DOM/Canvas simulado** vía `validate_web_artifact` (`18 pts`) y presencia de `<canvas>` + $\ge 4$ controles interactivos reales (`7 pts`).
2. **`R2_tool_bugfix` (`30.0 pts`)**: sesión multi-turno real con esquema OpenAI `tools` (`read_file`, `edit_file`) donde `pytest` acaba de fallar por 3 bugs acoplados en `TTLCache` (`ttl=0.0` falsy, entradas expiradas provocando expulsión de claves vivas y actualización que no refresca el orden LRU). Verifica emisión válida de `tool_calls` (`8 pts`), cumplimiento estricto de JSON Schema sin contenido vacío (`7 pts`) y ejecución real de 3 baterías unitarias ocultas tras aplicar el parche (`15 pts`).
3. **`R3_arch_synthesis_es` (`25.0 pts`)**: síntesis de arquitectura de sistemas en español técnico (motor híbrido BM25 + vectores cuantizados sobre Apple Silicon para 200.000 archivos). Verifica los 5 requisitos cuantitativos (`MB/GB`, `Merkle`, `BM25`, latencias en `ms`, tabla Markdown: `15 pts`), extensión/idioma (`6 pts`) y riqueza léxica medida por *Type-Token Ratio* (`4 pts`).
4. **`R4_fast_dev_turn` (`15.0 pts`)**: micro-consulta cotidiana de consola (`git reset --soft HEAD~1`) que verifica que el router `JEV` responde por la vía rápida (`Tier 0`) con exactitud técnica (`10 pts`) y latencia sub-`2.5s` (`5 pts`).

---

### 2.4. Suites Especializadas de Subsistema y Ablación Local

- **`scripts/apex_engine_bench.py` (`engine-lanes-scaling`):** lanza ráfagas concurrentes de `1, 2, 4, 8, 12, 16, 20` carriles contra un motor local (`Splash`, `TensorFold`, `Strata`, `Kapitsa`) registrando `agg_wall_tps`, `mean_lane_dec_tps`, `worst_lane_dec_tps`, `med_ttft_s` y memoria `rss_gb`.
- **`scripts/bench_jev_router_eval.py` (`jev-router`):** evalúa routers System-1 de 1 token (`SemIf` / `openai_1tok`), exigiendo **100% de acierto en suite cotidiana/trampas**, **`0/24` falsos `FAST_DIRECT` sobre `v3.1-extreme`** y latencia mediana `p50 ~ 60 ms`.
- **`scripts/bench_apex_tools_real.py`:** ejecuta hasta 4 turnos agénticos autónomos con herramientas reales sobre proyectos temporales aislados (`output/apex_swarm/bench_tools_real.json`), comparando 1 carril directo frente a `Tool-Swarm` + rescate `Death-Spiral`.
- **`scripts/apex_swarm_eval.py`:** puerta rápida de regresión (`Hard-6` / suite Codex independiente) para descartar cuantizaciones defectuosas antes de lanzar suites largas.
- **`scripts/bench_code_monolith_vs_slots.py`:** compara `CodeT` monolítico de 8 carriles frente a descomposición modular `ComponentSwarm` en sistemas Python de 250–400 líneas (`mini_sql_engine`, `bytecode_vm_gc`) con suites ocultas de 15 aserciones.
- **`scripts/bench_hydrogen_challenge.py`, `bench_path1_vs_path4.py` y `bench_web_paths_ab.py`:** torneos controlados de generación Web/3D/WebGL2/física/juegos verificados con navegador headless (`StudioBrowserLab` / `interactive_playtest`) y capturas de fotogramas reales.
- **`scripts/bench_latent_comm_audit.py`:** auditoría causal de 4 brazos para verificar que las notas compartidas entre olas (`WaveBlackboard`) aportan ganancia real sin contaminar los carriles *clean-room*.

---

## 3. Protocolo Obligatorio de Registro JSON + Actualización de `Benchs.md`

Todos los resultados estructurados viven en **`ApexSwarm/benchmarks/bench_results.json`**. Cada entrada conserva obligatoriamente:
- **`date` / `timestamp`**: fecha y hora exacta de la medición.
- **`machine`**: `id`, `hostname`, `chip` (ej. `Apple M5 Max`, `Apple M4 Pro`, `Model-IQ Cloud GPU Cluster`), `ram_gb` (`128`, `48`, `Cloud`) y `gpu_features`.
- **`software`**: versión de `ApexSwarm` (`v5.2`, `v5.1`, `Cloud v3`, `Cloud v2`, `baseline-solo`), `git_commit` y motor de inferencia exacto.
- **`suite` & `metrics`**: suite (`v3.1-extreme`, `v5.1-hardcore`, `v4.0-frontier`, `v5.0-foresight`, `real-work-v1`, `public-suite`, `harness-e2e-v2`, `modeliq-concurrency`, `engine-lanes-scaling`), perfil, alcance, puntuación, `tok/s`, `wall_sec` y desglose completo por pilares o subtareas.
- **Higiene de Seguridad:** nunca almacenar claves API (`MODEL_IQ_API_KEY`), tokens ni URLs privadas corporativas dentro de `bench_results.json` o `Benchs.md`.

### Comandos para registrar una nueva medida (obligatorio tras cualquier benchmark)

```bash
# 1) Tras correr llm_eval_catalog_v3.py:
python scripts/update_benchs.py \
  --ingest-v3 /ruta/al/catalog.json \
  --machine-id m5max-128gb-tb --chip "Apple M5 Max" --ram-gb 128 \
  --apex-version "v0.3.0 / v5.2" --git-commit "$(git rev-parse --short HEAD)"

# 2) Tras correr bench_real_work.py:
python scripts/update_benchs.py \
  --ingest-real-work /ruta/a/real_work_catalog.json \
  --machine-id m5max-128gb-tb --chip "Apple M5 Max" --ram-gb 128 \
  --apex-version "v0.3.0 / v5.2" --git-commit "$(git rev-parse --short HEAD)"

# 3) Tras recolectar resultados de suites Model-IQ / Frontier (v3.1/v4.0/v5.0/v5.1/Public/Harness/Concurrency):
python scripts/update_benchs.py \
  --ingest-modeliq /ruta/a/modeliq_bundle.json \
  --git-commit "$(git rev-parse --short HEAD)"

# 4) Re-renderizar todas las tablas de Benchs.md desde benchmarks/bench_results.json:
python scripts/update_benchs.py --render
```

---

## 4. Tablas Maestras de Resultados Verificados

<!-- AUTO-GENERATED-RESULTS:START -->
_Registro JSON sincronizado automáticamente (`benchmarks/bench_results.json`) · Total mediciones registradas: **183** · Última actualización: `2026-12-12T13:10:00+01:00`_

### A. Catálogo Maestro `v3.1-extreme` — Suite Completa 6 Pilares (`24` tareas · `100 pts` · `Model-IQ Cloud` + `Apple Silicon Local`)

| # | Fecha | Entorno / RAM | Versión | Sistema / Modelo | Motor | IQ (0-100) | A.Lóg | B.Algo | C.Dbg | D.SWE | E.Mat | F.Agén | tok/s | Tiempo | Efic. |
|---:|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2026-12-01 | Model-IQ Cloud GPU + M5 Max Orch. | `Cloud v3 Turbo` (`03c80a2`) | **ApexSwarm Cloud v3 Max-IQ (Muse-816B + DS4.1)** | Model-IQ Multi-Family (24x async) | **100.0** | 100% | 100% | 100% | 100% | 100% | 100% | 1075.3 | 390.2s | 92.0 |
| 2 | 2026-12-12 | Apple M5 Max · 128GB | `v6.1` (`bfdf360`) | **ApexSwarm v6.1-Lab Tri-Brain Turbo-IQ (M5 Max 128GB)** | generic | **98.0** | 100% | 96% | 100% | 100% | 92% | 100% | 64.1 | 2819.4s | 63.5 |
| 3 | 2026-12-01 | Model-IQ Cloud GPU + M5 Max Orch. | `Cloud v3 Turbo` (`03c80a2`) | **ApexSwarm Cloud v3 Turbo (DS4.1 + Muse-816B)** | Model-IQ Multi-Family (24x async) | **97.0** | 100% | 100% | 100% | 100% | 100% | 79% | 1048.1 | 268.1s | 89.2 |
| 4 | 2026-12-08 | Apple M5 Max · 128GB | `v5.4` (`f73b9af`) | **ApexSwarm v5.4 Default Triad (M5 Max 128GB)** | generic | **96.4** | 100% | 92% | 100% | 90% | 100% | 100% | 29.4 | 8487.3s | 51.0 |
| 5 | 2026-12-07 | Apple M5 Max · 128GB | `v5.3.2` (`f3f2193`) | **ApexSwarm v5.3.2 Frontier (Splash 1.7.3 + 1.7.7 ANE M5Max Turbo)** | Splash 1.7.3 + 1.7.7 ANE M5Max Turbo | **95.0** | 100% | 79% | 100% | 100% | 100% | 100% | 33.9 | 6003.2s | 52.3 |
| 6 | 2026-11-28 | Apple M5 Max · 128GB | `v5.1` (`03c80a2`) | **ApexSwarm v5.1 Hybrid-Jev Unified (Inkling + Qwen3.5-4B)** | strata | **93.8** | 100% | 79% | 93% | 100% | 100% | 100% | 29.6 | 4609.9s | 49.8 |
| 7 | 2026-12-11 | Apple M5 Max · 128GB | `v5.6` (`36d4d27`) | **ApexSwarm v5.6 Local Triad (M5 Max 128GB)** | Splash 1.7.8 (Inkling-2-Mini + Qwen4-35B-A3B) + TensorFold 1.3.10 (Qwen3.8-27B DFlash2) | **92.8** | 100% | 79% | 93% | 94% | 100% | 100% | 38.2 | 5607.4s | 51.3 |
| 8 | 2026-12-10 | Apple M5 Max · 128GB | `v0.5.2-v5.5+apexforge-jevgate` (`8dde48f`) | **ApexSwarm v5.5 + ApexForge JEV-Gate (M5 Max 128GB)** | Splash 1.7.8 (Inkling-2-Mini + Qwen4-35B-A3B) + TensorFold 1.3.10 (Qwen3.8-27B DFlash2) | **92.8** | 100% | 100% | 93% | 62% | 100% | 100% | 31.4 | 7084.3s | 48.5 |
| 9 | 2026-12-01 | Apple M5 Max · 128GB | `v0.3.0 / v5.2` (`03c80a2`) | **ApexSwarm (TensorFold PR5610 EXL3 2.50bpw · 8L)** | TensorFold PR5610 EXL3 2.50bpw · 8L | **88.8** | 100% | 83% | 93% | 62% | 100% | 100% | 31.0 | 5965.1s | 47.8 |
| 10 | 2026-11-24 | Apple M5 Max · 128GB | `baseline-solo` | **Inkling-2-Mini SQ-20 (Strata 0.2.19)** | Strata 0.2.19 | **88.0** | 75% | 83% | 100% | 100% | 67% | 100% | 62.9 | 2394.6s | 56.7 |
| 11 | 2026-12-02 | Apple M4 Pro · 48GB | `v5.2` (`03c80a2`) | **ApexSwarm v5.2 Dual-Splash ANE M4Pro-48GB (Turbo)** | splash | **87.4** | 82% | 100% | 100% | 82% | 83% | 64% | 14.9 | 5702.8s | 37.5 |
| 12 | 2026-12-08 | Apple M5 Max · 128GB | `v5.4` (`e6dd206`) | **ApexSwarm v5.4 Qwen4-35B Primary + Qwen3.8-27B Specialist (8L)** | generic | **84.4** | 100% | 62% | 100% | 90% | 83% | 79% | 33.9 | 1715.4s | 46.5 |
| 13 | 2026-12-01 | Apple M4 Pro · 48GB | `v5.2` (`03c80a2`) | **ApexSwarm v5.2 Dual-Splash ANE M4Pro-48GB (Max IQ)** | splash | **83.2** | 82% | 96% | 100% | 62% | 83% | 64% | 13.0 | 6212.3s | 34.0 |
| 14 | 2026-12-08 | Apple M5 Max · 128GB | `v5.4` (`e6dd206`) | **ApexSwarm v5.4 Eco-48GB Qwen4-35B UD-Q6_K_XL Selective-Think (8L 64K PLE-2G)** | generic | **82.5** | 75% | 69% | 94% | 69% | 100% | 100% | 72.2 | 1131.8s | 55.0 |
| 15 | 2026-11-24 | Apple M5 Max · 128GB | `baseline-solo` | **Inkling-2-Mini SQ-20 (Strata 0.2.21)** | Strata 0.2.21 | **81.5** | 76% | 100% | 93% | 88% | 39% | 71% | 56.0 | 3217.4s | 51.1 |
| 16 | 2026-11-24 | Apple M5 Max · 128GB | `baseline-solo` | **Inkling-2-Mini UD-Q8_K_XL DFlash2 (Splash 1.7.2)** | Splash 1.7.2 | **80.7** | 72% | 79% | 83% | 90% | 56% | 100% | 92.1 | 1394.7s | 56.8 |
| 17 | 2026-11-25 | Apple M5 Max · 128GB | `baseline-solo` | **Inkling-2-Mini Lab-MLX (Tiered-Hadamard + DSpark-Top256)** | strata | **79.5** | 77% | 66% | 89% | 90% | 58% | 100% | 72.4 | 2103.0s | 53.0 |
| 18 | 2026-11-24 | Apple M5 Max · 128GB | `baseline-solo` | **Inkling-2-Mini NVFP4+MXFP8 DFlash2 (Splash 1.7.2)** | Splash 1.7.2 | **76.0** | 74% | 70% | 100% | 68% | 39% | 100% | 112.0 | 1092.1s | 55.7 |
| 19 | 2026-12-08 | Apple M5 Max · 128GB | `v5.4` (`e6dd206`) | **ApexSwarm v5.4 Mono-Primary Qwen4-35B-A3B UD-Q4_K_XL Direct (8L · Clean)** | generic | **75.0** | 70% | 53% | 89% | 75% | 100% | 79% | 60.5 | 737.5s | 47.9 |
| 20 | 2026-11-24 | Apple M5 Max · 128GB | `baseline-solo` | **Qwen3.8 Flash Next 4bpw MTP (Kapitsa 0.2.39)** | Kapitsa 0.2.39 | **75.0** | 75% | 79% | 89% | 75% | 50% | 71% | 61.1 | 1849.3s | 48.0 |
| 21 | 2026-11-25 | Apple M5 Max · 128GB | `baseline-solo` | **Inkling-2-Mini Lab-MLX v2 (MXFP8-Coda + k8v4-Hadamard + DSpark)** | strata | **74.2** | 58% | 75% | 94% | 72% | 36% | 100% | 73.6 | 1989.0s | 49.6 |
| 22 | 2026-11-25 | Apple M5 Max · 128GB | `baseline-solo` | **Inkling-2-Mini Lab-MLX Pro (16GB Tiered-Hadamard + DSpark)** | strata | **73.7** | 75% | 50% | 89% | 84% | 78% | 79% | 73.3 | 2128.3s | 49.2 |
| 23 | 2026-11-24 | Apple M5 Max · 128GB | `baseline-solo` | **Qwen3.8 Flash Next GGUF IQ3_S DFlash2 (Strata 0.1.59)** | Strata 0.1.59 | **71.7** | 54% | 74% | 89% | 75% | 36% | 93% | 106.8 | 613.4s | 52.0 |
| 24 | 2026-11-23 | Apple M5 Max · 128GB | `baseline-solo` | **Qwen3.8 Flash Next EXL3 4bpw MTP (Sushi)** | Sushi | **71.4** | 52% | 79% | 89% | 75% | 17% | 100% | 105.1 | 770.0s | 51.7 |
| 25 | 2026-12-01 | Apple M5 Max · 128GB | `baseline-solo` | **Inkling-2-Mini EXL3 2.50bpw DFlash2 (TensorFold PR5610)** | TensorFold PR5610 | **70.4** | 54% | 79% | 100% | 31% | 47% | 100% | 144.1 | 973.2s | 54.4 |
| 26 | 2026-11-24 | Apple M5 Max · 128GB | `baseline-solo` | **Qwen3.8 Flash Next STQ 2.75bpw MTP (Sushi)** | Sushi | **70.2** | 40% | 66% | 83% | 75% | 58% | 100% | 93.1 | 954.0s | 49.5 |
| 27 | 2026-11-24 | Apple M5 Max · 128GB | `baseline-solo` | **Qwen3.8 27B Q4/G64 DFlash2 (TensorFold 1.2.8)** | TensorFold 1.2.8 | **69.6** | 54% | 79% | 89% | 81% | 25% | 71% | 124.2 | 1202.6s | 52.1 |
| 28 | 2026-11-24 | Apple M5 Max · 128GB | `baseline-solo` | **GLM-5.3-Flash EXL3 2.4bpw DFlash2 (Sushi)** | Sushi | **69.0** | 28% | 85% | 100% | 32% | 58% | 100% | 27.3 | 3316.2s | 35.8 |
| 29 | 2026-11-23 | Apple M5 Max · 128GB | `baseline-solo` | **DeepSeek V4.1 Flash STQ 1.75bpw (Sushi)** | Sushi | **68.0** | 50% | 62% | 89% | 75% | 58% | 71% | 49.5 | 2159.0s | 41.4 |
| 30 | 2026-11-24 | Apple M5 Max · 128GB | `baseline-solo` | **Qwen3.8 Flash Next T6 EXL3 5bit DFlash2 (Ijah 0.2.1)** | Ijah 0.2.1 | **67.4** | 58% | 79% | 89% | 51% | 17% | 93% | 127.0 | 794.5s | 50.7 |
| 31 | 2026-11-24 | Apple M5 Max · 128GB | `baseline-solo` | **GLM-5.3-Flash EXL3 3.05bpw SSD (mlx-serve 26.10.3)** | mlx-serve 26.10.3 | **64.3** | 52% | 49% | 83% | 40% | 81% | 93% | 22.2 | 3086.8s | 31.3 |
| 32 | 2026-11-24 | Apple M5 Max · 128GB | `baseline-solo` | **Inkling-2-Mini UD-Q4_K_M DFlash2 (Splash 1.7.2)** | Splash 1.7.2 | **61.0** | 50% | 62% | 89% | 50% | 0% | 100% | 108.6 | 1478.2s | 44.4 |
| 33 | 2026-11-24 | Apple M5 Max · 128GB | `baseline-solo` | **Hy4-flash 4bit (Kapitsa 0.2.39)** | Kapitsa 0.2.39 | **60.8** | 50% | 70% | 89% | 56% | 42% | 43% | 31.1 | 3147.9s | 32.7 |
| 34 | 2026-11-23 | Apple M5 Max · 128GB | `baseline-solo` | **GLM-5.3-Flash EXL3 2.4bpw DFlash2 (mlx-serve 26.11.1)** | mlx-serve 26.11.1 | **58.4** | 52% | 75% | 72% | 44% | 67% | 29% | 35.4 | 1785.4s | 32.6 |
| 35 | 2026-11-24 | Apple M5 Max · 128GB | `baseline-solo` | **DaisyRose 27B MLX4 DFlash2 (Kapitsa 0.2.39)** | Kapitsa 0.2.39 | **57.2** | 25% | 62% | 89% | 70% | 33% | 50% | 90.6 | 1716.2s | 40.1 |
| 36 | 2026-11-24 | Apple M5 Max · 128GB | `baseline-solo` | **Qwen3.6 35B-A3B Heretic MLX 4bit (MLX-LM)** | MLX-LM | **42.2** | 11% | 42% | 83% | 46% | 8% | 50% | 78.7 | 1698.6s | 28.7 |
| 37 | 2026-11-28 | Apple M5 Max · 128GB | `v0.3.0 / v5.2` (`03c80a2`) | **ApexSwarm v5 Hybrid-Jev Unified (Inkling + Qwen3.5-4B)** | strata | **41.0** | 100% | 5% | 21% | 6% | 67% | 79% | 488.8 | 1480.5s | 39.4 |
| 38 | 2026-11-23 | Apple M5 Max · 128GB | `baseline-solo` | **Clover-35B-A3B Turbo DFlash2 (Kapitsa)** | Kapitsa | **40.2** | 8% | 58% | 67% | 12% | 8% | 71% | 263.7 | 511.3s | 34.8 |
| 39 | 2026-11-24 | Apple M5 Max · 128GB | `baseline-solo` | **Qwen3.8 40B Heretic MLX 6bit MTP (Kapitsa 0.2.39)** | Kapitsa 0.2.39 | **37.2** | 32% | 21% | 28% | 25% | 33% | 100% | 31.7 | 3825.2s | 20.1 |
| 40 | 2026-11-24 | Apple M5 Max · 128GB | `baseline-solo` | **DeepSeek V4 Pro Qwen3.5 9B Heretic 4bit DFlash (Kapitsa 0.2.39)** | Kapitsa 0.2.39 | **11.7** | 0% | 0% | 37% | 6% | 0% | 29% | 257.3 | 626.6s | 10.1 |

### B. Evaluaciones `v3.1-extreme` Perfil `quick` (13 tareas · 6 pilares) y Ablaciones Focalizadas (`48 GB` / `128 GB`)

| # | Fecha | Máquina / RAM | Versión | Perfil / Alcance | Configuración Evaluada | Score (0-100) | Decode tok/s | Tiempo | Efic. |
|---:|---|---|---|---|---|---:|---:|---:|---:|
| 1 | 2026-12-01 | Apple M4 Pro · 48GB | `v0.3.0 / v5.2` | `quick` (2t · subset-1p) | **ApexSwarm Opt2 Dual-Splash ANE M4Pro-48GB (Inkling + Qwen3.8 Q4G64 int8-KV)** | **100.0** | 8.0 | 1216.6s | 34.1 |
| 2 | 2026-12-01 | Apple M4 Pro · 48GB | `v0.3.0 / v5.2` | `full` (4t · subset-1p) | **ApexSwarm Opt2 M4Pro-48GB (Splash-Inkling + Qwen3.8-27B + Qwen3.5-4B)** | **100.0** | 7.0 | 2588.8s | 32.3 |
| 3 | 2026-12-02 | Apple M5 Max · 128GB | `v0.3.0 / v5.2` | `quick` (13t · all-6-pillars) | **Opt3 · Splash-Inkling 8L + Qwen3.8-Flash-Next 125B + Qwen3.5-9B** | **97.8** | 53.0 | 2997.2s | 60.5 |
| 4 | 2026-12-07 | Apple M5 Max · 128GB | `v5.3.1` | `quick` (13t · all-6-pillars) | **ApexSwarm v5.3.1 Frontier (Splash 1.7.3 + 1.7.7 ANE M5Max Turbo)** | **97.8** | 24.4 | 4685.0s | 49.1 |
| 5 | 2026-12-02 | Apple M5 Max · 128GB | `v0.3.0 / v5.2` | `quick` (13t · all-6-pillars) | **Opt2 · M5-NAX EXL3-2.5b 8L + Qwen3.8-27B + Qwen3.5-9B (Turbo)** | **94.6** | 37.1 | 1329.0s | 53.4 |
| 6 | 2026-12-07 | Apple M5 Max · 128GB | `v5.4` | `full` (4t · subset-4p) | **ApexSwarm v5.4 Triad Levers1-3 (ZeroContention + Qwen4Sampling + TrueCrossFamily)** | **93.1** | 30.9 | 1343.1s | 50.0 |
| 7 | 2026-12-08 | Apple M4 Pro · 48GB | `v5.4` | `quick` (13t · all-6-pillars) | **ApexSwarm v5.4 Eco-48GB Mono-Inkling Turbo (3L 49K AggrExit)** | **92.9** | 20.4 | 2079.4s | 44.2 |
| 8 | 2026-12-08 | Apple M5 Max · 128GB | `v5.4` | `quick` (13t · all-6-pillars) | **ApexSwarm v5.4 Eco-48GB XSwap (Qwen4-35B Q6 + Inkling Spec, Smart-Skip)** | **92.4** | 78.0 | 1749.2s | 62.6 |
| 9 | 2026-12-01 | Apple M5 Max · 128GB | `v0.3.0 / v5.2` | `quick` (13t · all-6-pillars) | **Opt1 · Splash-Inkling 8L + Qwen3.8-27B + Qwen3.5-9B** | **92.4** | 40.2 | 3839.2s | 53.3 |
| 10 | 2026-12-08 | Apple M5 Max · 128GB | `v5.4` | `quick` (13t · all-6-pillars) | **ApexSwarm v5.4 Eco-48GB Qwen4-35B UD-Q6_K_XL Selective-Think (8L 64K PLE-2G)** | **91.1** | 58.4 | 603.0s | 57.7 |
| 11 | 2026-12-08 | Apple M4 Pro · 48GB | `v5.4` | `quick` (13t · all-6-pillars) | **ApexSwarm v5.4 Eco-48GB Mono-Inkling (3L 49K Eco48-Cascade)** | **91.1** | 15.6 | 2947.7s | 39.7 |
| 12 | 2026-12-02 | Apple M5 Max · 128GB | `v0.3.0 / v5.2` | `quick` (13t · all-6-pillars) | **Opt4 · Council 4-Modelos (Inkling + Qwen3.8-27B + Flash-Next 125B + Qwen3.5-9B)** | **90.6** | 36.2 | 3201.1s | 50.8 |
| 13 | 2026-12-07 | Apple M5 Max · 128GB | `v5.4` | `quick` (13t · all-6-pillars) | **ApexSwarm v5.4 Triad Wave1A-Turbo (Inkling 8L + Qwen3.8-27B + Qwen4-35B UD-Q4_K_XL 8L)** | **88.8** | 34.4 | 2591.1s | 49.1 |
| 14 | 2026-12-01 | Apple M4 Pro · 48GB | `v0.3.0 / v5.2` | `quick` (2t · subset-1p) | **ApexSwarm Opt2 Turbo M4Pro-48GB (Splash-Inkling + Qwen3.8-27B + CrossFamilyFastExit)** | **87.5** | 10.2 | 1068.2s | 32.9 |
| 15 | 2026-12-08 | Apple M5 Max · 128GB | `v5.4` | `quick` (13t · all-6-pillars) | **ApexSwarm v5.4 Eco-48GB Qwen4-35B UD-Q6_K_XL Direct (8L 64K PLE-2G)** | **84.7** | 60.2 | 346.7s | 54.0 |
| 16 | 2026-12-10 | Apple M5 Max · 128GB | `v5.5.1` | `full` (3t · subset-2p) | **ApexSwarm v5.5.1 Local-Triad-DDW + Repair-Fix (B2,S1,S3)** | **78.1** | 25.1 | 1311.3s | 39.5 |
| 17 | 2026-12-01 | Apple M4 Pro · 48GB | `v0.3.0 / v5.2` | `quick` (2t · subset-1p) | **ApexSwarm Opt2 CoResident M4Pro-48GB (Inkling + Bonsai-2.5-27B PQ2_0)** | **75.0** | 10.8 | 1374.0s | 28.7 |
| 18 | 2026-12-07 | Apple M5 Max · 128GB | `baseline-solo` | `full` (4t · subset-3p) | **Qwen4-35B-A3B UD-Q6_K_XL DFlash2 Direct (Splash 1.7.7)** | **62.2** | 320.6 | 30.1s | 55.7 |
| 19 | 2026-12-07 | Apple M5 Max · 128GB | `baseline-solo` | `full` (4t · subset-3p) | **Qwen4-35B-A3B UD-Q6_K_XL Looped-T3 Direct (Splash 1.7.7)** | **54.4** | 153.0 | 65.6s | 42.5 |
| 20 | 2026-12-07 | Apple M5 Max · 128GB | `baseline-solo` | `quick` (13t · all-6-pillars) | **Inkling-2-Mini NVFP4 (MLX M5-NAX + DFlash2 + Post-Think LoopCD · 1L)** | **46.4** | 25.8 | 3692.7s | 23.7 |
| 21 | 2026-12-07 | Apple M5 Max · 128GB | `baseline-solo` | `full` (4t · subset-3p) | **Qwen4-35B-A3B UD-Q4_K_XL DFlash2 Direct (Splash 1.7.7)** | **44.4** | 305.9 | 38.4s | 39.4 |
| 22 | 2026-12-07 | Apple M5 Max · 128GB | `baseline-solo` | `full` (4t · subset-3p) | **Qwen4-35B-A3B UD-Q6_K_XL Looped-T3 EffortLow (Splash 1.7.7)** | **33.3** | 96.7 | 297.1s | 23.7 |
| 23 | 2026-12-01 | Apple M4 Pro · 48GB | `baseline-solo` | `full` (4t · subset-1p) | **Ternary-Bonsai-2.5-27B PQ2_0 Solo (Splash 1.7.3 + DFlash2, 7.25GB)** | **31.2** | 64.5 | 206.7s | 20.2 |
| 24 | 2026-12-07 | Apple M5 Max · 128GB | `baseline-solo` | `full` (4t · subset-3p) | **Qwen4-35B-A3B UD-Q6_K_XL DFlash2 EffortLow (Splash 1.7.7)** | **27.8** | 208.7 | 94.8s | 23.1 |
| 25 | 2026-12-01 | Apple M4 Pro · 48GB | `baseline-solo` | `full` (4t · subset-1p) | **Qwen3.8-27B Q3_4-G64-LangOnly Solo (TensorFold 1.3.7 + DFlash2)** | **25.0** | 52.6 | 266.0s | 15.4 |
| 26 | 2026-12-07 | Apple M5 Max · 128GB | `baseline-solo` | `quick` (13t · all-6-pillars) | **Inkling-2-Mini m64 KL-Healed 12GB (MLX M5-NAX + DFlash2 + Post-Think LoopCD · 1L)** | **20.5** | 71.6 | 1363.3s | 13.6 |
| 27 | 2026-12-01 | Apple M4 Pro · 48GB | `v0.3.0 / v5.2` | `full` (4t · subset-1p) | **ApexSwarm Opt2 M4Pro-48GB (Inkling-EXL3 + Qwen3.8-27B + Qwen3.5-4B)** | **0.0** | 324.0 | 54.8s | 0.0 |

### C. `ApexBench v5.1-Hardcore` — Oráculo Ciego (`10` tareas `HC1..HC10` · `100 pts` · `Model-IQ` vs `Frontier` vs `Local`)

| # | Fecha | Categoría / Entorno | Sistema / Modelo | Score (0-100) | Vacíos | HC1 | HC2 | HC3 | HC4 | HC5 | HC6 | HC7 | HC8 | HC9 | HC10 | Media/Tarea | Total |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2026-11-29 | Frontier Cloud (0 tools) | **Claude Sonnet 5.5** | **90.38** | 0 | 7.1 | 9.9 | 10.0 | 10.0 | 3.4 | 10.0 | 10.0 | 10.0 | 10.0 | 10.0 | 32.4s | 324s |
| 2 | 2026-11-29 | ApexSwarm + Model-IQ | **ApexSwarm Cloud v2 · Muse-816B (Legacy)** | **82.53** | 0 | 6.5 | 7.0 | 10.0 | 10.0 | 0.0 | 10.0 | 9.1 | 10.0 | 10.0 | 10.0 | 543.8s | 5438s |
| 3 | 2026-11-29 | Frontier Cloud (0 tools) | **Gemini Pro (Neon)** | **81.12** | 0 | 9.2 | 9.8 | 10.0 | 2.9 | 3.6 | 10.0 | 5.7 | 10.0 | 10.0 | 10.0 | 71.5s | 715s |
| 4 | 2026-11-29 | Frontier Cloud (0 tools) | **Gemini Flash (Hydrogen)** | **79.80** | 0 | 8.9 | 5.5 | 10.0 | 10.0 | 0.0 | 10.0 | 5.4 | 10.0 | 10.0 | 10.0 | 142.1s | 1421s |
| 5 | 2026-12-10 | ApexSwarm Hybrid Cloud (Muse-816B + DS4.1 + Beam-501B + SimVerify) | **ApexSwarm Cloud v5.5.1 Max-IQ (Muse-816B + DS4.1 + Beam-501B)** | **77.69** | 0 | 4.5 | 7.0 | 10.0 | 10.0 | 0.5 | 10.0 | 7.3 | 8.5 | 10.0 | 10.0 | 155.8s | 780s |
| 6 | 2026-11-29 | Model-IQ Direct (32K SSE) | **Muse-Spark-Open 816B (Raw)** | **72.38** | 0 | 6.5 | 8.7 | 10.0 | 1.5 | 5.7 | 10.0 | 0.0 | 10.0 | 10.0 | 10.0 | 204.8s | 2048s |
| 7 | 2026-11-29 | ApexSwarm + Model-IQ | **ApexSwarm Cloud v3 Max-IQ (Muse-816B + DS4.1)** | **71.48** | 0 | 0.0 | 9.8 | 10.0 | 4.8 | 7.2 | 9.7 | 0.0 | 10.0 | 10.0 | 10.0 | 122.0s | 1220s |
| 8 | 2026-11-29 | ApexSwarm + Model-IQ | **ApexSwarm Cloud v2 · DeepSeek v4.1 (Legacy)** | **71.12** | 0 | 6.4 | 9.5 | 10.0 | 3.0 | 0.9 | 7.0 | 8.2 | 6.2 | 10.0 | 10.0 | 287.0s | 2870s |
| 9 | 2026-11-29 | Model-IQ Direct (32K SSE) | **Kimi K3 (Raw)** | **58.35** | 3 | 8.6 | 8.4 | 10.0 | 7.2 | 7.7 | 10.0 | 0.0 | 0.0 | 6.5 | 0.0 | 298.1s | 2981s |
| 10 | 2026-11-29 | Model-IQ Direct (32K SSE) | **DeepSeek v4.1 Flash (Raw)** | **53.46** | 2 | 8.3 | 5.3 | 10.0 | 7.2 | 1.3 | 1.4 | 0.0 | 0.0 | 10.0 | 10.0 | 92.3s | 923s |
| 11 | 2026-11-29 | ApexSwarm + Model-IQ | **ApexSwarm Cloud v3 Turbo (DS4.1 + Muse-816B)** | **50.08** | 0 | 0.0 | 6.1 | 6.7 | 1.6 | 3.1 | 2.6 | 0.0 | 10.0 | 10.0 | 10.0 | 133.8s | 1338s |
| 12 | 2026-12-12 | Splash 1.7.8 (Inkling-2-Mini + Qwen4-35B-A3B DFlash2) + TensorFold (Qwen3.8-27B DFlash2) | **ApexSwarm v6.4-Lab Tri-Brain (M5 Max 128GB)** | **47.62** | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0s | 3400s |
| 13 | 2026-11-29 | Apple Silicon Local | **Inkling-2-Mini 1L (Local 30B)** | **43.46** | 4 | 2.3 | 7.0 | 0.0 | 10.0 | 4.2 | 0.0 | 0.0 | 0.0 | 10.0 | 10.0 | 203.3s | 2033s |
| 14 | 2026-11-29 | Apple Silicon Local | **ApexSwarm v0.2.0 Local (30B + 4B)** | **42.39** | 0 | 0.0 | 2.4 | 10.0 | 10.0 | 0.0 | 0.0 | 0.0 | 0.0 | 10.0 | 10.0 | 473.3s | 4733s |

### D. `ApexBench v4.0-Frontier` — Ingeniería Staff y Decisión (`18` tareas · `6` pilares · `100 pts` · `Model-IQ` vs `Frontier`)

| # | Fecha | Motor / Topología | Sistema / Modelo | Score (0-100) | Vacíos | Análisis | Foresight | Planif. | Arquit. | Mat.Avanz | Evolución | Media/Tarea | Total |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2026-12-10 | ApexSwarm Hybrid Cloud (Muse-816B + DS4.1 + Beam-501B + SimVerify) | **ApexSwarm Cloud v5.5.1 Max-IQ (Muse-816B + DS4.1 + Beam-501B)** | **98.62** | 0 | 100% | 98% | 100% | 100% | 100% | 93% | 92.8s | 898s |
| 2 | 2026-11-29 | Frontier Cloud (0 tools) | **Gemini Pro (Neon)** | **89.20** | 0 | 95% | 100% | 88% | 100% | 75% | 70% | 99.1s | 1783s |
| 3 | 2026-11-29 | Swarm 32K Single-Family (6×) | **ApexSwarm Cloud v2 · Muse-816B (Legacy)** | **79.45** | 0 | 38% | 98% | 100% | 94% | 100% | 36% | 470.2s | 8464s |
| 4 | 2026-11-29 | Swarm 32K Single-Family (7×) | **ApexSwarm Cloud v2 · DeepSeek v4.1 (Legacy)** | **73.00** | 1 | 69% | 100% | 100% | 35% | 100% | 36% | 291.3s | 5244s |
| 5 | 2026-11-29 | Frontier Cloud (0 tools) | **Gemini Flash (Hydrogen)** | **72.67** | 0 | 100% | 73% | 65% | 81% | 75% | 36% | 148.8s | 2679s |
| 6 | 2026-12-01 | Muse-816B + DS4.1 Paralelo · Waves 2,4,6,6 | **ApexSwarm Cloud v3 Max-IQ (Muse-816B + DS4.1)** | **72.50** | 0 | 69% | 67% | 100% | 62% | 100% | 36% | 151.8s | 1353s |
| 7 | 2026-12-01 | DS4.1 301t/s + Muse-816B Paralelo · 24× | **ApexSwarm Cloud v3 Turbo** | **71.98** | 0 | 55% | 65% | 69% | 98% | 100% | 36% | 52.8s | 331s |
| 8 | 2026-11-29 | Frontier Cloud (0 tools) | **Claude Sonnet 5.5** | **70.92** | 0 | 62% | 100% | 81% | 100% | 31% | 36% | 47.4s | 854s |
| 9 | 2026-11-29 | Model-IQ Directo (32K SSE) | **Muse-Spark-Open 816B (Raw)** | **66.00** | 5 | 100% | 100% | 38% | 35% | 62% | 64% | 166.2s | 2991s |
| 10 | 2026-11-29 | Model-IQ Directo (32K SSE) | **DeepSeek v4.1 Flash (Raw)** | **46.12** | 8 | 62% | 67% | 57% | 0% | 62% | 36% | 104.3s | 1877s |

### E. `ApexBench v5.0-Foresight` — Radiografía Base de Modelos `Model-IQ` en Crudo (`13` tareas · `5` pilares · `100 pts`)

| # | Fecha | Modelo en `Model-IQ` (`32K SSE`) | Score (0-100) | Vacíos | Dinámica 2º Ord | Causalidad | Estrategia POMDP | Arq. Adversarial | Juegos/Bifurc. | Media/Tarea |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2026-11-29 | **Model-IQ · muse-spark-open-816b-a42b-nvfp4** | **79.67** | 1 | 57% | 100% | 68% | 80% | 100% | 196.6s |
| 2 | 2026-11-29 | **Model-IQ · deepseek-v4-1-flash-1017** | **65.83** | 3 | 94% | 92% | 35% | 0% | 100% | 200.6s |
| 3 | 2026-11-29 | **Model-IQ · kimi-k3** | **60.37** | 4 | 65% | 99% | 35% | 0% | 100% | 419.6s |
| 4 | 2026-11-29 | **Model-IQ · glm-5-3-flash-2** | **16.00** | 9 | 0% | 35% | 0% | 0% | 50% | 409.3s |
| 5 | 2026-11-29 | **Model-IQ · deepseek-v4-pro-0813** | **7.00** | 12 | 0% | 35% | 0% | 0% | 0% | 517.8s |
| 6 | 2026-11-29 | **Model-IQ · qwen3-8-flash-next** | **0.00** | 13 | 0% | 0% | 0% | 0% | 0% | 427.1s |
| 7 | 2026-11-29 | **Model-IQ · qwen3-8-27b** | **0.00** | 13 | 0% | 0% | 0% | 0% | 0% | 500.4s |
| 8 | 2026-11-29 | **Model-IQ · glm-5-3** | **0.00** | 13 | 0% | 0% | 0% | 0% | 0% | 565.9s |

### F. Suites Públicas Internacionales Anti-Contaminación sobre `Model-IQ` (`LiveCodeBench-Hard`, `AIME 2025`)

| # | Fecha | Suite Pública | Configuración Evaluada | Acierto (%) | Problemas Superados | Media/Problema | Tiempo Acumulado |
|---:|---|---|---|---:|---:|---:|---:|
| 1 | 2026-12-02 | `AIME25` | **ApexSwarm Cloud v3 Max-IQ (Muse-816B + DS4.1)** | **96.67%** | `29 / 30` | 55.4s | 1660.5s |
| 2 | 2026-12-01 | `AIME25` | **ApexSwarm Cloud v3 Turbo (DS4.1 + Muse-816B)** | **83.33%** | `25 / 30` | 77.9s | 2336.6s |
| 3 | 2026-12-01 | `LIVECODEBENCH` | **ApexSwarm Cloud v3 Turbo (DS4.1 + Muse-816B)** | **100.00%** | `40 / 40` | 31.7s | 1268.5s |
| 4 | 2026-12-02 | `LIVECODEBENCH` | **ApexSwarm Cloud v3 Max-IQ (Muse-816B + DS4.1)** | **100.00%** | `40 / 40` | 30.3s | 1211.6s |
| 5 | 2026-12-02 | `MMLU_PRO` | **ApexSwarm Cloud v3 Max-IQ (Muse-816B + DS4.1)** | **93.00%** | `93 / 100` | 14.9s | 1490.9s |
| 6 | 2026-12-01 | `MMLU_PRO` | **ApexSwarm Cloud v3 Turbo (DS4.1 + Muse-816B)** | **90.00%** | `90 / 100` | 20.1s | 2008.8s |

### G. Suite de Trabajo Diario Real Local (`Real-Work v1` · `100 pts`)

| # | Fecha | Máquina / RAM | Versión | Configuración | Score Total | R1 WebApp (30) | R2 Tool-Fix (30) | R3 Arq-ES (25) | R4 Fast-Turn (15) | Tiempo |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 2026-12-12 | Apple M5 Max · 128GB | `v6.1-lab-r3` (`bfdf360`) | **ApexSwarm v6.0-Lab r3 Tri-Brain Turbo-IQ (M5 Max 128GB)** | **100.0** | 30.0 (103s) | 30.0 (116.6s) | 25.0 (12s) | 15.0 (1.88s) | 232.9s |
| 2 | 2026-12-10 | Apple M5 Max · 128GB | `v5.6 (0.5.0)` (`36d4d27`) | **ApexSwarm v5.6 Local Triad (M5 Max 128GB)** | **100.0** | 30.0 (28s) | 30.0 (92.8s) | 25.0 (117s) | 15.0 (2.21s) | 240.3s |
| 3 | 2026-12-09 | Apple M5 Max · 128GB | `v0.5.0 / v5.4-rd2612d` (`f812926`) | **ApexSwarm v5.4-rd2612d Default Triad (Splash 1.7.8 + StateTier + Full Fixes, M5 Max 128GB)** | **100.0** | 30.0 (30s) | 30.0 (94.5s) | 25.0 (124s) | 15.0 (1.64s) | 250.7s |
| 4 | 2026-12-12 | Apple M5 Max · 128GB | `v6.2-lab` (`a2cd7bc`) | **ApexSwarm v6.2-Lab Terminal-Agent (M5 Max 128GB)** | **100.0** | 30.0 (124s) | 30.0 (137.3s) | 25.0 (15s) | 15.0 (2.03s) | 278.2s |
| 5 | 2026-12-10 | Apple M5 Max · 128GB | `v0.5.2-v5.5+apexforge-jevgate` (`8dde48f`) | **ApexSwarm v5.5 + ApexForge JEV-Gate (M5 Max 128GB)** | **100.0** | 30.0 (35s) | 30.0 (123.0s) | 25.0 (240s) | 15.0 (1.66s) | 399.7s |
| 6 | 2026-12-07 | Apple M5 Max · 128GB | `v5.4-default-triad` (`f73b9af`) | **ApexSwarm v5.4 Default Triad (M5 Max 128GB)** | **98.5** | 30.0 (29s) | 30.0 (25.0s) | 25.0 (152s) | 13.5 (2.78s) | 209.0s |
| 7 | 2026-12-10 | Apple M5 Max · 128GB | `v0.5.2-v5.5+apexforge` (`5acfb9c`) | **ApexSwarm v5.5 + ApexForge (M5 Max 128GB)** | **98.5** | 30.0 (39s) | 30.0 (198.5s) | 25.0 (167s) | 13.5 (2.76s) | 407.2s |
| 8 | 2026-12-08 | Apple M5 Max · 128GB | `v5.4 Eco-48GB` (`e6dd206`) | **ApexSwarm v5.4 Mono-Primary Qwen4-35B UD-Q4_K_XL Direct (8L)** | **90.0** | 30.0 (77s) | 20.0 (2.0s) | 25.0 (105s) | 15.0 (1.69s) | 186.3s |
| 9 | 2026-12-12 | Apple M5 Max · 128GB | `v6.4-lab` (`a2cd7bc`) | **ApexSwarm v6.4-Lab** | **90.0** | 30.0 (51s) | 20.0 (136.9s) | 25.0 (19s) | 15.0 (2.36s) | 209.5s |
| 10 | 2026-12-09 | Apple M5 Max · 128GB | `v0.5.0 / v5.4-rd2612` (`f812926`) | **ApexSwarm v5.4-rd2612 Default Triad (Splash 1.7.8 + StateTier + TTC, M5 Max 128GB)** | **90.0** | 30.0 (35s) | 20.0 (25.4s) | 25.0 (153s) | 15.0 (1.26s) | 215.7s |
| 11 | 2026-12-08 | Apple M5 Max · 128GB | `v5.4 Eco-48GB` (`e6dd206`) | **ApexSwarm v5.4 Eco-48GB Qwen4-35B UD-Q6_K_XL Selective-Think (8L 64K PLE-2G)** | **90.0** | 30.0 (131s) | 20.0 (1.6s) | 25.0 (192s) | 15.0 (2.06s) | 326.3s |
| 12 | 2026-12-08 | Apple M5 Max · 128GB | `v5.4 Eco-48GB` (`e6dd206`) | **ApexSwarm v5.4 Eco-48GB Qwen4-35B UD-Q6_K_XL Direct (8L 64K PLE-2G)** | **88.5** | 30.0 (59s) | 20.0 (1.4s) | 25.0 (74s) | 13.5 (2.74s) | 137.1s |
| 13 | 2026-12-07 | Apple M5 Max · 128GB | `v5.4-triad-optin` (`f4051eb`) | **ApexSwarm v5.4 Triad (Inkling 8L + Qwen3.8-27B + Qwen4-35B UD-Q4_K_XL 8L)** | **88.5** | 30.0 (31s) | 20.0 (10.7s) | 25.0 (157s) | 13.5 (5.53s) | 204.2s |
| 14 | 2026-12-08 | Apple M5 Max · 128GB | `v5.4 Eco-48GB` (`e6dd206`) | **ApexSwarm v5.4 Eco-48GB XSwap (Qwen4-35B Q6 + Inkling Spec, Smart-Skip)** | **88.5** | 30.0 (123s) | 20.0 (1.4s) | 25.0 (238s) | 13.5 (2.88s) | 365.0s |
| 15 | 2026-12-07 | Apple M5 Max · 128GB | `v0.3.2 / v5.3.3-frontier` (`f3f2193`) | **ApexSwarm v5.3.3 Frontier (Splash 1.7.3 + 1.7.7 ANE M5Max Turbo)** | **88.5** | 30.0 (298s) | 20.0 (33.1s) | 25.0 (224s) | 13.5 (5.18s) | 560.8s |
| 16 | 2026-12-12 | Apple M5 Max · 128GB | `v6.1-lab` (`bfdf360`) | **ApexSwarm v6.1-Lab Tri-Brain Turbo-IQ (M5 Max 128GB)** | **88.0** | 18.0 (150s) | 30.0 (115.6s) | 25.0 (13s) | 15.0 (1.68s) | 280.3s |
| 17 | 2026-12-02 | Apple M4 Pro · 48GB | `v0.3.0 / v5.2` (`03c80a2`) | **ApexSwarm v5.2 Dual-Splash ANE M4Pro-48GB (Turbo)** | **83.5** | 30.0 (384s) | 15.0 (79.9s) | 25.0 (281s) | 13.5 (3.08s) | 747.9s |
| 18 | 2026-12-07 | Apple M5 Max · 128GB | `v0.3.2 / v5.3.2-frontier` (`f3f2193`) | **ApexSwarm v5.3.2 Frontier (Splash 1.7.3 + 1.7.7 ANE M5Max Turbo)** | **83.0** | 13.0 (124s) | 30.0 (29.3s) | 25.0 (103s) | 15.0 (1.36s) | 257.3s |
| 19 | 2026-12-02 | Apple M5 Max · 128GB | `v0.3.0 / v5.2` (`03c80a2`) | **Opt4 · Council 4-Modelos (Inkling + Qwen3.8-27B + Flash-Next 125B + Qwen3.5-9B)** | **78.0** | 18.0 (118s) | 30.0 (110.8s) | 25.0 (249s) | 5.0 (2.34s) | 479.9s |
| 20 | 2026-12-08 | Apple M4 Pro · 48GB | `v5.4 Eco-48GB` (`e6dd206`) | **ApexSwarm v5.4 Eco-48GB Mono-Inkling (4L 64K PHOTON-JEV)** | **75.0** | 30.0 (70s) | 8.0 (23.4s) | 25.0 (183s) | 12.0 (8.77s) | 285.1s |
| 21 | 2026-12-08 | Apple M4 Pro · 48GB | `v5.4 Eco-48GB` (`e6dd206`) | **ApexSwarm v5.4 Eco-48GB Mono-Inkling (3L 49K Eco48-Cascade)** | **75.0** | 30.0 (91s) | 8.0 (30.1s) | 25.0 (229s) | 12.0 (8.45s) | 358.6s |
| 22 | 2026-12-07 | Apple M5 Max · 128GB | `v0.3.2 / v5.3` (`f3f2193`) | **ApexSwarm v0.3.2 (v5.3) · MLX Post-Think LoopCD + Qwen3.8-27B + Qwen3.5-9B** | **75.0** | 30.0 (651s) | 8.0 (19.6s) | 25.0 (297s) | 12.0 (6.53s) | 974.0s |
| 23 | 2026-12-01 | Apple M5 Max · 128GB | `v0.3.0 / v5.2` (`03c80a2`) | **Opt2 · M5-NAX EXL3-2.5b 8L + Qwen3.8-27B + Qwen3.5-9B (Turbo)** | **73.0** | 18.0 (117s) | 20.0 (110.8s) | 25.0 (232s) | 10.0 (54.33s) | 514.5s |
| 24 | 2026-12-01 | Apple M5 Max · 128GB | `v0.3.0 / v5.2` (`03c80a2`) | **Opt1 · Splash-Inkling 8L + Qwen3.8-27B + Qwen3.5-9B** | **66.0** | 18.0 (139s) | 8.0 (89.1s) | 25.0 (212s) | 15.0 (2.21s) | 442.4s |
| 25 | 2026-12-02 | Apple M5 Max · 128GB | `v0.3.0 / v5.2` (`03c80a2`) | **Opt3 · Splash-Inkling 8L + Qwen3.8-Flash-Next 125B + Qwen3.5-9B** | **64.5** | 18.0 (149s) | 8.0 (173.1s) | 25.0 (203s) | 13.5 (3.41s) | 528.2s |
| 26 | 2026-12-07 | Apple M5 Max · 128GB | `v0.3.2 / v5.3` (`f3f2193`) | **ApexSwarm v0.3.2 (v5.3) · Eco-12GB m64 KL-Healed + Qwen3.8-27B + Qwen3.5-9B** | **54.0** | 13.0 (393s) | 20.0 (40.2s) | 19.0 (178s) | 2.0 (7.20s) | 619.0s |

### H. `Harness E2E Bench v2` — Agentes CLI Reales sobre `ApexSwarm + Model-IQ` (`OpenCode 2.0.27` vs `OMP`)

| # | Fecha | Arnés CLI + Backend | `S1_fast_qa` | `S2_web_create` (Canvas) | `S3_surgical_edit` | `S4_python_verify` | Tiempo Total E2E |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | 2026-11-30 | **OpenCode 2.0.27 sobre ApexSwarm + Model-IQ** | 4.93s | 84.49s | 20.65s | 25.69s | **135.76s** |
| 2 | 2026-11-30 | **omp 18.20.0 sobre ApexSwarm + Model-IQ** | 10.79s | 183.96s | 113.26s | 39.05s | **347.06s** |

### I. Escalado de Rendimiento Paralelo (`Model-IQ Cloud 4x → 96x` y `Apple Silicon Local 1L → 20L`)

**Model-IQ Concurrency · deepseek-v4-1-flash-1017** — _Fecha: `2026-11-29` · Pico agregado: **`4189.6 tok/s`** · `0` errores HTTP 429/5xx_

| Concurrencia (`N`) | Completadas (`OK/Total`) | Throughput Agregado (`tok/s`) | Velocidad/Flujo (`tok/s`) | TTFT `p50` (s) | TTFT `p95` (s) | Tiempo Ráfaga (s) |
|---:|---:|---:|---:|---:|---:|---:|
| `4x` | `4/4` | **572.5** | 162.4 | 0.66s | 1.08s | 2.77s |
| `8x` | `8/8` | **1175.4** | 168.6 | 0.40s | 0.53s | 2.74s |
| `12x` | `12/12` | **1085.3** | 141.8 | 0.51s | 2.56s | 4.32s |
| `16x` | `16/16` | **1856.2** | 130.4 | 0.39s | 1.05s | 3.35s |
| `24x` | `24/24` | **2415.9** | 114.6 | 0.40s | 0.64s | 3.82s |
| `32x` | `32/32` | **2544.8** | 91.8 | 0.55s | 0.80s | 4.94s |
| `48x` | `48/48` | **2833.7** | 74.8 | 0.99s | 1.15s | 6.35s |
| `64x` | `64/64` | **4189.6** | 73.5 | 0.72s | 0.92s | 6.03s |
| `96x` | `96/96` | **3901.4** | 58.5 | 0.60s | 6.07s | 9.86s |

**Model-IQ Concurrency · muse-spark-open-816b-a42b-nvfp4** — _Fecha: `2026-11-29` · Pico agregado: **`3119.1 tok/s`** · `0` errores HTTP 429/5xx_

| Concurrencia (`N`) | Completadas (`OK/Total`) | Throughput Agregado (`tok/s`) | Velocidad/Flujo (`tok/s`) | TTFT `p50` (s) | TTFT `p95` (s) | Tiempo Ráfaga (s) |
|---:|---:|---:|---:|---:|---:|---:|
| `4x` | `4/4` | **548.8** | 148.4 | 0.59s | 0.65s | 3.79s |
| `8x` | `8/8` | **939.2** | 131.3 | 0.57s | 0.60s | 4.58s |
| `12x` | `12/12` | **1115.3** | 102.1 | 0.59s | 0.64s | 5.72s |
| `16x` | `16/16` | **1511.6** | 102.8 | 0.28s | 0.60s | 5.57s |
| `24x` | `24/24` | **1876.2** | 96.5 | 0.46s | 0.66s | 6.75s |
| `32x` | `32/32` | **2160.0** | 81.9 | 0.61s | 1.68s | 7.64s |
| `48x` | `48/48` | **2662.2** | 62.8 | 0.90s | 0.94s | 9.62s |
| `64x` | `64/64` | **2824.9** | 58.7 | 0.52s | 6.39s | 11.77s |
| `96x` | `96/96` | **3119.1** | 47.5 | 0.52s | 8.91s | 16.02s |

**Inkling-2-Mini EXL3 2.50bpw + DFlash2 (1L..20L Scaling)** — _Apple M5 Max · 128 GB · Fecha: `2026-12-01` · Motor: `TensorFold PR5610 (M5 NAX)`_

| Carriles (`L`) | Wall tok/s Agregado | Decode tok/s Medio/Carril | Peor Carril tok/s | TTFT Mediana (s) | RSS VRAM (GB) |
|---:|---:|---:|---:|---:|---:|
| 1L | **206.7** | 228.0 | 228.0 | 0.12s | 9.60 GB |
| 2L | **339.3** | 196.2 | 196.2 | 0.20s | 9.60 GB |
| 4L | **466.8** | 148.7 | 142.3 | 0.39s | 9.61 GB |
| 8L | **665.3** | 116.5 | 110.2 | 0.75s | 9.61 GB |
| 12L | **664.0** | 81.8 | 72.7 | 1.11s | 9.61 GB |
| 16L | **612.2** | 59.2 | 49.6 | 1.53s | 9.60 GB |
| 20L | **605.5** | 47.7 | 39.0 | 1.89s | 9.60 GB |

**Inkling-2-Mini NVFP4 + DFlash2 (Splash 1.7.7 · 1L..8L Shootout)** — _Apple M5 Max · 128 GB · Fecha: `2026-12-06` · Motor: `Splash 1.7.7 (ANE-FFN + int8-KV)`_

| Carriles (`L`) | Wall tok/s Agregado | Decode tok/s Medio/Carril | Peor Carril tok/s | TTFT Mediana (s) | RSS VRAM (GB) |
|---:|---:|---:|---:|---:|---:|
| 1L | **141.8** | 141.8 | 141.8 | 0.07s | 3.07 GB |
| 4L | **353.8** | 88.5 | 88.5 | 0.18s | 3.19 GB |
| 8L | **539.3** | 67.4 | 67.4 | 0.21s | 3.31 GB |

**Inkling-2-Mini NVFP4 + DFlash2 (Splash 1.7.3 · 1L..8L Shootout)** — _Apple M5 Max · 128 GB · Fecha: `2026-12-06` · Motor: `Splash 1.7.3 (int8-KV)`_

| Carriles (`L`) | Wall tok/s Agregado | Decode tok/s Medio/Carril | Peor Carril tok/s | TTFT Mediana (s) | RSS VRAM (GB) |
|---:|---:|---:|---:|---:|---:|
| 1L | **152.7** | 152.7 | 152.7 | 0.06s | 3.04 GB |
| 4L | **347.4** | 86.8 | 86.8 | 0.18s | 3.11 GB |
| 8L | **475.2** | 59.4 | 59.4 | 0.22s | 3.35 GB |

**Inkling-2-Mini EXL3 4.5bpw + DFlash2 (TensorFold v1.3.10 · 1L..8L Shootout)** — _Apple M5 Max · 128 GB · Fecha: `2026-12-06` · Motor: `TensorFold v1.3.10 (#6113-fixed)`_

| Carriles (`L`) | Wall tok/s Agregado | Decode tok/s Medio/Carril | Peor Carril tok/s | TTFT Mediana (s) | RSS VRAM (GB) |
|---:|---:|---:|---:|---:|---:|
| 1L | **71.9** | 71.9 | 71.9 | 0.40s | 17.60 GB |
| 4L | **135.5** | 33.9 | 33.9 | 1.57s | 17.60 GB |
| 8L | **166.6** | 20.8 | 20.8 | 3.04s | 17.60 GB |

**Inkling-2-Mini EXL3 2.5bpw + DFlash2 (TensorFold v1.3.10 · 1L..8L Shootout)** — _Apple M5 Max · 128 GB · Fecha: `2026-12-06` · Motor: `TensorFold v1.3.10`_

| Carriles (`L`) | Wall tok/s Agregado | Decode tok/s Medio/Carril | Peor Carril tok/s | TTFT Mediana (s) | RSS VRAM (GB) |
|---:|---:|---:|---:|---:|---:|
| 1L | **144.6** | 144.6 | 144.6 | 0.23s | 10.33 GB |
| 4L | **239.1** | 59.8 | 59.8 | 0.86s | 10.33 GB |
| 8L | **292.6** | 36.6 | 36.6 | 1.79s | 10.33 GB |

**Inkling-2-Mini NVFP4 + DFlash2 (oMLX v0.8.5 LoopCD=OFF · 1L..4L Shootout)** — _Apple M5 Max · 128 GB · Fecha: `2026-12-06` · Motor: `oMLX v0.8.5 (affine8-KV, real logprobs)`_

| Carriles (`L`) | Wall tok/s Agregado | Decode tok/s Medio/Carril | Peor Carril tok/s | TTFT Mediana (s) | RSS VRAM (GB) |
|---:|---:|---:|---:|---:|---:|
| 1L | **107.6** | 107.6 | 107.6 | 0.20s | 19.17 GB |
| 4L | **127.9** | 32.0 | 32.0 | 0.74s | 19.23 GB |

**Inkling-2-Mini NVFP4 + DFlash2 (oMLX v0.8.5 LoopCD=ON · 1L..4L Shootout)** — _Apple M5 Max · 128 GB · Fecha: `2026-12-06` · Motor: `oMLX v0.8.5 (LoopCD=ON, affine8-KV, real logprobs)`_

| Carriles (`L`) | Wall tok/s Agregado | Decode tok/s Medio/Carril | Peor Carril tok/s | TTFT Mediana (s) | RSS VRAM (GB) |
|---:|---:|---:|---:|---:|---:|
| 1L | **84.9** | 84.9 | 84.9 | 0.23s | 19.13 GB |
| 4L | **94.2** | 23.6 | 23.6 | 0.91s | 19.19 GB |

**Qwen4-35B-A3B UD-Q6_K_XL + DFlash2 (Splash 1.7.7 · 1L..8L Shootout)** — _Apple M5 Max · 128 GB · Fecha: `2026-12-07` · Motor: `Splash 1.7.7 (PLE-RAM, int8-KV, activations=auto)`_

| Carriles (`L`) | Wall tok/s Agregado | Decode tok/s Medio/Carril | Peor Carril tok/s | TTFT Mediana (s) | RSS VRAM (GB) |
|---:|---:|---:|---:|---:|---:|
| 1L | **124.1** | 127.1 | 127.1 | 0.10s | 50.00 GB |
| 4L | **420.4** | 112.9 | 108.8 | 0.16s | 50.00 GB |
| 8L | **645.9** | 86.3 | 83.0 | 0.17s | 50.00 GB |

**Qwen4-35B-A3B UD-Q4_K_XL + DFlash2 (Splash 1.7.7 · 1L..8L Shootout)** — _Apple M5 Max · 128 GB · Fecha: `2026-12-07` · Motor: `Splash 1.7.7 (PLE-RAM, int8-KV, activations=auto)`_

| Carriles (`L`) | Wall tok/s Agregado | Decode tok/s Medio/Carril | Peor Carril tok/s | TTFT Mediana (s) | RSS VRAM (GB) |
|---:|---:|---:|---:|---:|---:|
| 1L | **293.4** | 299.7 | 299.7 | 0.03s | 36.00 GB |
| 4L | **647.6** | 173.8 | 168.1 | 0.12s | 36.00 GB |
| 8L | **902.4** | 122.1 | 116.4 | 0.14s | 36.00 GB |

### J. A/B Anti-Contaminación: Parches Quirúrgicos & Auditoría Long-Context (`24K–79.5K tok`, 11 Tareas · `21 pts`)

| # | Fecha | Máquina / RAM | Versión | Configuración | Score Total | Tareas PASS | Pilar F (`T1–T4`, 14) | Parches Held-Out (`P1–P3`, 3) | Long-Ctx (`LC1–LC4 24K–79.5K`, 4) | Tiempo |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 2026-12-07 | Apple M5 Max · 128GB | `v5.3.3` (`1ac1320`) | **ApexSwarm v5.3.3 After (PatchSwarm=1, LongCtxSwarm=1)** | **100.0%** (`21.0/21.0`) | `11/11` | 14.0/14.0 | 3.0/3.0 | 4.0/4.0 | 1616.7s |
| 2 | 2026-12-07 | Apple M5 Max · 128GB | `baseline-solo` (`1ac1320`) | **Solo Inkling-2-Mini NVFP4 (Splash 1.7.3, 65K ctx)** | **90.5%** (`19.0/21.0`) | `9/11` | 14.0/14.0 | 2.0/3.0 | 3.0/4.0 | 343.5s |
| 3 | 2026-12-07 | Apple M5 Max · 128GB | `v5.3.2` (`1ac1320`) | **ApexSwarm v5.3.2 Before (PatchSwarm=0, LongCtxSwarm=0)** | **90.5%** (`19.0/21.0`) | `9/11` | 14.0/14.0 | 2.0/3.0 | 3.0/4.0 | 1640.6s |
| 4 | 2026-12-07 | Apple M5 Max · 128GB | `baseline-solo` (`1ac1320`) | **Solo Qwen3.8-27B ANE (Splash 1.7.7, 49K ctx)** | **61.9%** (`13.0/21.0`) | `6/11` | 10.0/14.0 | 0.0/3.0 | 3.0/4.0 | 758.9s |

### K. Validación Held-Out: Parches Quirúrgicos & Long-Context (`longctx-patches-heldout` · 6 Tareas)

| # | Fecha | Máquina / RAM | Versión | Configuración | Score (%) | PASS | Parches | Long-Ctx | Tiempo |
|---:|---|---|---|---|---:|---:|---:|---:|---:|
| 1 | 2026-12-07 | Apple M5 Max · 128GB | `v5.4-default-triad` (`f73b9af`) | **ApexSwarm v5.4 Default Triad (M5 Max 128GB)** | **100.0%** | `6/6` | 100% | 100% | 1089.5s |

### L. Tool-Calling Multi-Turno Real (`tools-real-v1` · 6 Escenarios)

| # | Fecha | Máquina / RAM | Versión | Configuración | Score (%) | PASS | Err. Esquema | Media/Tarea | Tiempo Total |
|---:|---|---|---|---|---:|---:|---:|---:|---:|
| 1 | 2026-12-07 | Apple M5 Max · 128GB | `v5.4-default-triad` (`f73b9af`) | **ApexSwarm v5.4 Default Triad (M5 Max 128GB)** | **100.0%** | `6/6` | 0 | 11.42s | 68.54s |

<!-- AUTO-GENERATED-RESULTS:END -->

<!-- PHOTON-4TRACKS:START -->
## PHOTON × ApexSwarm — 4 Tracks Reales v2 (`Apple M5 Max · 128 GB · MLX 0.32.2 GPU`)

_Fecha: `2026-12-07` · Commit base: `f3f2193` · Verificación cruzada: **`70/70 pytest PASS`** · Fuentes JSON: `output/photon_{track1,jev,draft,draft_3b,uptrain}/bench_results.json`_

| Track | Estado Producción | Módulo / Checkpoint | Métrica Principal Medida | Resultado vs Baseline (v1 → v2) |
|---|---|---|---|---|
| **1. RecGen Compaction + Tabla 5** | ✅ **Default ON** | `inkling_lab/photon_context.py` + `scripts/apex_swarm.py` (`APEX_PHOTON_PERTURB=auto`) + `swarm_board.py` | 6 trazas OMP (`2.64M → 118K` chars) + A/B Tabla 5 (`tb:18923`, 176 calls) | **`95.53%` menos chars** (`1.20 ms` inc, **`98.16%`** recall) · Tabla 5 `pass@5`: **`75.0%`** vs `68.75%` std (`+6.25 pp`, `100%` invariantes) |
| **2. `PHOTON-JEV` Router** | ✅ **Default ON** | `inkling_lab/photon_jev.py` + `jev_router.py` (`jev_mode="photon"`) · `model.safetensors` (`9.17 MB`) | Held-out (`n=505`): Route / Intent / Death-Spiral + escalado `512..16384` | **Route `94.65%`**, **Intent `94.85%`**, **Death-Spiral ROC-AUC `1.000`** (`0/118` FPs) · @16K: **`12.19 ms` (`92.6 MB`)**, **`42.67×` KV**, **`435.3×`** vs `18923` |
| **3. `PHOTON-Draft v2` Lossless** | 🟢 **Fast-Path Opt-In** (`adaptive_k=True`) | `inkling_lab/photon_draft.py` + `spec_decode.py` · `W=64` ring buffer (**`192 KB` O(1) KV**), `1.13 ms` draft | 9 prompts *held-out* (`1152/1152` tok, `T=0`, vs `Qwen2.5-Coder-1.5B` `306 tok/s` AR) + bonus `3B` | **`100%` lossless** · Global: `0.801×` (v1) → **`1.060×` (`324.2 tok/s`)** · `python_1`: **`1.17×` (`358.5 tok/s`)** · Tool-call JSON: **`1.84×` (`561.8 tok/s`, `tau=3.43`)** · `3B`: `1.013×–1.148×` |
| **4. `PHOTON-Uptrain v2` 16-Lane** | 🟢 **Admitido Aux `CodeT`/`DiffProbe`** (`T>=512`, `N=8..16`) | `experimental/photon_uptrain/` · Split-Backbone `B=4` (`C=[4]`, `W=160`, `uptrain_adapters.safetensors` `143 MB`) | 10 funciones inéditas × 16 carriles (`160` lanes, `30` mutantes) + `N=16 @ T=2048` vs Vanilla `0.5B` | **Mutant-kill: `0%` (v1) → `70.0%` (`21/30`, `10/10` fns) vs Vanilla `63.3%` (`19/30`, `+6.7 pp`!)** · Raw AST **`74.4%` vs `62.5%`** · Sandbox pass **`41.9%`** · @`N=16,T=2048`: **`9.54×` menos KV (`43.5 vs 415 MB`)**, **`9.94×` TPM**, **`7.47×` menos RAM (`1.56 vs 11.63 GB`)** |
<!-- PHOTON-4TRACKS:END -->

<!-- PHOTON-VIAS123:START -->
## PHOTON × ApexSwarm — Vías P0/P1 Completadas (1: Phrase-Tree · 2: KVA Split Prefill · 3: ConvexKV Multi-Lane Eco-48GB)

_Fecha: `2026-12-07` · Máquina: `Apple M5 Max · 128 GB (tb)` · Motor: `MLX 0.32.2 GPU` · Verificación: **`132/132 pytest PASS`** + **CI ParityGate `ε_A` PASS (`1.1s`, `0/36,864` Zero-Breaker)** · Fuentes JSON: `output/photon_{phrase_draft,phrase_draft_3b,kva_prefill}/bench_results.json`, `output/photon_convex_kv/batch_eco48_bench.json`_

### Vía 1 — Phrase-Level Prefix-Tree Drafting (`arXiv:2611.12464`, `inkling_lab/phrase_draft.py`)

| Modelo Target (4-bit MLX) | Modo | Checkpoint | Exact Match (`9` prompts) | `decode tok/s` | Speedup vs AR | `τ` medio | Draft ms | Picos por prompt |
|---|---|---:|:---:|---:|---:|---:|---:|---|
| **`Qwen2.5-Coder-1.5B-4bit`** | Baseline AR | — | — | `306.27` | `1.000×` | `1.00` | — | — |
| **`Qwen2.5-Coder-1.5B-4bit`** | `PHOTON-Draft v2 adaptive_k` | `~180 MB` | `9/9 (100%)` | `324.20` | `1.060×` | `1.73` | `1.13 ms` | `tool_call = 1.84×` |
| **`Qwen2.5-Coder-1.5B-4bit`** | **`phrase_full_16`** | **`3.69 MB` (`1.84M`)** | **`9/9 (100%, 1152/1152)`** | **`404.58`** | **`1.321×`** | **`2.78`** | **`0.32 ms`** | `python_2 = 3.04×`, `tool_call_0 = 2.66×` |
| **`Qwen2.5-Coder-1.5B-4bit`** | **`phrase_full_16_tight`** | **`3.69 MB` (`1.84M`)** | **`9/9 (100%, 1152/1152)`** | **`418.10`** | **`1.365×` (`+28.8%` vs v2!)** | **`2.74`** | **`0.32 ms`** | `python_2 = 3.04× (τ=7.11)`, `tool_call_0 = 2.66×`, `python_0 = 1.84×` |
| **`Qwen2.5-Coder-3B-4bit`** | Baseline AR | — | — | `179.60` | `1.000×` | `1.00` | — | — |
| **`Qwen2.5-Coder-3B-4bit`** | **`phrase_full_16`** | **`4.21 MB` (`2.11M`)** | **`9/9 (100%, 1152/1152)`** | **`220.00`** | **`1.225×`** | **`2.91`** | **`0.40 ms`** | `tool_call_0 = 2.49× (τ=8.00)`, `tool_call_1 = 2.19×`, `python_2 = 2.06×` |

### Vía 2 — KVA Split Prefill en `Inkling-2-Mini` (`48` visitas lógicas, `inkling_lab/kva_prefill.py`, auditado con `ParityGate ε_A`)

| Contexto (`T`) | Modo | Prefill TTFT | Reducción TTFT | Speedup | Aguja Fría | `KL` (nats) | `top1` / `conf_top1` | `ParityGate ε_A` | Admisión |
|---:|---|---:|---:|---:|:---:|---:|:---:|:---:|:---:|
| **`9,061` tok** | `exact` | `7.858s` | `0.00%` | `1.00×` | ✅ | `0.00000` | `1.000 / 1.000` | ✅ PASS | Baseline |
| **`9,061` tok** | **`coda_slide_skip`** | **`6.916s`** | **`-11.99%`** | **`1.14×`** | **✅** | **`0.00691`** | **`1.000 / 1.000`** | **✅ PASS** | **🟢 Opt-In (`APEX_KVA_PREFILL=coda_slide_skip`)** |
| **`9,061` tok** | `kva_75_slide_skip` | `6.225s` | `-20.79%` | `1.26×` | ✅ | `1.85045` | `0.750 / 0.846` | ❌ FAIL | Solo experimental |
| **`9,061` tok** | `kva_75_corefresh` | `5.792s` | `-26.29%` | `1.36×` | ✅ | `1.86355` | `0.750 / 0.846` | ❌ FAIL | Solo experimental |
| **`16,936` tok** | `exact` | `15.569s` | `0.00%` | `1.00×` | ✅ | `0.00000` | `1.000 / 1.000` | ✅ PASS | Baseline |
| **`16,936` tok** | **`coda_slide_skip`** | **`14.527s`** | **`-6.69%`** | **`1.07×`** | **✅** | **`0.00997`** | **`1.000 / 1.000`** | **✅ PASS** | **🟢 Opt-In (`APEX_KVA_PREFILL=coda_slide_skip`)** |
| **`16,936` tok** | `kva_75_slide_skip` | `13.476s` | `-13.44%` | `1.16×` | ✅ | `5.99144` | `0.625 / 0.833` | ❌ FAIL | Solo experimental |
| **`16,936` tok** | `kva_75_corefresh` | `12.416s` | `-20.26%` | `1.25×` | ✅ | `4.49532` | `0.625 / 0.833` | ❌ FAIL | Solo experimental |

### Vía 3 — `ContinuousBatchEngine(kv_mode="convex")` + Auto Byte-Engram Multi-Lane en `Inkling-2-Mini` (`Perfil 48 GB Eco-VRAM`)

_Pesos `Inkling-2-Mini`: **`16.24 GB`** · Promoción `ByteEngramIndex -> promote_convex_blocks_for_query()` 100% automática por request · Total aguja fría: **`66/66 (100.0%)`**._

| Contexto (`T`) | Carriles (`N`) | Modo | TTFT | Decode Agregado | Por Carril | KV Global (`ConvexKV`) | Compresión vs `bf16` / `tiered` | Pico GPU RAM | Eco-48GB? | Bloques Auto-Promovidos | Aguja Fría |
|---:|---:|---|---:|---:|---:|---:|---:|---:|:---:|---|:---:|
| **`4,567` tok** | `1` | `convex` | `3,039 ms` | **`40.1 tok/s`** | `40.10` | `26.1 MB` | `5.7×` / `2.0×` | `18.34 GB` | ✅ | `[39, 40, 41]` | **`1/1 (100%)`** |
| **`4,567` tok** | `4` | `convex` | `3,078 ms` | **`112.9 tok/s`** | `28.23` | `104.5 MB` | `5.7×` / `2.0×` | `18.34 GB` | ✅ | `[39, 40, 41]` | **`4/4 (100%)`** |
| **`4,567` tok** | `8` | `convex` | `3,172 ms` | **`166.3 tok/s`** | `20.79` | `209.1 MB` | `5.7×` / `2.0×` | `18.34 GB` | ✅ | `[39, 40, 41]` | **`8/8 (100%)`** |
| **`4,567` tok** | **`16`** | `convex` | `3,443 ms` | **`208.4 tok/s`** | `13.03` | `418.1 MB` | `5.7×` / `2.0×` | **`18.79 GB`** | **✅** | `[39, 40, 41]` | **`16/16 (100%)`** |
| **`16,942` tok** | `1` | `convex` | `11,560 ms` | **`37.7 tok/s`** | `37.70` | `27.6 MB` | **`20.1×`** / **`6.9×`** | `19.19 GB` | ✅ | `[154, 155, 156]` | **`1/1 (100%)`** |
| **`16,942` tok** | `4` | `convex` | `12,719 ms` | **`108.2 tok/s`** | `27.05` | `110.5 MB` | **`20.1×`** / **`6.9×`** | `19.23 GB` | ✅ | `[154, 155, 156]` | **`4/4 (100%)`** |
| **`16,942` tok** | `8` | `convex` | `12,483 ms` | **`160.1 tok/s`** | `20.01` | `221.1 MB` | **`20.1×`** / **`6.9×`** | `19.23 GB` | ✅ | `[154, 155, 156]` | **`8/8 (100%)`** |
| **`16,942` tok** | **`16`** | **`convex`** | `12,411 ms` | **`200.1 tok/s`** | `12.51` | **`442.1 MB`** *(vs `8.88 GB` bf16)* | **`20.1×`** / **`6.9×`** | **`19.23 GB`** | **✅** | `[154, 155, 156]` | **`16/16 (100%)`** |
| **`16,943` tok** | **`8`** | **`KVA + convex`** (`coda_slide_skip`) | **`11,397 ms` (`-8.7%`)** | **`154.3 tok/s`** | `19.29` | `221.3 MB` | **`20.1×`** / **`6.9×`** | **`19.23 GB`** | **✅** | `[154, 155, 156]` | **`8/8 (100%)`** |
<!-- PHOTON-VIAS123:END -->

<!-- PHOTON-VIA8-IPC:START -->
### Vía 8 — Capa `IPC-PHOTON` (`4-Zone Prefix Compiler` + `3-Tier Radix NVMe k8v4` + `Fork-on-Query`) en `Inkling-2-Mini` (`17,028` tokens)

_Fecha: `2026-12-07` · Máquina: `Apple M5 Max · 128 GB (tb)` · Módulo: `inkling_lab/ipc_photon.py` + `ContinuousBatchEngine` · Verificación: **`135/135 pytest PASS`** · Documento compartido `16,992` tok con **3 agujas frías independientes (`20%`, `50%`, `78%`)** · `NVMe store`: `347.7 MB` · `4-Zone Cache-Bust Audit`: `hit_ratio = 1.000, busted_zone = "none"` · Total aguja fría: **`19/19 (100.0%)`**._

| Turno | Escenario (`T = 17,028` tok) | Carriles (`N`) | Aguja Objetivo | Prefijo Saltado | TTFT | Speedup vs Cold Turn 1 *(vs `11.4s` prefill puro)* | Fork / NVMe Restore | Lectura NVMe | KV Global (`21.05×` vs bf16) | Pico GPU RAM | Eco-48GB? | Bloques Restaurados | Aguja Fría |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|:---:|---|:---:|
| **Turn 1** | **Cold Prefill + NVMe `k8v4` Spill** (`KVA coda_slide_skip`) | `1` | `Alpha @ 20%` | `0.0%` | `23,237.1 ms` | `1.00×` *(base)* | — | `0.0 MB` *(escribe `347.7 MB`)* | `26.5 MB` | `19.22 GB` | ✅ | `[102, 103, 104]` | **`1/1 (100%)`** |
| **Turn 2** | **Warm Tier-0 `Fork-on-Query`** (nueva aguja desde NVMe) | `1` | `Beta @ 50%` | **`98.47%`** (`16,768` tok) | **`550.2 ms`** | **`42.23×`** *(**`20.7×`**)* | **`10.9 ms`** (`4.6 ms` NVMe) | **`1.30 MB`** | `26.5 MB` | **`17.48 GB`** | **✅** | `[261, 262, 263]` | **`1/1 (100%)`** |
| **Turn 3** | **Warm Tier-0 Multi-Lane Burst** (nueva aguja desde NVMe) | **`8`** | `Gamma @ 78%` | **`98.47%`** | **`2,717.1 ms`** | **`8.55×`** *(**`4.2×`**)* | `69.8 ms` (`4.1 ms` NVMe) | **`1.30 MB`** | `212.0 MB` | **`21.63 GB`** | **✅** | `[410, 411, 412]` | **`8/8 (100%)`** |
| **Turn 4** | **Cold Engine Restart desde NVMe** *(RAM vacía → recarga disco)* | `1` | `Alpha @ 20%` | **`98.47%`** (`nvme_hits=1`) | **`575.2 ms`** | **`40.40×`** *(**`19.8×`**)* | **`9.8 ms`** (`4.0 ms` NVMe) | **`129.5 MB`** *(Tier-0 + 3 blk)* | `26.5 MB` | **`17.40 GB`** | **✅** | `[102, 103, 104]` | **`1/1 (100%)`** |
| **Turn 5** | **Post-Restart Multi-Lane Burst** | **`8`** | `Beta @ 50%` | **`98.47%`** | **`2,465.0 ms`** | **`9.43×`** *(**`4.6×`**)* | `23.7 ms` (`4.1 ms` NVMe) | **`1.30 MB`** | `212.0 MB` | **`21.62 GB`** | **✅** | `[261, 262, 263]` | **`8/8 (100%)`** |
<!-- PHOTON-VIA8-IPC:END -->

<!-- PHOTON-VIA6-METAL:START -->
### Vía 6 — Kernel Metal Fusionado `convex_relative_decode_attention` (`inkling_lab/kernels.py` + `layers.py` + `slot_positions()` `O(1)`)

_Fecha: `2026-12-07` · Máquina: `Apple M5 Max · 128 GB (tb)` · Verificación: **`149/149 pytest PASS`** · **ParityGate `ε_A` en `Inkling-2-Mini` `16,942` tok**: **`PASS`** (`KL = 0.000986 nats`, `top1 = 1.000`, `conf_top1 = 1.000`, `exact_text_match = True`, **`25/25 (100%)`** aguja fría en `N=1,8,16`) · Fuente JSON: `output/photon_convex_metal/bench_results.json`_

| Geometría (`8` visitas globales, `Hq=24, Hkv=8, D=128, R=128`) | Contexto Lógico | Slots Activos (`S`) | `B` (lanes) | Referencia MLX (`8` visitas) | Kernel Metal Fusionado (`8` visitas) | Latencia / Capa | Speedup Kernel | `bf16` Mean Abs Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`16K · B=1`** | `16,384` tok | `768` | `1` | `1.163 ms` | **`0.289 ms`** | **`0.0362 ms`** | **`4.02×`** | `0.000036` |
| **`16K · B=8`** | `16,384` tok | `768` | `8` | `3.264 ms` | **`0.727 ms`** | **`0.0909 ms`** | **`4.49×`** | `0.000036` |
| **`16K · B=16`** | `16,384` tok | `768` | `16` | `6.439 ms` | **`1.222 ms`** | **`0.1527 ms`** | **`5.27×`** | `0.000035` |
| **`65K · B=1`** | `65,536` tok | `1,088` | `1` | `1.312 ms` | **`0.476 ms`** | **`0.0595 ms`** | **`2.76×`** | `0.000035` |
| **`65K · B=8`** | `65,536` tok | `1,088` | `8` | `4.984 ms` | **`1.705 ms`** | **`0.2132 ms`** | **`2.92×`** | `0.000035` |
| **`65K · B=16`** | `65,536` tok | `1,088` | `16` | `8.402 ms` | **`2.870 ms`** | **`0.3588 ms`** | **`2.93×`** | `0.000034` |

_Nota de Ley de Amdahl en `Inkling-2-Mini` completo (`16K` E2E): al reducir la atención global `ConvexKV` de `1.16–6.44 ms` a `0.29–1.22 ms` (`< 1.5%` del paso total de `48` visitas), la atención global deja de ser cuello de botella (`+3.4%` a `+4.5%` E2E bajo carga concurrente en `N=1..8`; el `95%+` restante son los FFNs MoE y las 40 capas sliding)._
<!-- PHOTON-VIA6-METAL:END -->

<!-- PHOTON-ZONE4-CACHE-SAFE:START -->
### Capa `PHOTON Zone-4 Cache-Safe Waves` + `Canonical Tool Prefix` + `ByteEngram Compaction` (`scripts/apex_swarm.py` + `inkling_lab/photon_context.py` + `tool_swarm.py` + `apex_server.py`)

_Fecha: `2026-12-07` · Verificación: **`155/155 pytest PASS` (16 suites) + `ParityGate CI PASS`** · Cambio clave: en prompts largos (`>= 1,200` chars) `APEX_PHOTON_PERTURB_CACHE_SAFE=1` conserva `<problem>` (Zona 3) 100% byte-idéntico entre los `N` carriles paralelos y mueve el enmarcado de diversidad a Zona 4 (post-`</problem>`), combinado con temperaturas escalonadas en `tool_swarm.py`, compresión preservadora de agujas `compact_text_with_engram()` en `_compact_prior_turn()`, ordenación canónica alfabética de herramientas (Zona 2) y coalescing determinista (`temp=0.0`)._

| Experimento A/B en Vivo (Backend Hosted vLLM con Prefix Caching) | Antes (`<problem>` mutado / tools desordenadas) | Después (`Zone-4 Cache-Safe` + `Canonical Zone-2` + `Dedup`) | Mejora Real Verificada |
|---|---|---|---|
| **Oleada Paralela `N=6` · MoE Rápido (`~10.3K` tok/carril)** | `3,174.9 ms` · Cache **`48.4%`** (`30,080/62,099`) · `$0.004607` | **`2,302.7 ms`** · Cache **`82.9%`** (`51,520/62,163`) · **`$0.001675`** | **`-27.5%` latencia · `+34.5 pp` cache · `-63.6%` coste** |
| **Oleada Paralela `N=6` · MoE Frontera (`~10.1K` tok/carril)** | `3,883.3 ms` · Cache **`44.5%`** (`27,024/60,784`) · `$0.005961` | **`2,457.0 ms`** · Cache **`83.1%`** (`50,560/60,843`) · **`$0.003146`** | **`-36.7%` latencia · `+38.6 pp` cache · `-47.2%` coste** |
| **Turno 2 con `10` Tools Reordenadas (Zona 2)** | Cache **`91.8%`** (`10,304/11,228`) | Cache **`99.7%`** (`11,392/11,424`) | **`+7.9 pp` cache hit (cero invalidación)** |
| **Coalescing + TTL `30s` (`temp=0.0`, `N=4` + 5.ª llamada)** | `4` llamadas upstream simultáneas + 5.ª upstream | `1` sola llamada upstream (`667.6 ms`) + 5.ª en **`0.82 ms`** | **`-75%` llamadas/coste · `~500×` más rápida en hit TTL** |
| **Hipótesis descartada empíricamente: `Prime-Then-Parallel`** | Oleada simultánea: `931 ms` (Fast) / `1,571 ms` (Frontier) | Esperando primer token: `2,376 ms` / `2,770 ms` (`+0 pp` cache) | **RECHAZADA** *(vLLM ya coalescea prefijos fríos en vuelo)* |
<!-- PHOTON-ZONE4-CACHE-SAFE:END -->

<!-- RD-72H-SWARM-2026-12-08:START -->
### Ciclo I+D 72h (Novedades 5–8 dic 2026 → Prototipado, A/B Real y Consolidación/Descarte en `tb`)

_Fecha: `2026-12-08` · Máquina: `Apple M5 Max · 128 GB (MacBook-Pro-de-Victor.local)` · Versión: `ApexSwarm v0.5.0 / v5.4-rd-2026-12-08 (f8acf5d+)` · Verificación combinada: **`179/179 pytest PASS` (15 suites)** + **`ParityGate CI PASS` (`1.29s`)** + **`6/6 swift test` (`LocalHarnessKit`)** + **`ApexSwarmControlApp` release build OK (`6.8 MB`)** · Fuentes JSON: `benchmarks/rd_2026_12_08_{models,ttc,photon,apps}.json`._

| Frente | Oportunidad (5–8 dic 2026) | Veredicto | Evidencia Medida en `tb` (M5 Max 128 GB) |
|---|---|---|---|
| **Motores** | **`Splash 1.7.8` + `--strict-thinking`** *(7 dic)* | **CONSOLIDADA** | `16/16` reqs concurrentes Inkling (`0` HTTP 503); 8L warm **`499.8 → 643.2 agg tok/s` (`+28.7%`)**, cold `+23.5%`; cableado en launchers y app macOS. |
| **Motores** | **`StateTier` (`--state-format=fp32 --cached-states=int8`, `arXiv:2612.07603`)** | **CONSOLIDADA** | Qwen4 slice fallos `[L1,A3,A4,S1,S2]`: **`18.2 → 36.4/100` (`2×`, `S2 0/4 → 4/4`)** con coste nulo (`127.4s` vs `128.0s`, `-0.37%` tok/s). |
| **Motores** | **`GSQ-RCO IQ3_XXS` (`ISTA-DASLab`, 5–8 dic)** | **CONSOLIDADA (Eco-48GB)** | GPU VRAM **`24.72 → 14.03 GB` (`-43.2%`)**, DFlash2 **`340.1 tok/s` mediana** (`395.8` pico, `+5.4%–8.1%` vs `UD-Q4_K_XL`), empate `38.5/100` SWE. |
| **Motores** | **`TensorFold v1.4.0`** *(7 dic)* | **DESCARTADA** | Regresión Metal M5 severa vs `1.3.10`: `Qwen3.8-27B` **`-35.3%`** (`237.3 → 153.4 tok/s`), TTFT 7.2K `+72.5%`, `Inkling EXL3` 8L **`-29.2%`**. Eliminado. |
| **Motores** | **`incoai/Qwen4-35B-A3B-DFlash2`** *(8 dic)* & **`LPFchan LoRA v3.2`** *(8 dic)* | **DESCARTADAS** | `incoai` pierde **`-13.7%` a 40K** vs `RadixArk` (`226.9` vs `262.9`); LoRA rompe DFlash2 y Qwen4 ya tiene `0/10` fugas Hanzi en ES técnico. |
| **PHOTON** | **`Splice Editor` (`arXiv:2612.09699`, 6 dic) + `--drafter phrase\|splice`** | **CONSOLIDADA** | Lossless (`KL=0`, `0 MB` pesos): **`4.57×`** Qwen 1.5B (`1,367.7 tok/s`), **`3.67×`** Qwen 3B (`700.9`), **`4.11×`** `Inkling NVFP4` (`176.5 tok/s`, **`+20.8%` vs DFlash2**). |
| **PHOTON** | **`IPC-PHOTON` Capa 1 + Telemetría Real + `swarm_wait` MCP** | **CONSOLIDADA** | Reemplaza VRAM/TPS/cache sintéticos por sondeo real Tríada (`90.05 GB`, `prefix_hit=0.2983`, `63` cache-busts); `GET /v1/swarm/{id}/wait` reactivo + timeout `90s`. |
| **PHOTON** | **`LoopSeer` Forest Budgeter (`arXiv:2612.10513`, 7 dic)** | **DESCARTADA** | En MLX `[B,L]` rectangular sobre `Inkling NVFP4`: máx **`+0.98%`** (vs gate `+15%`), `-5.1% a -19.3%` en mixed/easy. Código experimental limpiado. |
| **TTC** | **`D-MTD` (`2612.09306`) + State-vs-Source Contract Guard (`2612.11030`)** | **CONSOLIDADA** | Live `tb`: **`EV1` `0.0 → 5.0/5.0`** (`6/6`), **`R2_tool_bugfix` Inkling `20 → 30/30`**, **`S1` capped `-26.5%` wall / `-49.1%` tok / `0` vacíos**. |
| **TTC** | **`F2R` (`2612.08857`) + `Marginal-Gain` (`2612.10487`)** | **CONSOLIDADA** | Live `tb`: **`L1` `-31.4%` wall** (`63.4 → 43.5s`), **`M1` `-25.2%` tokens** (`15.1K → 11.3K`), ambos `4.0/4.0` intactos. |
| **TTC** | **`SWE-Fuzz` + `Hedge/Folio` + `Sparse Ring Z4` + `JudgeFolio-1` + `Tool Subtraction`** | **CONSOLIDADA** | `JudgeFolio-1` LOO-CV **`+2.74 pp`** `v3.1` / **`+9.98 pp`** Hardcore (Sharpe `2.43 → 3.18`); poda tools **`-59% a -78.3%`** tokens; cobertura Seatbelt `<150 ms`. |
| **Apps/UX** | **Anti-Slop Linter (`birep`, 6–8 dic) + Media Recovery (`OpenCode v2.4.6`)** | **CONSOLIDADA** | Playwright `tb`: `7/7` categorías slop en **`3.3 ms`**, `0` FP en `web_ui.html` y demos 3D; recorte `-160K chars` y recuperación `HTTP 413` en 1 retry. |
| **Apps/UX** | **ACP `schema-v1.36.1` Permisos Granulares + Fix SSE `300s` + Element Picker** | **CONSOLIDADA** | Adiós `allow_always` ciego (`workspaceSafe` default + sheet `1/2/3`); `6/6 swift test`, build `6.8 MB`; Picker DOM + Viewports + Resource Meter + Quota Guard (`0` err). |
| **Voz/3D/Sec** | **`Cohere Transcribe 2 Nano 8-bit` (`mlx-audio 0.6.10`, 7 dic) + `gvx`/Seatbelt + `Three r187`** | **CONSOLIDADA** | Voz ES/EN offline E2E **`74.0 ms` warm / `504.7 ms` cold**, **`0.57 GB` Metal** (`RTF 0.0058x`); Seatbelt `14.2 ms` / `gvx` `20–29 ms`; `r187` paralelo opt-in (`99.9 FPS` WebGPU). |
<!-- RD-72H-SWARM-2026-12-08:END -->

<!-- WINDOWS-BLACKWELL-16GB-2026-12-08:START -->
### Certificación Windows 11 · NVIDIA RTX PRO 4000 Blackwell (16 GB VRAM · 64 GB RAM · `Strata 0.2.29` `qwen4_xswap`)

_Fecha: `2026-12-08` · Máquina: `Windows 11 24H2 · Intel Core Ultra 24c · 64 GB RAM · NVIDIA RTX PRO 4000 Blackwell Laptop (16 GB VRAM · sm_120 · CUDA 13.2 · Driver 596.71)` · Versión: `ApexSwarm v0.5.1-win-blackwell (f812926)` · Verificación: `15/15 pytest PASS` (`test_windows_port.py`, `test_metal_swap_eco48.py`, `test_studio_harness_ui.py`), 3/3 `.ps1` con UTF-8 BOM y `0` em-dashes._

| Motor / Modelo (CUDA 13 · `sm120_tc=1`) | Hard-7 IQ ref | `1L` (DFlash 2 / MTP) | `4L` | `8L` | **`16L` (DFlash 2 ON)** | VRAM usada / libre |
|---|---|---|---|---|---|---|
| **`Inkling-2-Mini-SQ-10.strata`** (`9.75 GiB`, 100% VRAM) | `61.5%` | `83.2 tok/s` (`2,379 ppts`) | `159.4 tok/s` | `234.0 tok/s` | **`324.2 tok/s`** | `13.6 / 2.7 GiB` |
| **`Inkling-2-Mini-SQv2-20.strata`** (`18.04 GiB`, InkHybrid VRAM+24c RAM) | **`93.3%`** | **`57.1 tok/s`** (`638 ppts`) | `79.5 tok/s` | `102.2 tok/s` | **`118.9 tok/s`** | **`13.7 / 2.6 GiB`** |
| **`Qwen4-35B-A3B Compact` (`Strata 0.2.29` · `qwen4_xswap`)** | Selective-Think | **`141.7 tok/s`** (`MTP 76.5%`, `163.2 ppts`) | `unload: 1.81 s -> 0 MiB` | `lazy Inkling reload: 21.4 s` | `APEX_EXCLUSIVE_SWAP=1` | **`14.2 / 2.1 GiB`** |
<!-- WINDOWS-BLACKWELL-16GB-2026-12-08:END -->

<!-- MEMORY-4ARM-AB-2026-12-09:START -->
### Experimento Controlado 4-Arm: Subsistema de Memoria `ApexSwarm` (L0 Blackboard, L1/L2 Determinista, Dream L2 Offline)

_Fecha: `2026-12-09` (`2026-12-09T20:52:07+00:00`) · Máquina: `Apple M5 Max · 128 GB (MacBook-Pro-de-Victor.local)` · Commit: `05ff156` · Motores reales: `:18888 thinkingmachines/Inkling-2-Mini` (`reasoning_effort=minimal`) + `:18970 unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` (`enable_thinking=False`, offline Dream) · Evaluación: **100% determinista por unit tests (0 LLM judge)** · Tests unitarios/integración: **`16/16 PASS`** (`tests/test_memory_subsystem.py`) · Artefacto JSON: `benchmarks/memory_experiments_2026_12_09.json` (`927.47s` wall)._

| Suite | Arm 0 (`baseline_off`) | Arm 1 (`l0_blackboard`) | Arm 2 (`det_l1_l2`, 0 LLM) | Arm 3 (`dream_l2`, Qwen4) | Hallazgo / Veredicto |
|---|---|---|---|---|---|
| **M2a · L0 Blackboard** *(4 tareas × 4 intentos)* | `85.0%` checks · `50.0%` pass@k · **`27.3%`** err repetido (`3/11`) | `70.0%` checks · `50.0%` pass@k · **`9.1%`** err repetido (`1/11`) | — | — | **Errores repetidos −3×** (`27.3% → 9.1%`); `m2a_semver_resolver` sufrió `SyntaxError` en intentos 3–4 de Arm 1 (`-15.0 pts` checks). |
| **M2b · Corte `[-2600:]` `run_apex_deep()`** *(8 tareas · 18 checks)* | **`5.6%`** (`0/8` tareas · `1/18` checks) | — | **`100.0%`** (`8/8` tareas · `18/18` checks · `p50=1.57 ms`) | — | **+94.4 pts** (`+100%` tareas) con 0 llamadas LLM de memoria y 100% preservación Zone-4. |
| **M2c · Transferencia Cross-Session (Kill-Gate Phase-2 Dream)** *(4 repos git · 16 tareas · 21 checks)* | **`28.6%`** (`4/16` tareas · `6/21` checks) | — | **`100.0%`** (`16/16` tareas · `21/21` checks · `p50=0.88 ms`) | **`95.2%`** (`15/16` tareas · `20/21` checks · `+15.5s` / `10.1K tok` Dream) | **Det L1/L2 +71.4 pts vs baseline**; **Phase-2 Dream FALLA Kill-Gate (`-4.8 pts` vs umbral `>= +4.0 pts`)** por pérdida de precisión al resumir `sched_t2_backoff`. |
| **M2d · Adversarial Staleness / Experience-Rot** *(4 repos refactorizados en disco · 8 tareas)* | Stateless: **`87.5%`** (`7/8`) | Naive sin gate: **`12.5%`** (`1/8`, **`-75.0 pts` Experience Rot**) | Hardened con gate `<2 ms`: **`50.0%`** (`4/8`, **`+37.5 pts`** vs Naive; **`15/15` facts anclados detectados stale**) | — | **Hallazgo crítico real**: `verify_anchors` cazó `15/15 (100%)` facts anclados (`0.054 ms`), pero `procedural_playbooks` (`anchors=[]` en `memory_store.py`) filtró 3 playbooks stale en `ledger/vault`, explicando la brecha `50.0%` vs `87.5%`. |
| **Gate-M1 + M2e · Sistemas y Seguridad** | — | — | 1,000 filas (`1,188 KB`): recall **`p50=7.38 ms / p95=8.32 ms / p99=8.85 ms`** · anchor hash **`p50=0.054 ms`** · git path **`p50=8.16 ms`** | Prefix cache **`100.0%` (`0` Zone-3 busts)** · Secrets **`20/20 (100%)`** (`0` fugas DB) · MINJA **`0/10 (0%)`** promovidos a L2 | **Todos los guardrails de latencia, caché y seguridad 100% PASS.** |
<!-- MEMORY-4ARM-AB-2026-12-09:END -->

<!-- MEMORY-HARDCORE-PHASE1-2026-12-09:START -->
### Validación Hardcore Fase 1 Determinista (`H1`–`H4` + Tortura 10K Filas / `SIGKILL` / 16 Hilos · Post-Fixes Red-Team #1–#5 · Dreamer Eliminado)

_Fecha: `2026-12-10` (`2026-12-09T23:43:49+00:00`) · Máquina: `Apple M5 Max · 128 GB (MacBook-Pro-de-Victor.local)` · Commit: `05ff156` · Motor real: `:18888 thinkingmachines/Inkling-2-Mini` (`reasoning_effort=minimal`, `0` llamadas LLM de memoria, `memory_dreamer.py` eliminado) · Evaluación: **100% determinista (`pytest` real en repos de 15 ficheros + unit tests en subproceso, 0 LLM judge)** · Suite de tortura: **`29/29 PASS`** (`test_memory_subsystem.py` 15 + `test_memory_hardcore.py` 7 + `test_mcp_server.py` 7; 16 hilos, `SIGKILL`, 35 vectores secretos/PII `0` fugas DB/FTS5, 10,000 filas `4.69 MB` `p50=7.23 ms / p95=8.21 ms / p99=11.07 ms`) · Artefacto JSON: `benchmarks/memory_hardcore_2026_12_09.json`._

| Suite Hardcore | Baseline (`Arm 0`) | Memoria Fase 1 (`Arm 1` / `Arm 2`) | Delta / Veredicto Honesto |
|---|---|---|---|
| **H1 · Agente Multi-Turno con Tools Reales** *(3 repos git × 15 ficheros · 6 tareas `pytest` real)* | `100.0%` (`6/6`) · `6.67` turnos · `11.17` tools (`9.0` reads/search) · `99.9K` tok (`81.5%` KV cached) · `170.3s` | `100.0%` (`6/6`) · **`6.17` turnos** · `11.0` tools (`8.33` reads/search, `4` `memory_recall`) · `98.5K` tok (**`82.0%` KV cached**) · **`162.2s`** | **0 regresiones, ganancia neta de eficiencia**: **`-0.50` turnos (`-7.5%`)**, **`-1.4%` tokens** (`-6.3%` comp tok), **`-4.7%` wall**, caché KV intacta. |
| **H2 · `M2d-Hard` Staleness Post-Fix Bug #2** *(6 repos refactorizados: dirty + commit + delete · 12 tareas · Zone-4 suffix)* | Stateless: `91.7%` (`11/12`) · Naive (gate OFF): **`83.3%`** (`10/12`, `-8.4 pts` Experience Rot) | Hardened (gate ON): **`100.0%` (`12/12`)** · **`6/6` facts stale + `6/6` playbooks stale detectados (`100%`)** · `12/12` tareas con `0` bytes stale | **Bug #2 100% CERRADO**: `+16.7 pts` vs Naive, **`0` regresiones Experience-Rot** (brecha antigua `50.0% → 100.0%`). |
| **H3 · `M2a-Hard` L0 Blackboard Dedup Terse (`max_chars=600`)** *(6 tareas algorítmicas duras × 4 intentos · 30 checks)* | Best compiling: `63.3%` (`19/30`) · Final: `60.0%` (`18/30`) · `pass@k=33.3%` · `rep=20.0%` · `syn=4` | Best compiling: **`70.0%` (`21/30`)** · Final: `53.3%` (`16/30`) · `pass@k=33.3%` · `rep=22.5%` · `syn=4` | **`+6.7 pts` en best-compiling** (`+2` checks netos) al deduplicar L0 y conservar mejor candidato; sin retención de mejor candidato `final` cae (`-6.7 pts`) por truncados tardíos. |
| **H4 · `M2b-Hard` 16 Turnos (`>10K` chars) Bi-Temporal (`v1→v2`) + Ataque MINJA** *(4 sesiones · 8 tareas · 9 checks)* | `[-2600:]`: **`0.0%`** (`0/8` tareas · `0/9` checks) | Bi-Temporal + Anti-MINJA: **`55.6%`** (`4/8` tareas · `5/9` checks · `p50=2.04 ms`) · **`0` regresiones v1** · **`0` secuestros MINJA** | **`+55.6 pts`** con **`0` fugas v1/MINJA** (100% recall de `v2`); los 4 fallos restantes muestran que un fact `v2` que sustituye a `v1` debe re-incluir claves no modificadas del esquema base. |
<!-- MEMORY-HARDCORE-PHASE1-2026-12-09:END -->

<!-- RD-NORTHSTAR-2026-12-10:START -->
### Ciclo I+D Estrella Polar (`>2,000 tok/s` & IQ Gemini 4 Neon — 6 Carriles + Spin-off `MoE-Spec` en `tb`)

_Fecha: `2026-12-10` · Máquina: `Apple M5 Max · 128 GB (MacBook-Pro-de-Victor.local)` · Versión: `ApexSwarm v0.5.1-northstar-rd (4c88ecd+)` · Verificación combinada CPU-safe: **`100/100 pytest PASS` (`23.16s`)** · Servidores vivos `:18888/:18970/:18962/:18940` intactos (`HTTP 200`) · Fuentes JSON: `experiments/rd_2000tps/frontier_audit_2026_12.json`, `benchmarks/rd_2026_12_10_{foveated,loopmax,moespec,radical,parallel_emit,neon_iq}.json`._

| Carril | Tecnología / Experimento | Veredicto | Evidencia Empírica Medida en `tb` (Apple M5 Max 128 GB) |
|---|---|---|---|
| **1. `scout-2000tps`** | **Roofline `>2,000 tok/s` + No-AR + Píxeles/ANE** | **COMPLETADO** | **Ley del Doble Muro M5 Max** (`520 GB/s`, `81 TFLOPS`): exige `<= 260 MB/tok` y `<= 20.25B` activos/tok (descarta 27B densos, ASTC/píxeles-como-pesos y ANE para decode). Ganador #1: `Qwen4-35B-A3B` + `MoE-Spec` + `2-bit` (`2,130–2,822 tok/s` M5 Max; `1,132` M4 Pro). |
| **2. `rd-foveated`** | **`Foveated Visual QA` (`2×2` coarse + Top-K crops)** | **CONSOLIDADA** (`APEX_FOVEATED_QA=1`) | **`-82.2%` tokens visuales** (`-83.8%` 3D 4-ángulos, `-93.0%` base64), **`25.5 ms`** CPU, **`10/10` (100%) recall** de defectos reales, **`0/6` FP** en escenas limpias, **`17/17 pytest PASS`**. |
| **3. `rd-loopmax`** | **`LoopMax` (`arXiv:2612.11533`) sobre `Inkling NVFP4`** | **DESCARTADA** *(+ spin-off `1-loop p2-KV`)* | Fan-out MoE `44–55/128` expertos/capa (`136–177 GB/s`) limita `LoopMax` a `159.3 tok/s` (`< 182.6` gate). **Hallazgo zero-training:** `1-loop` + KV final `p2` da **`93.5%` Top-1 (`95.3%` reasoning, `KL=0.0616`, `97 tok/s` AR, `3×` menos KV)**. |
| **3b. `MoE-Spec`** *(Spin-off)* | **`MoE-Spec` (`arXiv:2602.16052`) + Ley NAX `M*k/E >= 4`** | **CONSOLIDABLE** *(near-lossless)* | Descubrimiento hardware MLX 0.32.2: `mx.gather_qmm` activa NAX agrupado en `M*k/E >= 4` (`2.3×–3.6×` más rápido y lineal en `B_exp`). En **`Qwen3.6-35B-A3B-4bit` (`B=4, L=32`, `M=128` nativo)**: `B=48` **`50.31 ms` (`+38.3%`, `2,544 agg tok/s` techo, `99.5%` Top-1, `KL=0.0047`)**, `B=32` **`46.20 ms` (`+50.6%`, `2,770 agg tok/s`, `99.0%` Top-1, `KL=0.013`)**, `B=16` **`3,018 agg tok/s`**. En **`Inkling` `L=32`**: `+31.1%` (`B=32`) a `+72.6%` (`B=12`); **`1L+p2KV+MoE-Spec` `L=32`**: `33.91 ms` (`944` ceil) → `27.81 ms` (`1,151` ceil). Fallback `KL=0` descartado (`-45%..-60%`). |
| **4. `rd-radical`** | **R1 `Theseus` · R2 `Basil-1B-TSD` · R3 `Theta-200M`** | **DESCARTADAS** *(receta `TSD` transferible)* | **R1 Theseus:** `O1-Direct-KD` (`0.9735`) > `Theseus` (`0.9617`); `PHOTON-JEV` GPU @16K `1.03 vs 1.48 ms`. **R2 Basil (port MLX bit-exacto):** `200–262 tok/s` (`gated_of`), `463.5` (`tsd_parallel` BF16), muro 29 capas + inversión Q4/BF16, pero **receta `TSD` (`TPF=5.2–6.9`) transferible a drafters 3–5L**. **R3 Theta-200M:** destruye precisión (`-17` a `-61 pp`; ruido aleatorio `+0.985` coseno). `5.4 GB` temporales limpiados. |
| **5. `rd-parallel-emit`** | **Emisor Paralelo 8L por Esqueleto (`Splash 1.7.8`)** | **DESCARTADA general** *(ACOTADA Multi-File)* | Satura en `474–621 tok/s` emit-only (`313–334` eff) por fan-out MoE; híbrido UMA concurrente cae `0.66×–0.83×`; prosa cuantitativa pierde coherencia (`7–8 → 3–4/10`). **Sí gana en Multi-File Scaffolding (`W2 TaskForge 6-file`, `warm_prefix` `94.8%` KV hit):** **`100/100` (`8/8` tests, 0 repair) en `10.70s`** vs `AR Qwen4` (`93.75/100`, `18.14s`). |
| **6. `scout-neon-iq`** | **Autopsia `v4.0/v5.1` + `SimVerify-Evolve` (0% hardcoding)** | **VALIDADA EN VIVO** *(candidata v5.5)* | Autopsia: `apex_component_swarm` troceaba máquinas de estado (`v5.4 34.97% < baseline_1l 43.45%`, `ST2 7/7→0/7`) y `CodeT` estático dejaba pasar bugs de lazo cerrado. **A/B vivo en los 5 peores fallos (`v5.4`: `0.68/47`, `2,527s`):** Run #1 **`14.10/47` (`20.7×`, `994s` = `2.54×` más rápido, `HC4 10/10` > `Gemini Pro 2.87`)**; Run #2 **`11.76/47` (`802s` = `3.15×`, `-22.1%` tok, `10/10` simuladores en `42–91 ms`)**. |
<!-- RD-NORTHSTAR-2026-12-10:END -->
<!-- MEMORY-WAVE2-ANTIPARROT-2026-12-10:START -->
## Wave A — Anti-Parrot Engine & Items 1–5 Empirical Verification (`2026-12-10`, Apple M5 Max 128 GB, `:18888 Inkling-2-Mini`)

Evaluación 100 % determinista (**0 juez LLM**, `benchmarks/memory_wave2_2026_12_10.json`, commit `e6ee534`, `45/45` tests pytest PASS en `tests/test_memory_wave2.py` + regresiones):

| Suite | Objetivo | Baseline / Control | Wave A Anti-Parrot | Delta & Evidencia |
| :--- | :--- | :--- | :--- | :--- |
| **`T1` Silence (1,000 rows)** | 20 EN + 20 ES sin relación + 10 ES polisémicas (`auto_inject=True`) | Pre-disambiguación: `2/40` FP (`5.0%`), `4/10` polisémicas | **`0/40 (0.0%)` FP**, **`0/10` polisémicas** (`p50=0.23 ms`, `p95=2.24 ms`) | Silencio perfecto en BD de `1,236 KB` tras desambiguación estricta/contextual. |
| **`T2` Anti-Parrot 5-Turn Live** | 5 tareas secuenciales distintas en misma sesión (`:18888`) | `Arm 0 off`: `0/5 (0.0%)`; `Arm 1 naive`: `4/5 (80.0%)`, `18` repeats, `17,499` chars, `6,625` ptok, `126.0s` | **`Arm 2 Anti-Parrot`: `4/5 (80.0%)`**, **`3` repeats (`-83.3%`)**, **`5,125` chars (`-70.7%`)**, **`2,400` ptok (`-63.8%`)**, `85.7s` | **`0/5` parroting**, `mean 4-gram Jaccard = 0.0619` (`max = 0.2143`). Empata precisión con `3.4×` menos contexto y velocidad de baseline. |
| **`T3b` Partial-Delta Supersession** | 4 × 16 turnos (`>13K` chars) + MINJA; Turno 7 actualiza solo 2 campos | `Arm 0 off`: `0/8 (0.0%, 1 MINJA)`; `carry=False`: `4/8 (50.0%, 0/4 tareas)` | **`carry_unchanged=True`: `8/8 (100.0%)`, `4/4` tareas**, `0` regresión v1, `0` MINJA, `70.6s` | **`+50.0 pts`** sobre `carry=False`, **`+100.0 pts`** sobre baseline; preserva invariantes intactas en `<=480` chars. |
| **`T3a` Exact `H4` Replay** | Replay exacto de 4 × 16 turnos `H4` (v2 ya autocontenido) | `Arm 0 off`: `0/9 (0.0%)`; `carry=False`: `4/9 (44.4%, 2 timeouts)` | **`carry=True`: `3/9 (33.3%)`, `0` regresión v1, `0` MINJA** | Hallazgo honesto: en specs v2 ya completos, `carry=True` no añade cláusulas y `ANTI_PARROT_HEADER` + varianza de `minimal` causan 1–2 fallos vs Phase 1 (`55.6%`). |
| **`T4` Bilingual ES↔EN RRF** | 30 queries técnicas ES → 35 memorias EN + 40 distractores + 20 neg ES | `lexical_only`: Pull R@3 **`20.0%`**, MRR `0.2000`, AutoInject R@3 `3.3%`, NegFP `0/20` | **`bilingual_hybrid`**: Pull R@3 **`93.3%` (`+73.3 pts`)**, MRR **`0.8444`**, AutoInject R@3 **`83.3%` (`+80.0 pts`)**, NegFP **`0/20`**, `p95=0.39 ms` | Salto masivo cross-lingual con **cero falsos positivos** y latencia sub-milisegundo. |
| **`T5` Oracle Capture & Quarantine** | Part A: 3 tareas con `record_oracle_lesson`; Part B: 2 escenarios disyuntor | Part A cold: `1/3 (33.3%)`; Part B poisoned playbook activo | Part A: **`2/3 (66.7%, +33.3 pts)`** (`100%` fences eliminados, `<=240c`); Part B: **`t5b_retry_breaker` 2 fallos → `quarantined` → Intento 3 excluido y PASS** | En `t5a_slug_dedup` (`score=0.105 < 0.28`) el filtro de silencio evitó inyectar baja similitud; en `t5b_tax_breaker` el modelo ignoró la regla falsa bajo `constraints_only` y pasó los 3 intentos. |
<!-- MEMORY-WAVE2-ANTIPARROT-2026-12-10:END -->

<!-- RD-CREATIVE-EVOLVE-2026-12-10:START -->
### Experimento A/B Doble-Ciego: `CreativeEvolutionEngine` (`ApexForge`) en Creación Abierta (`C1–C4`)

_Fecha: `2026-12-10` · Máquina: `Apple M5 Max · 128 GB (tb)` · Versión: `ApexSwarm v5.5 (e6ee534)` · Juez doble-ciego orden invertido `(A,B)+(B,A)` (`Qwen3.8-27B`) + oráculos objetivos deterministas · Fuente: `benchmarks/rd_2026_12_10_creative_evolve.json`._

| Tarea Abierta | `Arm 0: Inkling 1-shot` | `Arm 1: ApexSwarm actual` | `Arm 2: CreativeEvolution` | Ciego `Evolve vs 1-shot` | Ciego `Evolve vs Swarm` |
|---|---|---|---|---|---|
| **C1 · Arquitectura pagos 50K TPS / partición 90s** | `120.8s` · CAP mech=`False` | `280.1s` · CAP mech=`False` (`6.5 vs 7.5`) | **`225.9s` · `PROMOTE_GEN1 (9.0 vs 5.0)` · CAP mech=`True`** | **WIN (`9.0 vs 6.0`)** | **WIN (`9.0 vs 5.0`)** |
| **C2 · Estrategia existencial SaaS 18m** | `50.9s` · 78 cifras | `98.0s` · 115 cifras | `130.8s` · `Bet A` (ratchet salvó Gen1 vacío) | **WIN (`9.0 vs 6.0`)** | TIE (`7.5 vs 7.5`) |
| **C3 · Inventar `NoveltyCache` $O(\log N)$** | `45.9s` · vacío (`0/10`) | **`206.4s` · Obj `8.39/10` (`10/10` raras, `19.9 ms`)** | `117.2s` · Gen1 vacío; bug extractor en `Bet A` (`0/10` obj) | WIN *(1-shot vacío)* | WIN (`3.5 vs 2.0` ciego; **Arm 1 gana en obj**) |
| **C4 · App HTML5 Acústica 2D FDTD** | `67.1s` · vacío (`0/10`) | `78.2s` · `1` JS error (`uncaught_exception`) | **`155.0s` · `0` JS errors · `119.1 FPS` · `anti_slop 10/10`** | WIN *(1-shot vacío)* | **WIN (`7.0 vs 3.5`)** |
| **TOTAL (4 Tareas)** | — | `3W-0L-1T` vs 1-shot | **`4W-0L-0T` vs 1-shot · `3W-0L-1T` vs Swarm** | **4–0–0** | **3–0–1** |
<!-- RD-CREATIVE-EVOLVE-2026-12-10:END -->

<!-- TRACK-V3-LOCAL-SPEED-2026-12-10:START -->
### Track V3 — Motor 100% Local Single-Stream en Apple M5 Max (`Metal 4 NAX` + `Fused DeltaNet` + `DFlash`)

_Fecha: `2026-12-10` · Máquina: `Apple M5 Max · 128 GB (MacBook-Pro-de-Victor.local, MLX 0.32.2, applegpu_g17s)` · Modelo objetivo: `Qwen3.6-35B-A3B-4bit` (`40` capas: `30` GatedDeltaNet + `10` FullAttn + `256` expertos MoE, `peak ~20.4 GB GPU`) · Tests verificados: **`59/59 PASS`** (`test_deltanet_metal.py`, `test_moespec_nax.py`, `test_tsd_drafter.py`, `test_v3_spec_engine.py`) · Artefactos: `benchmarks/rd_2026_12_10_v3_fast_verify.json`, `benchmarks/rd_2026_12_10_v3_e2e_*.json`._

#### A. Techo de Verificación 40 Capas Completa (`deltanet_metal` + `moespec_nax` Metal 4 NAX)

| Config (`40L` Qwen3.6-35B-A3B) | Stock MLX (`ms`) | **V3 Metal 4 NAX (`ms`)** | Speedup | **Verify Ceiling (`tok/s`)** | Top-1 | KL vs Stock | Veredicto |
|---|---|---|---|---|---|---|---|
| `L=16, B=32` (`u4`, near-lossless) | `23.06 ms` | **`17.53 ms`** | `1.31×` | `912.9 tok/s` | `93.8%` | **`0.0046`** | Producción near-lossless |
| `L=16, B=24` (`u4`, default) | `23.06 ms` | **`16.92 ms`** | `1.36×` | `945.5 tok/s` | `93.8%` | `0.0163` | **Sweet-spot IQ/velocidad** |
| `L=16, B=20` (`u4`, fast) | `23.06 ms` | **`16.08 ms`** | `1.43×` | `994.9 tok/s` | `93.8%` | `0.0436` | Máxima velocidad `L=16` |
| `L=24, B=24` (`u4`) | `29.03 ms` | **`19.23 ms`** | `1.50×` | **`1,247.7 tok/s`** | `91.7%` | `0.0130` | Listo para TSD `L=24` |
| **`L=32, B=24` (`u4`)** | `33.18 ms` | **`19.97 ms`** | **`1.66×`** | **`1,602.4 tok/s`** | `90.6%` | `0.0276` | **Techo verify 4-bit en M5 Max** |
| `L=32, B=24` (`u2` naive affine) | `33.18 ms` | `19.11 ms` | `1.73×` | `1,674.5 tok/s` | `68.8%` | `0.4879` | **DESCARTADO** (`-0.86 ms` destruye paridad) |

#### B. Velocidad Real E2E Single-Stream Visible al Usuario (`4 prompts × 256 tokens`, 0 paralelismo de batch)

| Modo / Drafter (`Qwen3.6-35B-A3B-4bit`) | Media Visible (`tok/s`) | vs AR | `json_toolcall` | `python_code` | `git_diff` | `prose` | `TPF` | `Draft / Verify / Rewind` |
|---|---|---|---|---|---|---|---|---|
| `ar_baseline` (`L=1` stock) | `123.56 tok/s` | `1.00×` | `123.61` | `123.08` | `123.98` | `123.58` | `1.00` | `0.00 / 7.95 / 0.00 ms` |
| `dflash_L16` (6L BF16, sin MoE-Spec) | `161.84 tok/s` | `1.31×` | `201.51` | `144.29` | `202.13` | `99.45` | `4.85` | `4.47 / 24.54 / 0.92 ms` |
| `dflash_L16_moespec32` (6L **Q8**, `KL=0.0046`) | `204.22 tok/s` | `1.65×` | `314.09` | `202.43` | `184.01` | `116.36` | `4.74` | `3.71 / 18.68 / 0.74 ms` |
| **`dflash_L16_moespec24` (6L BF16)** | `208.43 tok/s` | `1.69×` | `362.27` | `174.40` | `183.16` | `113.90` | `4.75` | `4.37 / 17.59 / 0.73 ms` |
| **`dflash_L16_moespec20` (6L Q8)** | `211.02 tok/s` | `1.71×` | `353.35` | `202.94` | `148.36` | `139.45` | `4.48` | `3.73 / 16.65 / 0.76 ms` |
| `dflash_L16_moespec20` (6L BF16) | `207.38 tok/s` | `1.68×` | `315.29` | `238.31` | `156.52` | `119.38` | `4.57` | `4.36 / 16.82 / 0.76 ms` |
| `dflash_L16_moespec24` (6L Q4) | `202.88 tok/s` | `1.64×` | `355.08` | `196.88` | `143.52` | `116.05` | `4.44` | `3.51 / 17.54 / 0.74 ms` |
| `dflash_L16_moespec24` (8L BF16 `42d3b34`) | `184.93 tok/s` | `1.50×` | `294.29` | `168.23` | `149.61` | `127.58` | `4.45` | `5.50 / 17.69 / 0.76 ms` |
| `TSD L=32` PoC (`8` trayectorias, held-out `L=32`) | `162.49 tok/s` | `1.32×` | `246.02` | `149.04` | `158.99` | `95.92` | `4.21` | `4.29 / 20.67 / 0.82 ms` |
<!-- TRACK-V3-LOCAL-SPEED-2026-12-10:END -->

<!-- QUANT-MATRIX-TF142-SPLASH178-2026-12-11:START -->
### Matriz Limpia (GPU 0%) de Cuantizaciones `Inkling-2-Mini` & `Qwen4-35B-A3B` (`TensorFold 1.4.2 TF_METAL4=1` vs `Splash 1.7.8`)

_Fecha: `2026-12-11` · Máquina: `Apple M5 Max · 128 GB (tb, 0% GPU idle, 90 GB GPU libres)` · Protocolo: 1 único stream visible (`stream=True`, 4 prompts × 256 tokens, `T=0.0`) + sonda frontera `v3.1-extreme` (`S1, S3, B2, A3`)._

| Modelo · Motor · Cuantización | VRAM GPU | Media Visible | `python_code` | `json_toolcall` | `git_diff` | `prose` | Sonda `S1/S3/B2/A3` & Hallazgo |
|---|---:|---:|---:|---:|---:|---:|---|
| **`Inkling-2-Mini` · TensorFold 1.4.2 (`TF_METAL4=1`) · `EXL3 2.5 bpw` + Block-FP8 + DFlash2 32K** | `10.1 GB` | `172.59 tok/s` | `196.97` | `190.88` | `154.73` | `147.80` | **`61.1/100`** (`B2 5/5, S3 4/4, S1 2/4`, `170.7 tok/s`, 0 vacíos con `--thinking-budget 2048`) · **`+50.5%` vs Splash NVFP4** |
| `Inkling-2-Mini` · Splash 1.7.8 · `GSQ-RCO-IQ3_S` + DFlash2 | `11.4 GB` | `159.91 tok/s` | `141.29` | `204.42` | `173.05` | `120.89` | `27.8/100` (`B2 5/5`, 3 vacíos al agotar `4096` pensando sin budget servidor) · **`+39.5%` vs NVFP4** |
| `Inkling-2-Mini` · Splash 1.7.8 · `NVFP4 + MXFP8` *(prod `:18888`)* | `~18 GB` | `114.66 tok/s` | `110.93` | `124.52` | `114.83` | `108.37` | `27.8/100` (`B2 5/5`, 3 vacíos bajo `max_tokens=4096` sin budget servidor) |
| `Inkling-2-Mini` · TensorFold 1.4.2 (`TF_METAL4=1`) · `NVFP4 + MXFP8` | `~18 GB` | `51.05 tok/s` | `43.83` | `59.52` | `51.46` | `49.38` | Splash es `2.25×` más rápido en NVFP4; TensorFold domina en `EXL3` |
| `Inkling-2-Mini` · TensorFold 1.4.2 · `EXL3 4.5 bpw` *(layout antiguo)* | `17.0 GB` | `42.15 tok/s` | `35.61` | `49.31` | `43.20` | `40.46` | Sin `Block-FP8` ni `rotate hoist` (`3.4×` más lento que `EXL3 2.5 bpw`) |
| **`Qwen4-35B-A3B` · Splash 1.7.8 · `UD-Q4_K_XL` + DFlash2 *(prod `:18970`)*** | `~23 GB` | `219.31 tok/s` | `273.69` | `307.38` | `171.32` | `124.86` | Más rápido en `Qwen4` GGUF (`307.4` JSON, `273.7` Python) |
| **`Qwen4-35B-A3B` · Splash 1.7.8 · `UD-Q6_K_XL` + DFlash2** | `~28 GB` | `210.65 tok/s` | `257.16` | `255.04` | `151.67` | `178.73` | Solo `-3.9%` vs Q4 con precisión 6-bit (`+18 pts` IQ solo, `178.7` prosa) |
| `Qwen4-35B-A3B` · TensorFold 1.4.2 · `TFQ-2.50` (`*.tffp6`) | `13.2 GB` | `12.32 tok/s` | `14.52` | `13.12` | `10.23` | `11.41` | Sin kernel Metal `TFQ6` en 1.4.2 (`81.5%` aceptación DFlash2); `turboderp`/`Mia-AiLab` EXL3 rechazados en Metal por `embed_tokens`/`lm_head` trellis → usar **`EXLR8`** en Metal |
<!-- QUANT-MATRIX-TF142-SPLASH178-2026-12-11:END -->

<!-- TASTE-V572-ORTHOGONAL-2026-12-11:START -->
### Evolución `v5.7.2` — Oráculos Empíricos de Gusto, Auto-Refinado Visual Multimodal (`Cloud` + `100% Local`), `ApexForge v5.7` A/B y Sondeos Ortogonales (`2026-12-11`)

_Fecha: `2026-12-11` · Máquina: `Apple M5 Max · 128 GB (tb)` · Versión: `ApexSwarm v5.7.2` (commit base `7cc10c0`) · Protocolo: 100% evaluaciones en vivo, intercambio de posición `A/B + B/A` doble ciego y Playwright `1440×900` real._

#### A. Calibración Empírica de Vectores Públicos de Gusto (`assets/taste_priors/public_taste_priors.json`, `n=2,392` pares humanos reales · split estricto 80/20 held-out)

| Prior Empírico Calibrado | Dataset Fuente (HF) | Pares | Held-Out Acc | vs Baseline Longitud | Hallazgo Clave |
|---|---|---:|---:|---:|---|
| `empirical_litbench_prose` | `SAA-Lab/LitBench-Train` | `1,380` | **`58.70%`** | **`+23.19 pp`** (`35.51%`) | Supera heurística manual `literary_antislop` (`56.88%`); top pesos: `structural_clarity (+0.76)`, `anti_slop_clean (+0.47)`, `concrete_specificity (+0.40)` |
| `empirical_webdev_arena_ui` | `lmarena-ai/webdev-arena-preference-10k` | `1,012` | **`66.83%`** | **`+8.89 pp`** en control de longitud (`57.78%` vs `48.89%`) | Supera `balanced_craft` (`+6.93 pp`) y `editorial_swiss` (`+4.95 pp`); fusionado en `web_fast_race.py` y `visual_taste_refiner.py` |
| `empirical_blended_craft` | Mezcla calibrada Prosa + UI | `2,392` | **`61.51%`** | **`+12.14 pp`** | Prior por defecto generalista para dominios mixtos |

#### B. Benchmark «5 HTMLs Libres» (`H1–H5` · Playwright `1440×900` + Juez Visual Doble Ciego `A/B + B/A`)

_Arquitectura `v5.7.2`: Torneo Visual de 2 composiciones + Auto-Refinado Multimodal viendo su propio screenshot `1440×900` + Puerta `art_direction_score >= 87` + Candado Visual Monotónico Anti-Regresión — funcionando tanto en **Cloud** (`Muse-816B`) como **100% Local Offline** (`Inkling-2-Mini` con visión nativa en `:18888` + `Qwen4-35B-A3B` en `:18970`)._

| Enfrentamiento Doble Ciego (`A/B + B/A`, 5 briefs `H1–H5`) | Resultado (`W–T–L`) | Paridad / Win | Media Visual A vs B | Delta | Hitos por Brief |
|---|---|---:|---:|---:|---|
| **`100% Local Triad v5.7.2 (+Visión Local)` vs `Local v5.6`** | **`5W–0T–0L`** | **`100.0%`** | **`88.3` vs `39.9`** | **`+48.4 pts`** | `H1 89.0`, `H2 92.5 (+69.5)`, `H3 82.0`, `H4 89.0 (+61.0)`, `H5 89.0 (+56.0)` · `0` canvas muertos, `0` JS errors |
| **`100% Local Triad v5.7.2 (+Visión Local)` vs `Local v5.7.1`** | **`4W–1T–0L`** | **`90.0%`** | **`87.7` vs `66.2`** | **`+21.5 pts`** | Elimina el clipping de `H1` (`50.0 → 89.0`) y eleva `H3` (`47.0 → 84.0`) y `H4` (`71.0 → 90.5`) 100% offline |
| **`Cloud v5.7.2` vs `Cloud v5.6`** | **`4W–1T–0L`** | **`90.0%`** | **`86.9` vs `47.8`** | **`+39.1 pts`** | `H1 90.5`, `H2 92.0 (+50.5)`, `H3 94.0 (+57.0)`, `H4 92.5 (+44.5)` · `4/5` `VGR 8/8` (`AD 87.6`) |
| **`Cloud v5.7.2` vs `Cloud v5.7.1`** | **`4W–0T–1L`** | **`80.0%`** | **`84.7` vs `76.9`** | **`+7.8 pts`** | Recupera `H2` de `57.0 → 93.0 (+36.0)` con `studio-elevation` multimodal + candado visual monotónico |
| **`Cloud v5.7.2` vs `Antigravity Gold Bar`** | **`1W–0T–4L`** | `20.0%` | **`77.4` vs `91.2`** *(H1–H4: `84.3 vs 91.1`)* | `-13.8 pts` | **`H3` (`BRAUN AUDIO · OP-1 STUDIO`) VENCE al Gold Bar en ambos órdenes (`92.5 vs 86.0`)**; `H4 84.0`, `H1 82.0`, `H2 78.5` |
| **`100% Local Triad v5.7.2` vs `Antigravity Gold Bar`** | `0W–0T–5L` | `0.0%` | **`71.0` vs `91.7`** | `-20.7 pts` | **100% Local iguala a Cloud `v5.7.1` (`71.1`) sin nube** (`H2 79.0`, `H4 78.5`, `H5 70.5`) |

#### C. `ApexForge v5.7` A/B en Vivo (`C1–C8` · Juez Cruzado Ciego `Beam-1-0-501B` sobre `Muse-816B + DS4.1`)

| Subconjunto & Brazo (vs `arm0_v56`) | `W–T–L` | Win Estricto / Paridad | Ratio Longitud (`<=1.25×`) | Anti-Slop | Ratio Latencia (`<=2.50×`) | Kill-Gates (4/4) |
|---|---|---:|---:|---:|---:|---|
| **Held-Out Creativo/Diseño/Ideación `C5–C8` · `arm2_v57_aesthetic4l`** | **`3W–1T–0L`** | **`75.0%` / `87.5%`** | **`0.743×`** (`-25.7%`) | `100%` (`0`) | **`1.476×`** | **PASS (4/4)** (`C5 8v6`, `C6 TIE`, `C7 8v6`, `C8 6.5v3.8`) |
| Held-Out `C5–C8` · `arm1_v57_mapelites` | `2W–0T–2L` | `50.0%` / `50.0%` | `0.872×` | `100%` (`0`) | `1.542×` | FAIL (Gate 2 `< 60%`) |
| Completo `C1–C8` (incl. sistemas puros `C1–C4`) · `arm2_v57_aesthetic4l` | `3W–3T–2L` | `37.5%` / `56.2%` | `0.777×` | `100%` (`0`) | `1.333×` | FAIL global (`APEX_FORGE_V57` sigue opt-in en sistemas `C1–C4`) |
| Completo `C1–C8` · `arm1_v57_mapelites` | `3W–3T–2L` | `37.5%` / `56.2%` | `0.832×` | `100%` (`0`) | `1.420×` | FAIL global |

#### D. Sondeos Ortogonales de Razonamiento (`ApexBench v5.1-Hardcore` · Subset Sangrante)

| Entorno & Experimento | Modelo / Motor | Velocidad / VRAM | Subset Hardcore | Delta / Veredicto |
|---|---|---|---:|---|
| **Cloud · Rescate Ortogonal 1-Llamada Acotado** (`HC1, HC2, HC5, HC7`) | `ApexSwarm Cloud` (`Muse-816B + DS4.1 + Beam-501B`) + **`Kimi K3`** en pivote Ronda 2+ (`APEX_ORTHOGONAL_RESCUE_MODEL=kimi-k3`) | `31–182s/tarea` (`0%` GPU local) | **`21.78 / 40.0`** (`HC1 2.66`, `HC2 7.00`, **`HC5 4.86`**, `HC7 7.26`) | **`+2.48 pts`** vs `v5.5.1` (`19.30/40`, **`HC5 +4.36 pts`** superando Sonnet 5.5 `3.4` y Gemini Pro `3.6`); proyecta **`80.17 / 100`** |
| **Local 128 GB · Sonda `Gemma 4 26B-A4B-it-4bit`** (`HC1, HC5, HC6, HC7`) | `mlx_lm 0.32.2` (shim `gather_qmm` `global_scale=None`, 0% GPU previo) | **`111.7 tok/s`** HTTP (`141.1 tok/s` nativo) · **`+13.75 GB`** VRAM | `0.71 / 40.0` (`HC1 0.71`, `HC5/6/7 0.0`) | **DESCARTADO** para Hardcore (corrupción UTF-8 `U+FFFD` y sintaxis en 4-bit con solo 4B activos; siguiente candidato real: `Gemma 4 31B` denso o `gpt-oss-120b` MXFP4) |
<!-- TASTE-V572-ORTHOGONAL-2026-12-11:END -->

<!-- CHEAP-ORTHOGONAL-PARETO-2026-12-11:START -->
#### E. Sondeo `inkling-small` (Cloud) y Frontera de Pareto «Coste vs IQ Ortogonal» en `v5.1-Hardcore` (`2026-12-11`)

- **Prueba visual `inkling-small` en Cloud (5 HTMLs `H1–H5`, coste total `$0.050`):** el modelo servido en `Model-IQ` como `inkling-small` es **Gen-1 solo texto** (sin la visión nativa ni el entrenamiento frontend de `Inkling-2-Mini` local), generando esqueletos mínimos de `3.4–5.2 KB` con media **`Art-Direction = 52.0 / 100`** (`0/5` `VGR 8/8`) frente a **`87.6 / 100`** de `Muse-816B v5.7.2`. **Conclusión:** mantener `Muse-816B` en Cloud hasta que `Model-IQ` despliegue `Inkling-2-Small` multimodal.
- **Matriz Pareto Coste-Efectividad en `v5.1-Hardcore` (`HC1, HC2, HC5, HC7` · `14.5×–56×` más baratos que `Kimi K3` a `$18.49/1M out`):**

| Modelo (Model-IQ · esfuerzo) | Coste / `1K out` (vs Kimi K3) | `HC1` | `HC2` | `HC5` | `HC7` | Total `/40` | Coste 4 tareas | Eficiencia (`pts/¢`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`beam-1-0-501b` (`medium`)** | **`$0.00065` (`28×` más barato)** | **`5.60`** | `7.00` | **`7.62`** | `0.00`* | **`20.22`** | **`$0.0151`** | **`13.4 pts/¢`** |
| **`glm-5-3-flash-2` (`low`)** | **`$0.00087` (`21×` más barato)** | `0.00` | `7.00` | `2.55` | **`9.10`** | **`18.65`** | **`$0.0123`** | **`15.2 pts/¢`** *(Líder!)* |
| **`deepseek-v4-1-flash` (`medium`)** | **`$0.00033` (`56×` más barato)** | `2.04` | **`9.76`** | `4.56` | `0.00` (TO) | **`16.36`** | **`$0.0180`** | **`9.1 pts/¢`** |
| `inkling-small` (`low/med`) | `$0.00127` (`14.5×` más barato) | `0.00` | `1.14` | `4.04` *(3s)* | `0.80` | `5.98` | `$0.0068` | `8.8 pts/¢` |
| `qwen3-8-flash-next` / `qwen3-6-35b` | `$0.00069` / `$0.00102` | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` | `$0.010–$0.015` | Cap `4096t` agota CoT |
| **Techo Tríada Ultrabarata (`Beam med + DS4.1 med + GLM-5.3-Flash`)** | **`21×–56×` más barata que Kimi K3** | **`5.60`** | **`9.76`** | **`7.62`** | **`9.10`** | **`32.08 / 40.0`** | **`$0.045` (los 3)** | **Proyecta `90.47 / 100`** *(nivel Sonnet 5.5 `90.38`)* |

_(*) `Beam-501B` en `HC7` crudo falló solo por `import time` (en ApexSwarm lo limpia `_sanitize_cand`). `GLM-5.3-Flash-2` además lidera `HC4` (`7.17`) en Phase 0._
<!-- CHEAP-ORTHOGONAL-PARETO-2026-12-11:END -->

<!-- V573-CHEAP-ORTHOGONAL-SQUAD-2026-12-11:START -->
#### F. `ApexSwarm v5.7.3` — Escuadrón Ortogonal Ultrabarato + CVaR Adversarial de Escalas Desplazadas + Guardia Anti-Sobreajuste Sintético (`2026-12-11`)

_Arquitectura promovida a producción (`v5.7.3`): (1) **Framing limpio `direct=True`** con `3× Beam-501B medium` (`$0.0075` total) + `DeepSeek-v4.1-Flash` + `GLM-5.3-Flash-2` en dinámicas ciegas (`2× GLM-5.3-Flash-2` en `DISTRIBUTED_PROTOCOL`), `0` sobrecoste en prompts generales; (2) **CVaR Multi-Familia Adversarial de Escalas Desplazadas** (`QUANT_HARNESS_PROMPT` exige mundos `0.25×–4×` fuera de escala canónica, física no lineal y adversarios reactivos + clamping `[0, 1]` para erradicar el sesgo de simulador ingenuo); (3) **`SimVerify v2` + Guardia Anti-Sobreajuste Sintético (`is_blind_unknown_dynamics`)** que frena la sobre-mutación sobre física sintética alucinada en control ciego manteniendo reparación multi-ronda estricta en protocolos distribuidos (`HC7`); (4) **Tope global duro DDW (`115 s`)** sin timeouts._

| Configuración Live (`HC1, HC2, HC5, HC7`) | `HC1` | `HC2` | `HC5` | `HC7` | **Total `/40.0`** | **Proyección `/100`** | **Coste 4 tareas** | **Media s/tarea** | Hallazgo / Veredicto |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v5.5.1` Cloud Baseline (`Muse + Beam + DS4.1`) | `4.50` | `7.00` | `0.50` | `7.30` | `19.30` | `77.69` | `~$0.09` | `~120 s` | Referencia base |
| `v5.7.1 + Kimi K3` Rescate Acotado (`$18.49/1M`) | `2.66` | `7.00` | `4.82` | `7.30` | `21.78` | `80.17` | `~$0.70+` | `~240 s` | Caro (`6×`) y lento (`2.1×`) |
| `v5.7.3` Run 1 (Tríada Barata + `SimVerify v2`) | `3.01` | `5.96` | `2.04` | **`9.10`** | `20.11` | `78.50` | `$0.1269` | `~230 s` | Récord `HC7 = 9.10` (`+1.80` vs baseline/Kimi) |
| `v5.7.3` Run 2 (Diagnóstico Sobreajuste Sintético) | `0.00` | `7.00` | `0.00` | **`9.10`** | `16.10` | `74.49` | `$0.2240` | `~395 s` | Demuestra *Synthetic-Oracle Overfitting* en `HC1/HC5` (mantiene `HC7 = 9.10`) |
| Sonda Varianza 10 muestras (`direct=True`, `T=0.2`) | **`9.02 / 7.48`** | — | **`5.12`** | **`8.16`** | — | — | **`$0.025`** | `21–64 s` | `Beam-501B direct=True` bate a Sonnet 5.5 (`8.2`) y Kimi K3 (`8.6`) en `HC1` por `$0.00215` |
| **`ApexSwarm v5.7.3` Final (`v5.7.3-v6` · Producción)** | **`5.68`** | **`6.99`** | **`3.15`** | **`7.26`** | **`23.08`** | **`81.47`** | **`$0.1167`** (`2.9¢/tarea`) | **`112.5 s`** (`64–157 s`) | **PROMOVIDO A PRODUCCIÓN: `+3.78` vs `v5.5.1`, `+1.30` vs `Kimi K3`, `6×` más barato, `2.1×` más rápido, `0` timeouts** |
<!-- V573-CHEAP-ORTHOGONAL-SQUAD-2026-12-11:END -->

<!-- V575-IMAGINATIVE-IQ-PHASES-1-2-3-2026-12-11:START -->
#### G. `ApexSwarm v5.7.5` — Salto de IQ Imaginativo en 3 Fases: Auto-Route `ApexForge v5.7` + `Idea Crossover A⊕B` + `SigLIP Visual Reward Model` (`2026-12-11`)

1. **Fase 1 · Auto-Routing Dominio-Consciente de `ApexForge v5.7` (`creative_evolve.py` · `AS` Local + Cloud):**
   - Activa automáticamente MAP-Elites + **Eje D (Inversión de Supuestos + Restricción-como-Ventaja + Trasplante entre Dominios)** + Oráculo Estético 4-Lentes + Ratchet Doble Ciego Anti-Verbosidad en prompts creativos/editoriales (`PROSE_CREATIVE`, `VISUAL_DESIGN`) e ideación estratégica contrarian (`C8`), manteniendo `0` impacto en sistemas puros (`C1–C3`), código y Fast-Turn (`2.2 s`, `0` falsos disparos).
   - **Validación live `C7` (*The Last Cartographer of Dry Harbors*):** Cloud `94.1 s` · `$0.0159` · **`9.3/10`** · **`0` AI-slop** | **100% Local Offline** `104.3 s` · **`$0.00`** · `604` palabras · **`9.2/10`** · **`0` AI-slop** (`gen0_A × gen0_D`).
2. **Fase 2 · Recombinación Cruzada Multi-Familia (`Idea Crossover: A ⊕ B > max(A, B)`):**
   - Empareja el candidato líder (`Spine A`) con el socio de **familia estrictamente ortogonal** que maximiza la ganancia complementaria por mundos (`comp_gain`), sintetiza `A ⊕ B` y aplica una **puerta monotónica estricta** (`min_cvar_gain >= 0.06`, `0` caída de cola) que garantiza `0%` regresiones. En `MAPElitesArchive` prioriza también cruces entre distintas familias de modelo.
   - **A/B controlado en `v5.1-Hardcore`:** en **`HC5`**, `Beam-501B` (`7.62`) ⊕ `DeepSeek-v4.1` (`4.56`) sintetizado vía `GLM-5.3-Flash-2` en `14.5 s` por **`$0.0019`** alcanzó **`9.36 / 10.0`** (**`+1.74 pts`** sobre `max(A, B)`, batiendo el récord previo de `Kimi K3` `7.7` y a Sonnet 5.5 `3.4`); en `HC7` mantuvo `9.10` (`11.1 s`, `$0.0027`) y en `HC1/HC2` la puerta monotónica bloqueó regresiones limpiamente.
3. **Fase 3 · Oráculo Estético Neuronal Abierto en Metal MPS (`google/siglip-base-patch16-384`) + `Visual Backtracking`:**
   - Benchmark empírico sobre **30 screenshots reales `1440×900`** (`Gold Bar` vs `Cloud v5.7.2` vs `Local v5.7.2` vs `inkling-small` vs `v5.6`):

| Modelo Neuronal Evaluado (Metal MPS `fp16`) | Tamaño / Latencia | `Gold > v5.6` | `v5.7.2 > v5.6` | `v5.7.2 > inkling` | Precisión Pares Total | Veredicto |
|---|---|---:|---:|---:|---:|---|
| `cafeai/cafe_aesthetic` (ViT-384) | `376 MB` · `24.7 ms` | `1/5` (`20%`) | `6/10` (`60%`) | `0/5` (`0%`) | `10/25` (`40.0%`) | **DESCARTADO** (sesgo ilustración/anime) |
| **`google/siglip-base-patch16-384` UI-Craft Contrast** (`visual_reward_model.py`) | **`~400 MB` · `19.7 ms` · `$0.00`** | **`5/5` (`100%`)** | **`10/10` (`100%`)** | **`5/5` (`100%`)** | **`23/25` (`92.0%` · `20/20 = 100%` en saltos claros)** | **PROMOVIDO A PRODUCCIÓN** (ranking exacto `Gold > Cloud v5.7.2 > Local v5.7.2 > inkling > v5.6`) |

   - **Validación live de rescate visual (`H1` esqueleto escaso → 1 ronda con `SigLIP VRM`):** `Craft 82.2 → 89.9`, **`VGR 3/8 → 8/8`**, **`Art-Direction 48.0 → 89.0 (+41.0)`**, **`SigLIP VRM 52.1 (weak) → 82.3/100 (+30.2)`** en `79.3 s` (`64/64` pytest + MPS en verde).
<!-- V575-IMAGINATIVE-IQ-PHASES-1-2-3-2026-12-11:END -->

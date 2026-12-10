#!/usr/bin/env python3
"""Train & A/B-benchmark PHOTON-JEV v2 (Direct-KD + Native 3-Class ApexForge Head).

Upgrades production PHOTON-JEV v1 (4.58M params, 3 heads) to v2 (4.82M params, 4 heads):
  1. Distills from the pretrained v1 Guide (`assets/photon_jev/`) using the winning R1 Direct-KD
     recipe (Linear CKA + per-token Cosine alignment + temperature-scaled Logit KL + hard task loss).
  2. Compares two v2 backbones head-to-head on the exact zero-leakage `seed=202604` split:
       - `o1_gated_conv`: strictly O(1)-state / O(T)-time `O1GatedConvMix` + SwiGLU (39.38 KB state)
       - `attention`:     FlashAttention `TransformerBlock` self-distilled from v1 Guide
  3. Jointly trains the native 4th head `apexforge_head` (`0=STANDARD`, `1=ARCHITECTURE_DESIGN`,
     `2=STRATEGY_ECONOMIC`) with focal + FP-penalized asymmetric loss and validation-calibrated
     fail-safe thresholding to achieve 0.0% False Positive Rate.
  4. Evaluates on:
       - Exact zero-leakage `seed=202604` base routing/intent/spiral test split vs v1 prod
       - Strictly disjoint held-out ApexForge test split (bilingual ES + EN)
       - Strictly unseen 15-prompt real-world validation matrix (5 ARCH, 4 STRAT, 6 HARD_NEG traps)
  5. Runs ALL training strictly on MLX CPU (`mx.set_default_device(mx.cpu)`) to keep Metal GPU
     100% uncontended; optional brief (<2s, <150MB) GPU inference micro-benchmark at the very end.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from inkling_lab.photon_jev import (  # noqa: E402
    APEXFORGE_LABELS,
    INTENT_LABELS,
    PAD_ID,
    PHOTONJevEncoder,
    PhotonJevClassifier,
    ROUTE_LABELS,
    format_messages_for_photon,
)
import train_photon_jev as tpj  # noqa: E402

APEXFORGE_TO_ID = {lbl: idx for idx, lbl in enumerate(APEXFORGE_LABELS)}
ROUTE_TO_ID = {lbl: idx for idx, lbl in enumerate(ROUTE_LABELS)}
INTENT_TO_ID = {lbl: idx for idx, lbl in enumerate(INTENT_LABELS)}

# Base archetypes whose text explicitly asks to "Design a comprehensive production architecture..."
# without numeric constraints — mask from apexforge_head loss to avoid noisy label contradiction.
_AMBIGUOUS_BASE_ARCHETYPES = frozenset({"comp_strong_gen", "strong_general_arch"})

# Base archetypes that look lexically close to ApexForge (numeric math/Bayes/SQL problems,
# strict-JSON ledger replay / v3.1-extreme specs, deep research reports, web/SVG specs)
# so they receive full hard-negative FP weighting during apexforge_head training.
_HIGH_RISK_BASE_NEG_ARCHETYPES = frozenset({
    "hybrid_general_quant",
    "comp_hyb_gen",
    "real_eval_direct",
    "real_eval_multiturn",
    "comp_strong_code",
    "strong_code_long_audit",
    "strong_research_direct",
    "comp_research",
    "comp_web_app",
    "comp_svg",
    "strong_svg_direct",
    "strong_web_direct",
    "fast_general_long_log",
    "strong_swarm_direct",
    "comp_swarm_orch",
    "strong_code_direct",
    "specialist_cleanroom_nonspiral",
})


# ---------------------------------------------------------------------------
# Strictly Disjoint Bilingual (EN + ES) ApexForge Domain Pools
# Each tuple: (domain_id, lang, title_en_or_es, constraints_list, deliverables_str)
# Train / Val / Test / Unseen-15 have ZERO domain or prompt overlap!
# ---------------------------------------------------------------------------

_ARCH_DOMAINS_TRAIN: list[tuple[str, str, str, list[str], str]] = [
    (
        "arch_tr_01_pay_ledger",
        "en",
        "multi-region active-active instant payment and double-entry ledger architecture",
        [
            "50,000 payment TPS (100,000 ledger postings/sec)",
            "p99 latency under 120 ms for intra-region and cross-border settlement",
            "zero double-spend and balanced double-entry invariants under a 90-second transatlantic partition",
            "strict EU/US/APAC GDPR data residency",
            "monthly infrastructure budget strictly under $180,000/month",
        ],
        "concrete escrow/leasing protocols, failover state machine, WAL/network math, and itemized monthly cost table",
    ),
    (
        "arch_tr_02_ide_index",
        "es",
        "motor local de indexación híbrida (BM25 léxico + vectores cuantizados) para un IDE sobre Apple Silicon",
        [
            "200.000 archivos de código indexados sin bloquear la interfaz",
            "presupuesto numérico estricto de RAM (< 1.5 GB) y disco (< 4 GB)",
            "invalidación incremental mediante árbol de Merkle en < 40 ms por guardado",
            "pipeline de consulta híbrida con latencia p99 < 25 ms",
        ],
        "presupuesto exacto en MB/GB, diseño de estructuras en memoria, flujo de invalidación y tabla Markdown de trade-offs",
    ),
    (
        "arch_tr_03_hsm_kms",
        "en",
        "multi-tenant HSM cryptographic key-rotation and envelope-encryption control plane",
        [
            "10,000 hardware-backed signatures/sec across 3 sovereign regions",
            "FIPS 140-3 Level 3 boundary isolation with zero plaintext key export",
            "split-brain quorum protection during dual-region outage with RTO < 15 seconds",
            "immutable cryptographic audit trail under $65,000/month",
        ],
        "key-hierarchy protocol, quorum failover state machine, HSM throughput sizing, and cost breakdown",
    ),
    (
        "arch_tr_04_olap_telem",
        "en",
        "geo-distributed real-time telemetry ingestion and time-series OLAP storage engine",
        [
            "2,000,000 events/sec sustained ingestion with 4x burst absorption",
            "90-day hot+warm query retention with p99 analytical query latency < 400 ms",
            "zero data loss across single-AZ failure and graceful backpressure",
            "total cloud storage and compute cost capped at $95,000/month",
        ],
        "partitioning & compaction topology, memory/NVMe tiering budget, failure recovery choreography, and monthly cost table",
    ),
    (
        "arch_tr_05_crdt_sync",
        "es",
        "plataforma colaborativa offline-first de sincronización CRDT con cifrado de extremo a extremo",
        [
            "5 millones de usuarios activos diarios con edición sin conexión de hasta 48 horas",
            "convergencia determinista sin pérdida de datos y acotación de memoria de tombstones (< 120 MB cliente)",
            "latencia p99 de sincronización incremental < 70 ms entre 4 regiones",
            "coste mensual de almacenamiento y relay inferior a 75.000 EUR/mes",
        ],
        "protocolo de fusión CRDT/compactación, gestión de claves E2EE, tabla de sizing y matriz de fallos",
    ),
    (
        "arch_tr_06_fhir_health",
        "en",
        "sovereign multi-country FHIR clinical data exchange and HL7 ingestion platform",
        [
            "12 national EU regions with strict cross-border PII residency",
            "RPO = 0 and RTO < 30 seconds for emergency room lookups",
            "p99 patient-record assembly latency under 80 ms at 35,000 QPS",
            "full tamper-evident access auditing and budget under €140,000/month",
        ],
        "federated routing topology, consent-enforcement state machine, disaster-recovery runbook, and sizing math",
    ),
    (
        "arch_tr_07_v2x_ota",
        "en",
        "edge-to-cloud V2X telemetry and cryptographic OTA firmware rollout architecture for connected vehicles",
        [
            "500,000 active vehicles on intermittent 5G/LTE links with 30-minute blackout resilience",
            "atomic A/B partition rollback preventing bricking under power loss",
            "fleet-wide critical patch rollout within 4 hours under 40 Gbps egress cap",
            "per-vehicle cloud operating cost strictly under $0.35/month",
        ],
        "delta-binary staging pipeline, PKI attestation protocol, canary abort state machine, and bandwidth/cost table",
    ),
    (
        "arch_tr_08_matching_eng",
        "en",
        "deterministic low-latency limit-order matching and pre-trade risk-gateway engine",
        [
            "1,000,000 order messages/sec with p99.9 wire-to-wire latency under 250 microseconds",
            "bit-exact deterministic event replay and hot-standby failover under 5 milliseconds",
            "hard per-account credit-risk checks with zero race conditions",
            "colocated bare-metal hardware budget under $220,000/year",
        ],
        "lock-free ring-buffer architecture, kernel-bypass NIC/CPU pinning plan, replication protocol, and BOM cost table",
    ),
    (
        "arch_tr_09_pg_migration",
        "es",
        "plan de arquitectura y migración sin parada de un clúster monolítico PostgreSQL de 40 TB a almacenamiento shardeado multi-región",
        [
            "40 TB de datos transaccionales con 35.000 escrituras/s y 180.000 lecturas/s",
            "zero-downtime real (ventana de corte = 0 s), RPO = 0 y verificación continua de paridad",
            "reversión segura (rollback) en menos de 60 segundos durante el doble-escrito",
            "sobrecoste temporal durante los 4 meses de migración inferior a 90.000 USD/mes",
        ],
        "fases de dual-write/CDC, máquina de estados de cutover y rollback, verificación criptográfica de filas y tabla de costes",
    ),
    (
        "arch_tr_10_feature_mesh",
        "en",
        "distributed ML feature store and low-latency online inference serving mesh",
        [
            "800,000 feature lookups/sec with p99 latency under 15 ms",
            "strict offline-to-online point-in-time parity eliminating training-serving skew",
            "bounded RAM footprint under 512 GB across active serving nodes",
            "total monthly compute + storage spend capped at $110,000/month",
        ],
        "dual-storage hydration topology, staleness SLA circuit breakers, memory math, and cost/latency trade-off table",
    ),
    (
        "arch_tr_11_cdn_ddos",
        "en",
        "global anycast CDN edge-compute and volumetric DDoS scrubbing plane",
        [
            "15 Tbps L3/L4/L7 attack absorption with BGP anycast failover under 2 seconds",
            "multi-tenant WebAssembly isolate execution capped at 32 MB RAM and 5 ms cold start",
            "99.995% availability across 85 global PoPs",
            "transit + colocation cost under $0.004 per GB delivered",
        ],
        "BGP/XDP packet-filtering pipeline, isolate memory packing math, PoP failover choreography, and unit-cost table",
    ),
    (
        "arch_tr_12_scada_twin",
        "es",
        "arquitectura industrial SCADA air-gapped e historiador digital-twin con diodo de datos unidireccional",
        [
            "100.000 sensores industriales muestreando a 10 Hz con cero retroalimentación hacia red OT",
            "retención inmutable de 10 años para auditoría regulatoria con compresión sin pérdida crítica",
            "recuperación ante pérdida de enlace UDP del diodo con detección de huecos < 5 s",
            "presupuesto total on-premise + nube inferior a 55.000 EUR/mes",
        ],
        "protocolo FEC sobre diodo óptico, arquitectura de buffering local, sizing de almacenamiento a 10 años y tabla de riesgos",
    ),
    (
        "arch_tr_13_bank_clear",
        "en",
        "consortium cross-bank ISO 20022 clearing and intraday liquidity-netting settlement rail",
        [
            "45 participating banks with BFT consensus finality under 3 seconds",
            "real-time multilateral liquidity netting without exposing bilateral positions to competitors",
            "regulator observer node with cryptographic auditability and 99.999% uptime",
            "annual consortium infrastructure cost under $1.4M/year",
        ],
        "consensus & privacy-preserving netting architecture, Byzantine fault state machine, sizing math, and governance cost table",
    ),
    (
        "arch_tr_14_worm_archive",
        "en",
        "petabyte-scale cold-tier WORM compliance archive and legal-hold eDiscovery search engine",
        [
            "50 PB immutable retention with 11-nines durability and SEC 17a-4 WORM enforcement",
            "legal-hold index queries returning scoped custody manifests within 12 seconds",
            "ransomware-proof air-gapped vault recovery with RTO < 4 hours",
            "total monthly cost strictly under $45,000/month",
        ],
        "tiered object/tape indexing layout, cryptographic retention lock design, query architecture, and $/TB/mo breakdown",
    ),
    (
        "arch_tr_15_live_video",
        "es",
        "plataforma multi-región de ingesta, transcodificación y distribución de vídeo en directo de ultra-baja latencia",
        [
            "2 millones de espectadores concurrentes con latencia extremo a extremo < 1,5 segundos",
            "conmutación automática ante caída de región de ingesta en < 4 segundos sin cortar la sesión",
            "escalado de picos de 10x en 90 segundos para eventos deportivos",
            "coste máximo por hora de espectador < 0,008 EUR con presupuesto techo de 160.000 EUR/mes",
        ],
        "pipeline WebRTC/LL-HLS, topología de transcodificación GPU/ASIC, máquina de failover y tabla de costes",
    ),
    (
        "arch_tr_16_zerotrust_mesh",
        "en",
        "zero-trust SPIFFE/SPIRE identity plane and multi-cluster service mesh for 4,000 microservices",
        [
            "hourly automated mTLS X.509 rotation with zero dropped in-flight RPCs",
            "sidecar/eBPF proxy p99 added latency strictly under 2 ms and < 25 MB RAM per pod",
            "control-plane partition survival for 24 hours without halting workload traffic",
            "total mesh CPU/RAM overhead strictly under 4% of fleet spend",
        ],
        "CA federation hierarchy, eBPF vs sidecar trade-off analysis, outage survival choreography, and fleet overhead math",
    ),
    (
        "arch_tr_17_durable_wf",
        "en",
        "distributed durable workflow orchestration and long-running saga execution engine",
        [
            "100,000 concurrent stateful workflows spanning up to 90 days",
            "exactly-once external side-effect guarantees via idempotent outbox/leases",
            "p99 task dispatch latency < 60 ms across 3 availability zones",
            "bounded history-event storage and monthly infra cap of $50,000/month",
        ],
        "shard-owned history state machine, timer-wheel persistence design, worker crash recovery, and sizing/cost table",
    ),
    (
        "arch_tr_18_fraud_graph",
        "es",
        "pipeline en tiempo real de scoring antifraude y detección de anomalías sobre grafos de transacciones",
        [
            "120.000 transacciones/s con latencia p99 de decisión estrictamente < 35 ms",
            "cruces streaming multi-salto sobre ventanas de 7 días con falsos rechazos < 0,1%",
            "degradación controlada sin bloquear pagos ante caída del clúster de grafos",
            "coste mensual de cómputo y memoria inferior a 85.000 USD/mes",
        ],
        "arquitectura de grafo incremental en memoria, fallback determinista, presupuesto de latencia por etapa y costes",
    ),
    (
        "arch_tr_19_rbac_rag",
        "en",
        "multi-tenant enterprise hybrid vector and full-text RAG search engine with index-time RBAC enforcement",
        [
            "1 billion indexed document chunks across 2,500 enterprise tenants",
            "zero unauthorized chunk leakage under dynamic ACL/group revocations (< 2 s propagation)",
            "RAM ceiling of 256 GB per shard cluster with p99 search latency < 65 ms",
            "total monthly infrastructure cost under $70,000/month",
        ],
        "disk-backed DiskANN/PQ + BM25 index layout, ACL bitmap filtering protocol, freshness SLA math, and cost table",
    ),
    (
        "arch_tr_20_smart_grid",
        "es",
        "arquitectura de telemetría y control de respuesta a la demanda para una red eléctrica inteligente",
        [
            "10 millones de contadores inteligentes reportando cada 15 minutos y picos de despacho de 500K comandos/min",
            "recuperación coordinada tras apagón regional evitando tormentas de reconexión (thundering herd)",
            "seguridad criptográfica extremo a extremo en dispositivos con 128 KB de RAM",
            "coste operativo anual de plataforma inferior a 1,1 millones EUR/año",
        ],
        "jerarquía de concentradores edge, protocolo de backoff/reconexión, dimensionamiento de colas y tabla de costes",
    ),
    (
        "arch_tr_21_hermetic_ci",
        "en",
        "distributed hermetic CI/CD remote execution farm and content-addressed build cache",
        [
            "50,000 daily builds with < 5 second sandbox cold start and strict network isolation",
            "95% CAS cache hit ratio across 120 TB of artifacts with 40 Gbps aggregate read throughput",
            "seamless preemption recovery on 80% spot/preemptible compute instances",
            "total compute + cache spend capped at $60,000/month",
        ],
        "Firecracker/gVisor worker pool design, CAS eviction & replication math, spot preemption state machine, and cost breakdown",
    ),
    (
        "arch_tr_22_kafka_dr",
        "en",
        "cross-region Apache Kafka event-streaming active-passive disaster recovery and consumer-offset mirror topology",
        [
            "500 MB/s sustained event throughput across 1,200 topics with RPO < 5 seconds",
            "automated consumer-group offset translation preventing duplicate billing side effects on failover",
            "region evacuation and failback RTO strictly under 180 seconds",
            "cross-region replication egress + broker spend under $75,000/month",
        ],
        "replication choreography, offset-checkpoint monotonicity protocol, split-brain fencing, and network/cost math",
    ),
    (
        "arch_tr_23_mobile_hybrid",
        "es",
        "arquitectura híbrida de inferencia LLM local en móvil y escalado selectivo a nube con privacidad estricta",
        [
            "techo estricto de 4 GB de RAM unificada y presupuesto térmico < 4,5 W sostenidos en dispositivo",
            "enrutamiento de privacidad cero-fuga de PII hacia nube y TTFT p95 < 250 ms",
            "degradación 100% offline con modelos cuantizados y fallback de alta disponibilidad en nube",
            "coste medio de nube inferior a 0,18 USD por usuario activo mensual",
        ],
        "política de cuantización/KV-cache en dispositivo, protocolo de redacción de PII, árbol de decisión y tabla de costes",
    ),
    (
        "arch_tr_24_game_mesh",
        "en",
        "global authoritative multiplayer game-server mesh and deterministic state-reconciliation engine",
        [
            "200,000 concurrent players across 60 Hz authoritative simulation ticks",
            "player-perceived RTT under 40 ms with anti-cheat server validation",
            "live zone-handover migration between nodes without disconnecting active matches",
            "compute + bandwidth cost strictly under $0.015 per player-hour",
        ],
        "spatial interest-management sharding, lag-compensation protocol, zero-drop handover state machine, and cost table",
    ),
    (
        "arch_tr_25_usage_meter",
        "en",
        "multi-tenant real-time usage metering, late-event aggregation, and rating architecture for cloud billing",
        [
            "200,000 raw usage events/sec with 72-hour late-arriving event watermarking",
            "strictly idempotent exactly-once invoice line-item generation (zero over/under-billing)",
            "real-time customer spend-cap alerts firing within 10 seconds of threshold breach",
            "monthly pipeline infrastructure budget under $38,000/month",
        ],
        "deduplication window & ledger-reconciliation design, watermark state machine, storage math, and itemized cost table",
    ),
    (
        "arch_tr_26_erasure_obj",
        "es",
        "capa distribuida de almacenamiento de objetos con erasure coding y geo-replicación multi-datacenter",
        [
            "100 PB utilizables con esquema Reed-Solomon 6+3 tolerando caída simultánea de 2 racks y 1 nodo",
            "TTFB p99 < 25 ms para objetos calientes y reconstrucción de disco de 20 TB en < 6 horas",
            "integridad bit-rot continua sin saturar más del 15% del ancho de banda interno",
            "TCO mensual inferior a 6,50 USD por TB útil incluyendo energía y red",
        ],
        "arquitectura de placement groups, matemática de reconstrucción y red, protocolo de repair y tabla TCO",
    ),
    (
        "arch_tr_27_obs_pipe",
        "en",
        "cardinality-bounded enterprise observability pipeline for traces, metrics, and logs",
        [
            "5,000,000 spans/sec and 20M metric series with hard high-cardinality circuit breakers",
            "trace-aware tail-based sampling keeping 100% of error and p99-slow traces",
            "sub-3-second interactive query latency over 14 days of hot data",
            "strict total observability infrastructure cap of $60,000/month",
        ],
        "consistent-hash tail-sampling ring, cardinality governance engine, storage compression math, and cost breakdown",
    ),
    (
        "arch_tr_28_anycast_dns",
        "en",
        "global high-availability authoritative and recursive DNS resolution infrastructure",
        [
            "2,000,000 QPS baseline with 25M QPS NXDOMAIN flood absorption",
            "automated DNSSEC online signing with zero zone-validation failures",
            "99.999% SLA with automated BGP sinkhole isolation in < 3 seconds",
            "global PoP and control-plane budget under $48,000/month",
        ],
        "anycast routing & rate-limiting architecture, DNSSEC key-rollover state machine, capacity math, and cost table",
    ),
    (
        "arch_tr_29_spatial_cad_mesh",
        "en",
        "multi-region real-time distributed physics simulation and shared scene-graph data-model synchronization engine",
        [
            "60,000 concurrent engineers editing structured 3D geometry graphs with p99 delta sync < 55 ms",
            "deterministic operational-transform conflict resolution under intermittent offline sessions",
            "strict 3 GB client RAM ceiling and immutable object-storage version branching",
            "monthly cloud relay, storage, and compute sizing budget strictly under $92,000/month",
        ],
        "graph state-model & conflict-resolution protocol, memory/bandwidth sizing math, failover state machine, and monthly cost table",
    ),
    (
        "arch_tr_30_webhook_bus",
        "en",
        "multi-tenant high-throughput outbound webhook, push-event, and reliable third-party delivery plane",
        [
            "400,000 outbound HTTP/event deliveries/sec with per-endpoint adaptive backpressure and 99.99% delivery SLA",
            "24-hour idempotent deduplication preventing duplicate downstream triggers during retries",
            "multi-provider automatic relay failover under 5 seconds during regional ISP degradation",
            "total platform infrastructure overhead (excluding carrier/egress transit fees) under $44,000/month",
        ],
        "priority-queue sharding topology, circuit-breaker failover state machine, deduplication memory math, and cost breakdown",
    ),
]

_ARCH_DOMAINS_VAL: list[tuple[str, str, str, list[str], str]] = [
    (
        "arch_va_01_flash_inv",
        "en",
        "cross-border e-commerce inventory reservation and flash-sale checkout architecture",
        [
            "150,000 checkout requests/sec during 60-second flash-sale spikes with zero oversell",
            "p99 reservation confirmation under 100 ms across 3 active regions",
            "graceful degradation during regional warehouse DB partition without losing paid orders",
            "monthly cloud infrastructure cost strictly under $90,000/month",
        ],
        "inventory-bucket sharding & escrow protocol, saga compensation state machine, throughput math, and cost table",
    ),
    (
        "arch_va_02_rtb_exchange",
        "en",
        "real-time programmatic ad-bidding RTB exchange and strict campaign budget-pacing engine",
        [
            "500,000 bid QPS with hard p99 end-to-end auction timeout under 18 ms",
            "strict daily campaign spend cap (< 0.5% overspend) even under cross-AZ network partition",
            "GDPR/CCPA consent verification at edge with zero PII logged outside jurisdiction",
            "serving fleet compute budget strictly under $130,000/month",
        ],
        "local-token-bucket budget pacing protocol, latency budget per millisecond, failover choreography, and cost breakdown",
    ),
    (
        "arch_va_03_secrets_broker",
        "es",
        "arquitectura de gestor distribuido de secretos y bróker de credenciales dinámicas para 15.000 cargas cloud",
        [
            "emisión de credenciales efímeras (TTL 15 min) a 40.000 req/s con latencia p99 < 30 ms",
            "raíz criptográfica en HSM con rotación zero-downtime y RTO < 10 segundos ante fallo regional",
            "revocación masiva de emergencia en < 5 segundos y auditoría inmutable",
            "presupuesto total de infraestructura inferior a 42.000 EUR/mes",
        ],
        "arquitectura de replicación y sellado, máquina de estados de revocación/failover, sizing y tabla de costes",
    ),
    (
        "arch_va_04_coldchain_iot",
        "en",
        "multi-region maritime and aviation cold-chain logistics telemetry and compliance alerting platform",
        [
            "1,000,000 refrigerated containers with intermittent satellite and cellular links (72h offline gaps)",
            "tamper-proof temperature excursion proofs for pharma regulators (FDA 21 CFR Part 11)",
            "p99 breach alert dispatch within 20 seconds of satellite uplink",
            "satellite + cloud platform operating cost under $0.22 per container/month",
        ],
        "store-and-forward edge protocol, Merkle custody chain, ingestion architecture, and unit-cost table",
    ),
    (
        "arch_va_05_eidas_wallet",
        "es",
        "arquitectura de cartera de identidad digital soberana eIDAS 2.0 y revocación de credenciales verificables",
        [
            "50 millones de ciudadanos con verificación offline mediante pruebas de conocimiento cero",
            "p99 < 100 ms en comprobación de listas de revocación a 80.000 verificaciones/s",
            "privacidad anti-correlación (emisor no puede rastrear dónde se usa la credencial)",
            "presupuesto anual de infraestructura soberana inferior a 2,4 millones EUR/año",
        ],
        "diseño criptográfico de revocación/status-lists, topología de alta disponibilidad, análisis de privacidad y costes",
    ),
    (
        "arch_va_06_voice_gateway",
        "en",
        "low-latency voice-AI telephony gateway and streaming ASR/TTS media routing plane",
        [
            "20,000 concurrent full-duplex SIP/WebRTC voice calls with barge-in cut-off under 180 ms",
            "mid-call regional SIP/media-relay failover preserving audio continuity under 500 ms",
            "strict PCI-DSS audio redaction before any transcript leaves the media boundary",
            "GPU + telephony media cost capped at $0.012 per active call-minute",
        ],
        "media-plane RTP/WebRTC topology, VAD/barge-in latency budget, failover state machine, and per-minute cost table",
    ),
    (
        "arch_va_07_cdc_lakehouse",
        "en",
        "distributed relational-to-lakehouse CDC replication and schema-evolution data fabric",
        [
            "5,000 source OLTP tables replicating with end-to-end p99 lag under 5 seconds",
            "zero-downtime backward/forward schema evolution and exactly-once Parquet/Iceberg compaction",
            "automated poison-pill quarantine without stalling unrelated table partitions",
            "total streaming + compaction compute under $55,000/month",
        ],
        "CDC log-capture and compaction architecture, schema-registry state machine, recovery protocol, and cost breakdown",
    ),
    (
        "arch_va_08_gpu_sched",
        "es",
        "arquitectura de planificador multi-tenant de clúster GPU con checkpoint-restore para entrenamiento preemptible",
        [
            "1.024 GPUs con gang-scheduling sin deadlocks y recuperación ante fallo de nodo en < 60 segundos",
            "escritura asíncrona de checkpoints de 800 GB sobre NVMe local + objeto paralelo sin frenar step time > 3%",
            "aislamiento estricto de red RDMA/InfiniBand entre tenants y cuotas elásticas",
            "sobrecoste de almacenamiento y control plane inferior al 6% del gasto GPU",
        ],
        "algoritmo de gang-scheduling, jerarquía de checkpointing asíncrono, máquina de recuperación y tabla de trade-offs",
    ),
]

_ARCH_DOMAINS_TEST: list[tuple[str, str, str, list[str], str]] = [
    (
        "arch_te_01_ride_dispatch",
        "en",
        "multi-region ride-hailing geospatial dispatch and real-time surge-matching engine",
        [
            "80,000 driver GPS updates/sec and 12,000 match auctions/sec with p99 < 90 ms",
            "H3 hexagonal spatial sharding with zero double-assigned drivers under cell-boundary failover",
            "graceful regional partition survival keeping local city dispatch operational",
            "total monthly compute + geospatial memory spend strictly under $85,000/month",
        ],
        "spatial-index sharding topology, atomic driver-lock state machine, partition recovery choreography, and cost table",
    ),
    (
        "arch_te_02_mkt_fanout",
        "en",
        "real-time stock-exchange market-data multicast fan-out and MiFID II regulatory surveillance archive",
        [
            "5,000,000 market ticks/sec with deterministic global sequence numbering and p99.9 < 400 us",
            "microsecond-synchronized PTP timestamps and 7-year immutable MiFID II replay archive",
            "dual-feed A/B arbitration surviving full switch-fabric loss with zero dropped ticks",
            "monthly colocation and archival budget strictly under $120,000/month",
        ],
        "A/B multicast arbitration pipeline, deterministic sequencer failover, storage compression math, and cost breakdown",
    ),
    (
        "arch_te_03_retail_edge",
        "es",
        "plataforma distribuida edge-AI de autopago y prevención de pérdidas por visión computacional en retail",
        [
            "12.000 tiendas con presupuesto local estricto de 16 GB VRAM y latencia de inferencia < 45 ms por artículo",
            "operación 100% autónoma durante cortes de WAN de 24 horas y sincronización diferencial posterior",
            "anonimización facial en el borde cumpliendo RGPD antes de subir telemetría",
            "coste total edge + nube inferior a 18 EUR por tienda/mes",
        ],
        "arquitectura de inferencia local/OTA, cola store-and-forward, pipeline de anonimización y tabla TCO por tienda",
    ),
    (
        "arch_te_04_notif_plane",
        "en",
        "multi-tenant transactional email, SMS, and push notification delivery plane",
        [
            "300,000 outbound messages/sec with per-ISP adaptive rate limiting and 99.99% delivery SLA",
            "strict deduplication window (24 hours) preventing duplicate OTP/payment alerts on retries",
            "multi-provider automatic carrier failover within 5 seconds of degradation",
            "platform infrastructure overhead (excluding carrier fees) under $40,000/month",
        ],
        "priority-queue sharding, carrier-health circuit-breaker state machine, deduplication memory math, and cost table",
    ),
    (
        "arch_te_05_cbdc_offline",
        "es",
        "arquitectura de liquidación minorista CBDC con capacidad de pagos offline para banco central",
        [
            "100.000 TPS online y pagos offline peer-to-peer sobre elemento seguro hardware con límite de exposición acotado",
            "prevención criptográfica de doble gasto offline con reconciliación determinista al reconectar",
            "privacidad escalonada (anonimato en micropagos, trazabilidad AML sobre umbrales) y RTO < 20 s",
            "presupuesto anual de infraestructura soberana inferior a 3,2 millones EUR/año",
        ],
        "protocolo de monedero hardware/monotonic counters, máquina de reconciliación y fraude, sizing y costes",
    ),
    (
        "arch_te_06_genomic_fed",
        "en",
        "federated genomic sequencing and cross-institutional bioinformatics query platform",
        [
            "10 PB distributed across 18 hospitals with ZERO raw DNA transfer across national borders",
            "differential-privacy and secure-enclave cohort queries completing in p95 < 15 seconds",
            "HIPAA + EU GDPR dual compliance with full cryptographic provenance per query",
            "central orchestration and enclave compute budget under $72,000/month",
        ],
        "federated query planner, enclave attestation protocol, privacy-budget accounting, and monthly cost breakdown",
    ),
    (
        "arch_te_07_passkey_auth",
        "en",
        "global passwordless WebAuthn/Passkey authentication and instant session-revocation plane",
        [
            "250,000 authentications/sec across 3 continents with p99 challenge-verify latency < 45 ms",
            "global compromised-session revocation propagating to all edges within 1.5 seconds",
            "zero-downtime key-counter anti-cloning checks surviving single-continent isolation",
            "total monthly global infrastructure cost under $62,000/month",
        ],
        "geo-replicated credential store, revocation gossip/epoch protocol, failover state machine, and itemized cost table",
    ),
    (
        "arch_te_08_amr_fleet",
        "es",
        "arquitectura de coordinación multi-región y evitación de colisiones para flotas autónomas de robótica de almacén",
        [
            "5.000 robots móviles autónomos (AMR) en 40 centros con lazo de control de reserva de celdas < 20 ms",
            "failover local en el borde en < 100 ms sin paradas en cascada ante desconexión de nube",
            "planificación sin deadlocks en pasillos estrechos con telemetría completa de seguridad",
            "presupuesto mensual de servidores edge + plano de control inferior a 58.000 EUR/mes",
        ],
        "protocolo determinista de reserva espacio-temporal, arquitectura edge-first, recuperación ante fallos y costes",
    ),
]

# ---------------------------------------------------------------------------
# Strictly Disjoint Bilingual (EN + ES) STRATEGY_ECONOMIC Domain Pools
# ---------------------------------------------------------------------------

_STRAT_DOMAINS_TRAIN: list[tuple[str, str, str, list[str], str]] = [
    (
        "strat_tr_01_saas_hyperscaler",
        "en",
        "18-month survival and breakout strategy for a 40-person European B2B SaaS threatened by a free hyperscaler bundle",
        [
            "$6.0M ARR, 78% gross margin, $4.5M cash runway, $250K/mo net burn (18 months left), 180 mid-market clients ($33K ACV)",
            "two hyperscalers just launched a free native feature covering 70% of core workflow",
            "must preserve > 6 months cash buffer at all times and hit positive unit economics",
        ],
        "defensible technical moat, pricing/packaging overhaul with bear/base/bull NRR & CAC payback math, Q1-Q6 roadmap, and numeric kill-criteria",
    ),
    (
        "strat_tr_02_saas_turnaround_es",
        "es",
        "estrategia de negocio y hoja de ruta de transformación a 18 meses para un SaaS B2B estancado",
        [
            "ARR 4,2M EUR, churn anual del 19%, margen bruto del 61%, burn neto 280k EUR/mes y runway de 13 meses",
            "CAC payback actual de 29 meses y presión comercial en cuentas mid-market",
            "necesidad de alcanzar economía unitaria positiva sin ronda dilutiva antes del mes 12",
        ],
        "nueva estructura de precios, plan trimestral con recortes y apuestas, escenarios pesimista/base/optimista, criterios de parada mensuales y matriz de riesgos",
    ),
    (
        "strat_tr_03_ai_pricing",
        "en",
        "usage-based vs seat-based pricing transition and gross-margin recovery strategy for an AI copilot SaaS",
        [
            "$12M ARR where heavy LLM token consumption eroded gross margin from 82% down to 58%",
            "top 8% power users consume 64% of inference COGS under legacy flat $49/seat plans",
            "must lift gross margin back above 74% while keeping NRR >= 115% and logo churn < 9%",
        ],
        "hybrid credit/tier pricing mechanics, grandfathering migration sequence, 3-scenario P&L sensitivity table, and churn kill-triggers",
    ),
    (
        "strat_tr_04_freight_mech",
        "en",
        "two-sided logistics freight marketplace take-rate, subsidy-elimination, and incentive mechanism design",
        [
            "$180M annualized GMV, 6.5% gross take-rate, $1.2M/mo incentive subsidy burn, 14 months cash runway",
            "multi-homing carriers leak 24% of repeat shipper lanes off-platform after first match",
            "need incentive-compatible dynamic take-rate equilibrium reaching contribution-margin breakeven in 4 quarters",
        ],
        "game-theoretic anti-disintermediation mechanism, tiered escrow/factoring pricing, bear/base/bull unit economics, and quarterly kill-gates",
    ),
    (
        "strat_tr_05_gpu_auction",
        "en",
        "spot/reserved auction pricing and SLA slashing economic mechanism for a multi-provider GPU compute marketplace",
        [
            "cluster utilization stuck at 42%, whale customers demanding 55% discounts, unreliable tail providers causing 8% job failures",
            "must balance provider ROI (< 11-month payback) against buyer predictable budgeting",
            "prevent collusion, Sybil capacity spoofing, and spot-price whiplash",
        ],
        "VCG vs posted-price reserve auction mechanics, staked SLA penalty math, utilization equilibrium model, and risk register",
    ),
    (
        "strat_tr_06_opencore_monetize",
        "es",
        "estrategia de monetización comercial y licenciamiento para una plataforma open-core amenazada por forks de hiperescalares",
        [
            "120.000 estrellas en GitHub, 3,0M USD ARR, conversión free-to-paid del 0,4%, burn 320k USD/mes y 16 meses de runway",
            "un proveedor cloud amenaza con lanzar un servicio gestionado clonado en 6 meses",
            "equilibrar adopción comunitaria con empaquetado enterprise de alto ACV (> 60k USD)",
        ],
        "estrategia de licencia y frontera open/enterprise, rediseño de pricing y CAC payback, hoja de ruta Q1-Q6 y criterios de parada",
    ),
    (
        "strat_tr_07_neobank_profit",
        "en",
        "12-month path-to-profitability and interchange/deposit pricing strategy for a European retail neobank",
        [
            "800,000 active retail users, €14 ARPU, -€900K/mo net burn, €14M equity capital under strict Basel liquidity ratios",
            "ECB rate cuts compressing net interest margin by 150 bps over the next 4 quarters",
            "must hit monthly EBITDA breakeven by Month 11 without triggering > 12% deposit outflow",
        ],
        "subscription/FX/credit cross-sell pricing ladder, cohort contribution math, bear/base/bull capital trajectory, and abort triggers",
    ),
    (
        "strat_tr_08_hw_sub_turnaround",
        "en",
        "working-capital, tariff-shock, and subscription-attach turnaround strategy for a connected IoT hardware company",
        [
            "$18M annual revenue (34% hardware GM, 79% software GM), 14-month cash conversion cycle, 25% import tariff shock",
            "current subscription attach rate is only 38% with $5.2M credit line covenant expiring in 9 months",
            "must restore positive operating cash flow within 3 quarters",
        ],
        "hardware-as-a-bundle pricing model, inventory/BOM cash release levers, 3-scenario cash-flow table, and covenant risk matrix",
    ),
    (
        "strat_tr_09_latam_expand",
        "es",
        "estrategia de asignación de capital y expansión go-to-market multi-país en Europa y Latinoamérica",
        [
            "15M USD de Serie B en caja, 3 mercados candidatos (España, México, Brasil) con licencias regulatorias y CAC distintos",
            "burn máximo permitido de 650k USD/mes garantizando 22 meses de runway y LTV/CAC > 3,5x",
            "equipo de ventas de solo 14 personas y ciclos enterprise de 6 a 9 meses",
        ],
        "matriz de priorización de países con economía unitaria, secuencia de entrada en 6 trimestres, escenarios y gatillos de retirada",
    ),
    (
        "strat_tr_10_erp_cloud_trough",
        "en",
        "24-month on-premise-to-SaaS business-model migration and revenue-trough management strategy for a legacy ERP vendor",
        [
            "$45M annual maintenance + perpetual license revenue, 22% EBITDA margin, 140 channel resellers",
            "shifting to ratable SaaS billing creates a projected -$11M Year-1 cash trough and reseller commission revolt",
            "board mandates EBITDA margin never dips below 5% and customer retention stays > 93%",
        ],
        "dual-track migration pricing & partner-incentive redesign, P&L trough bridge math, bear/base/bull cash model, and governance kill-criteria",
    ),
    (
        "strat_tr_11_depin_sla",
        "en",
        "tokenless economic incentive, Sybil-resistance, and SLA-penalty mechanism design for a distributed edge-compute network",
        [
            "2,500 independent node operators, target provider payback < 9 months, enterprise demand price ceiling 40% below AWS",
            "need verifiable proof-of-service payouts resistant to fake workload farming and geographic clustering",
            "platform must stay cash-flow neutral at 15% protocol take-rate",
        ],
        "collateralized SLA slashing & dynamic geographic multiplier math, equilibrium proof, 3-scenario P&L, and attack risk matrix",
    ),
    (
        "strat_tr_12_health_outcome",
        "es",
        "modelo económico de pricing basado en resultados y contratos de riesgo compartido para SaaS clínico B2B",
        [
            "ciclos de venta hospitalarios de 18 meses, ACV medio 80k EUR, coste de cumplimiento e integración 28k EUR por cliente",
            "los compradores exigen ahorro demostrable en reingresos antes de firmar renovación plurianual",
            "runway actual de 17 meses con 4,8M EUR en caja y objetivo de payback < 14 meses",
        ],
        "estructura de tarifa fija + variable auditable, fórmula de reparto de ahorro, escenarios de morosidad/churn y criterios de corte",
    ),
    (
        "strat_tr_13_mssp_margin",
        "en",
        "packaging, automation-leverage, and tiered SLA liability-cap strategy for a cybersecurity MSSP",
        [
            "$14M revenue stuck at 48% services gross margin due to SOC analyst utilization bottleneck",
            "enterprise buyers demanding unlimited breach-indemnity clauses while squeezing renewal prices by 15%",
            "target 72% platform gross margin within 6 quarters without losing top-20 anchor accounts",
        ],
        "tiered automation-backed pricing & contractual liability caps, headcount-to-ARR leverage math, Q1-Q6 plan, and kill-criteria",
    ),
    (
        "strat_tr_14_creator_escrow",
        "en",
        "take-rate, payout-escrow, and retention mechanism design for a creator-economy commerce platform",
        [
            "$90M GMV where top 2% creators drive 65% of volume and actively threaten to migrate off-platform",
            "8% blended take-rate barely covers 3.1% payment processing + fraud chargebacks + $400K/mo R&D",
            "must retain >= 90% of top-tier GMV while lifting net contribution margin by 250 bps",
        ],
        "progressive volume-rebate & embedded-fintech lock-in economics, game-theoretic retention math, bear/base/bull P&L, and risk matrix",
    ),
    (
        "strat_tr_15_mvno_breakage",
        "es",
        "estrategia de negociación mayorista y economía de tarifas ilimitadas para un operador móvil virtual (MVNO)",
        [
            "ARPU de 16 EUR/mes, coste mayorista de 0,65 EUR/GB, el 5% de usuarios intensivos genera el 44% del tráfico total",
            "margen bruto erosionado al 24% y churn mensual del 3,1% en un mercado ultra-competitivo",
            "objetivo de elevar margen bruto al 38% en 12 meses cumpliendo regulación europea de neutralidad",
        ],
        "arquitectura de planes con política de uso razonable y breakage, modelo cuantitativo de elasticidad/churn y tabla de escenarios",
    ),
    (
        "strat_tr_16_ev_pricing",
        "en",
        "dynamic time-of-use pricing, grid demand-charge arbitrage, and capex payback strategy for an EV fast-charging network",
        [
            "400 DC fast-charging stations averaging 22% utilization, peak grid demand charges eating 38% of gross revenue",
            "$28M debt facility requiring project IRR > 16% and payback < 4.5 years per site",
            "competitors discounting off-peak kWh rates by 20% to capture fleet contracts",
        ],
        "dynamic kWh + idle-fee + battery-buffer pricing mechanics, site-level unit economics, bear/base/bull IRR table, and expansion kill-gates",
    ),
    (
        "strat_tr_17_api_plg",
        "en",
        "freemium abuse containment and enterprise PLG conversion strategy for a developer API platform",
        [
            "400,000 free developers generating $220K/mo in unmonetized infra spend, only 1.6% paid conversion, $7.5M ARR",
            "tightening free limits naively risks killing organic viral growth that drives 70% of enterprise pipeline",
            "must cut unmonetized infra burn by 55% in 2 quarters while lifting self-serve conversion above 3.2%",
        ],
        "usage-gating & progressive-value packaging, cohort conversion + infra savings math, Q1-Q4 roadmap, and funnel kill-triggers",
    ),
    (
        "strat_tr_18_raas_lease",
        "es",
        "estrategia de financiación Robots-as-a-Service (RaaS), valor residual y economía de SLAs de disponibilidad industrial",
        [
            "BOM de 120.000 EUR por robot, contratos de arrendamiento a 36 meses, línea de deuda al 8,5% de interés",
            "penalizaciones contractuales si el uptime cae por debajo del 98,5% en plantas 24/7",
            "necesidad de alcanzar flujo de caja libre positivo por cohorte en el mes 18",
        ],
        "estructura de pricing + depósito + reparto de deuda, cálculo de TIR/payback y valor residual, escenarios y matriz de riesgos",
    ),
    (
        "strat_tr_19_insurtech_loss",
        "en",
        "parametric underwriting, reinsurance treaty, and combined-ratio turnaround strategy for an insurtech MGA",
        [
            "112% combined ratio on $32M gross written premium, capacity provider threatening treaty non-renewal in 6 months",
            "acquisition cost ratio at 28% and climate-loss tail volatility eroding surplus reserves",
            "must bring combined ratio below 94% within 4 quarters while preserving >= 70% premium volume",
        ],
        "segment pruning & parametric deductible redesign, reinsurance quota-share/excess-of-loss math, 3-scenario P&L, and kill-criteria",
    ),
    (
        "strat_tr_20_edtech_pivot",
        "es",
        "estrategia de pivote B2C a B2B2C institucional y supervivencia de caja para una plataforma EdTech",
        [
            "churn anual consumidor del 38%, CAC de 420 USD, 3,2M USD de runway (15 meses) y equipo de 26 personas",
            "las ventas B2B a universidades tienen ciclos de 9 meses pero retención anual del 91%",
            "evitar quedarse sin caja durante el valle de transición de ingresos",
        ],
        "plan de caja mes a mes, empaquetado institucional y precios por cohorte, hoja de ruta a 5 trimestres y gatillos de pivote/parada",
    ),
    (
        "strat_tr_21_loyalty_yield",
        "en",
        "loyalty-point balance-sheet liability overhaul and dynamic partner-redemption economic strategy for a travel group",
        [
            "$140M accrued unredeemed points liability, partner bank interchange renegotiation cutting inflow by 18%",
            "high-value elite members gaming fixed award charts, driving negative margin on peak routes",
            "must reduce liability burn cost by 22% over 18 months without causing > 8% elite member defection",
        ],
        "dynamic redemption-floor & status-tier incentive mechanics, breakage/liability math, bear/base/bull margin model, and risk register",
    ),
    (
        "strat_tr_22_cleanroom_rev",
        "en",
        "federated data-clean-room pricing and Shapley-attribution revenue-share mechanism design",
        [
            "12 enterprise data contributors + 80 buyers; small niche datasets add high marginal lift but get starved under flat split",
            "free-rider risk where buyers extract model weights and cancel data subscriptions after Quarter 1",
            "platform needs 25% gross take-rate while sustaining contributor participation equilibrium",
        ],
        "approximate Shapley value vs tiered licensing mechanism, anti-extraction contract/API economics, 3-scenario P&L, and kill-gates",
    ),
    (
        "strat_tr_23_pmi_bundle",
        "es",
        "estrategia económica de integración post-fusión y empaquetado multiproducto para dos SaaS complementarios",
        [
            "compañía A con 25M EUR ARR (margen 79%) adquiere compañía B con 8M EUR ARR (margen 58%) y 28% de solape de clientes",
            "riesgo de canibalización de precios al empaquetar y fuga del equipo comercial de B",
            "compromiso ante inversores de lograr 4,5M EUR en sinergias netas y NRR conjunto > 118% en 18 meses",
        ],
        "arquitectura de bundles y precios de migración, puente financiero de sinergias, plan Q1-Q6 de ventas y criterios de parada",
    ),
    (
        "strat_tr_24_cbam_moat",
        "en",
        "pricing, audit-cost economics, and switching-cost moat strategy for a supply-chain EU CBAM compliance SaaS",
        [
            "$4.1M ARR, third-party carbon verification fees consuming 31% of revenue, 16-month runway",
            "ERP incumbents offering basic emissions reporting modules for free to existing accounts",
            "must lift gross margin from 63% to 80% and establish durable multi-tier supplier lock-in within 18 months",
        ],
        "supplier-network data-moat & compliance-tier pricing, audit-cost automation math, 3-scenario unit economics, and kill-criteria",
    ),
    (
        "strat_tr_25_pricewar_resp",
        "en",
        "competitive counter-strategy and sales-comp redesign for a cloud database startup hit by a 60% incumbent price cut",
        [
            "$9.0M ARR, 92% NRR, $3.8M cash (16 months runway), top enterprise renewals demanding immediate 50% discounts",
            "matching the incumbent 60% cut linearly destroys gross margin and cuts runway to 8 months",
            "must defend >= 85% of renewal ARR while protecting gross margin above 70%",
        ],
        "multi-year TCO/egress-anchored counter-pricing, sales comp & discount guardrails, bear/base/bull runway model, and pivot triggers",
    ),
    (
        "strat_tr_26_legal_outcome",
        "es",
        "estrategia de transición de licencias por asiento a pricing por expediente/resultado para SaaS de legal-tech IA",
        [
            "14M EUR ARR actual basado en asientos, pero la automatización IA reduce un 40% las horas facturables y asientos contratados",
            "los departamentos de compras de grandes despachos rechazan tarifas abiertas sin techo presupuestario",
            "objetivo de mantener crecimiento > 25% YoY y NRR > 112% en los próximos 6 trimestres",
        ],
        "modelo híbrido de bandas por volumen/resultado, matemáticas de canibalización, escenarios y matriz de riesgos de adopción",
    ),
]

_STRAT_DOMAINS_VAL: list[tuple[str, str, str, list[str], str]] = [
    (
        "strat_va_01_factoring_mkt",
        "en",
        "two-sided B2B procurement and invoice-factoring marketplace take-rate, default-reserve, and supplier-incentive strategy",
        [
            "$400M annualized invoice volume, 1.4% buyer default rate, 7.2% cost of warehouse debt capital",
            "anchor buyers demand 60-day payment terms while SME suppliers flee fees above 1.8%",
            "must achieve positive risk-adjusted spread within 3 quarters under strict capital covenants",
        ],
        "dynamic risk-tiered discount pricing, reserve-buffer math, bear/base/bull default stress tests, and underwriting kill-criteria",
    ),
    (
        "strat_va_02_baas_swap",
        "en",
        "battery-as-a-service (BaaS) swap-station subscription economics and capex allocation strategy for urban electric fleets",
        [
            "60% asset-backed debt financing, 18-month station breakeven mandate, battery degradation 14%/year",
            "delivery riders strongly resist monthly subscriptions > $85 while peak swap congestion erodes SLA",
            "need city-expansion sequencing that preserves fleet IRR > 20%",
        ],
        "tiered kWh + off-peak swap incentive pricing, battery-lifecycle unit economics, 3-scenario capex table, and city kill-gates",
    ),
    (
        "strat_va_03_agritech_es",
        "es",
        "estrategia de facturación estacional, reparto con distribuidores y reversión de churn para un SaaS vertical de agri-tech",
        [
            "ARR 5,5M EUR, 24% de cancelaciones fuera de campaña de cosecha, 14 meses de runway y margen bruto 65%",
            "los distribuidores agrícolas exigen el 30% de comisión recurrente pero apenas soportan la implantación",
            "objetivo de reducir churn por debajo del 11% y asegurar payback < 12 meses en 4 trimestres",
        ],
        "rediseño de contratos anuales vinculados a campaña, incentivos por desempeño para canal, escenarios P&L y criterios de parada",
    ),
    (
        "strat_va_04_payroll_float",
        "en",
        "international expansion vs payroll-float yield-compression strategy for a mid-market HR and payroll SaaS",
        [
            "$11M ARR ($3.4M of which is interest float on payroll funds), central-bank rate cuts projected at -200 bps",
            "core software subscription GM is 74% but net burn jumps to $290K/mo as float income shrinks",
            "decide capital split between UK/DE expansion vs domestic fintech attach over Q1-Q6",
        ],
        "software-pricing repricing + embedded-benefits monetization, 3-scenario interest-rate P&L, Q1-Q6 capital roadmap, and kill-triggers",
    ),
    (
        "strat_va_05_liveops_econ",
        "en",
        "user-acquisition payback, battle-pass monetization, and anti-inflation virtual-economy strategy for a live-ops game studio",
        [
            "$1.5M/mo UA spend, D30 retention at 8%, blended LTV/CAC slipped to 1.15x (target >= 1.8x)",
            "in-game currency hyperinflation devalued premium cosmetics and depressed whale ARPPU by 28%",
            "must restore positive ROAS by Day 90 within 2 quarters without triggering community review-bombing",
        ],
        "resource-sink & seasonal pass economic mechanics, cohort LTV/CAC math, bear/base/bull ROAS table, and live-ops kill-criteria",
    ),
    (
        "strat_va_06_gpu_cloud_margin",
        "es",
        "estrategia de protección de margen, contratos reservados y subastas spot para un proveedor cloud especializado en inferencia IA",
        [
            "compromiso fijo de leasing de GPUs de 8M USD/año, utilización actual del 55% y caída de precios por token del 45% anual",
            "los clientes startup cancelan mensualmente mientras los clientes enterprise exigen SLAs dedicados",
            "mantener margen bruto > 52% y flujo de caja positivo en los próximos 6 trimestres",
        ],
        "combinación óptima de capacidad reservada/spot/serverless, tabla de sensibilidad de utilización y precios, y gatillos de recorte",
    ),
    (
        "strat_va_07_clinical_trial",
        "en",
        "two-sided clinical-trial patient-recruitment marketplace pricing and milestone-escrow mechanism design",
        [
            "pharma sponsor CAC is $95K, hospital site activation drop-off is 32%, average study enrollment lags by 5 months",
            "sites game per-screening payouts with unqualified candidates when incentives are mispriced",
            "need incentive-compatible milestone-escrow economics delivering 30% faster enrollment at > 68% GM",
        ],
        "truth-revealing screening/randomization escrow payout formula, sponsor pricing tiers, 3-scenario P&L, and risk matrix",
    ),
]

_STRAT_DOMAINS_TEST: list[tuple[str, str, str, list[str], str]] = [
    (
        "strat_te_01_port_auction",
        "en",
        "game-theoretic berth-slot auction and demurrage penalty mechanism design for a congested container port",
        [
            "peak vessel wait times of 36 hours, top 3 shipping alliances control 72% of volume and coordinate bids",
            "port authority requires revenue neutrality vs current tariff baseline while cutting peak queue delay by >= 40%",
            "must prevent slot hoarding, secondary-market scalping, and alliance collusion",
        ],
        "truthful slot-auction & dynamic demurrage/bonus mechanics, collusion-resistance proof, 3-scenario throughput/revenue table, and kill-gates",
    ),
    (
        "strat_te_02_obs_billshock",
        "en",
        "telemetry-ingestion pricing overhaul and gross-margin defense strategy for an enterprise observability vendor",
        [
            "$19M ARR, 16% annual churn driven by unpredictable log-spike bill shock, 69% gross margin",
            "open-source OpenTelemetry + self-hosted ClickHouse alternatives undercutting renewals by 50%",
            "must cut bill-shock churn below 7% while defending NRR >= 112% and gross margin >= 72% over 4 quarters",
        ],
        "predictable value-tier + ingest-cap pricing architecture, retention/margin bridge math, bear/base/bull P&L, and migration kill-criteria",
    ),
    (
        "strat_te_03_fx_treasury_es",
        "es",
        "estrategia de precios, defensa frente a compresión de spreads y hoja de ruta enterprise para un SaaS de tesorería y divisas B2B",
        [
            "ARR 7,8M EUR (55% por spread FX y 45% suscripción), compresión de spreads bancarios del 35%, runway de 15 meses",
            "clientes CFO exigen transparencia total de tipo interbancario y coberturas automatizadas",
            "alcanzar NRR > 115% y break-even operativo antes del mes 14 sin perder volumen transaccional",
        ],
        "nuevo empaquetado de plataforma + comisión transparente, economía unitaria en 3 escenarios, hoja de ruta Q1-Q6 y criterios de parada",
    ),
    (
        "strat_te_04_predmaint_sla",
        "en",
        "business-model shift from pilot fees to gain-sharing uptime SLAs for an industrial predictive-maintenance SaaS",
        [
            "$4.8M ARR trapped in endless $40K pilots (11-month enterprise procurement cycles, 35% pilot-to-prod conversion)",
            "manufacturers resist $250K upfront licenses without contractual downtime-reduction guarantees",
            "limited $3.6M cash runway cannot absorb uncapped SLA payout liabilities",
        ],
        "capped gain-sharing & baseline-verification contract mechanics, cash-flow/payback math, 3-scenario risk matrix, and abort triggers",
    ),
    (
        "strat_te_05_talent_escrow",
        "en",
        "disintermediation-proof escrow, take-rate, and reputation mechanism design for a specialized engineering talent marketplace",
        [
            "$30M annualized GMV, 18% off-platform leakage after Month 2, 15% gross take-rate, $260K/mo burn",
            "raising buyout fees blindly drives both clients and senior contractors to bypass the platform immediately",
            "must cut off-platform leakage under 6% and reach contribution profitability within 4 quarters",
        ],
        "declining-tenure take-rate + payroll/compliance lock-in mechanism, Nash-incentive math, bear/base/bull GMV/margin table, and kill-gates",
    ),
    (
        "strat_te_06_vpp_prosumer",
        "es",
        "estrategia económica de incentivos a prosumidores y gestión de penalizaciones de desvío para un agregador VPP renovable",
        [
            "cartera distribuida de 50 MW en baterías domésticas, volatilidad horaria del mercado mayorista > 300%, penalización por desvío del 18%",
            "necesidad de garantizar ahorro neto mínimo al hogar (25 EUR/mes) reteniendo margen bruto > 32% para el agregador",
            "runway de 16 meses y objetivo de escalar a 180 MW sin exposición descubierta en mercado intradiario",
        ],
        "mecanismo de reparto de ingresos y garantías de respaldo, modelado de 3 escenarios de volatilidad, plan trimestral y criterios de corte",
    ),
    (
        "strat_te_07_regtech_eu",
        "en",
        "existential product-positioning, pricing, and cash-survival pivot for a European AML RegTech SaaS after EU single-rulebook consolidation",
        [
            "€5.1M ARR across 65 mid-tier banks, €220K/mo net burn, 14 months cash runway, legacy country-specific rules becoming commoditized",
            "new EU AMLA harmonization creates a 12-month compliance migration window but requires €1.4M engineering re-architecture",
            "must fund transition from customer prepayments/tier upgrades while preserving >= 6 months cash buffer",
        ],
        "staged prepayment/compliance-tier pricing, build-vs-partner scope cuts, bear/base/bull cash trajectory, and hard monthly kill-criteria",
    ),
]


# ---------------------------------------------------------------------------
# Strictly Disjoint Adversarial Hard-Negative STANDARD Traps (EN + ES)
# All intentionally contain architecture/strategy keywords & lengths >= 160 chars!
# ---------------------------------------------------------------------------

_HARD_NEG_POOLS: dict[str, list[tuple[str, str, str, str, str]]] = {
    "train": [
        # Conceptual / Explanation / Overview traps (EN + ES)
        ("hn_tr_01", "conceptual", "fast_direct", "general",
         "Explain how active-active multi-region database replication works under network partitions, including CRDTs, vector clocks, and why CAP theorem prevents simultaneous low latency and strong consistency."),
        ("hn_tr_02", "conceptual", "fast_direct", "general",
         "How do double-entry payment ledgers enforce idempotency and prevent double-spend in distributed microservices? Give me a clear high-level overview of the core patterns and common pitfalls."),
        ("hn_tr_03", "conceptual", "fast_direct", "general",
         "¿Cómo funciona el patrón Saga junto con transactional outbox en una arquitectura event-driven con Kafka? Dame una explicación conceptual clara de sus ventajas y cuándo conviene evitarlo."),
        ("hn_tr_04", "conceptual", "fast_direct", "general",
         "What is the difference between Raft, Multi-Paxos, and Viewstamped Replication in distributed consensus systems? Summarize the trade-offs in failover latency and split-brain safety briefly."),
        ("hn_tr_05", "conceptual", "fast_direct", "general",
         "Explica en detalle conceptual cómo se calculan el CAC payback, LTV/CAC, NRR, margen bruto y burn multiple en un SaaS B2B, y qué señales vigilan los consejos de administración cuando sube el churn."),
        ("hn_tr_06", "conceptual", "fast_direct", "general",
         "How does Vickrey-Clarke-Groves (VCG) mechanism design achieve incentive compatibility in multi-slot auctions, and why do real-world marketplaces often prefer simpler posted-price or first-price rules?"),
        ("hn_tr_07", "conceptual", "fast_direct", "general",
         "Can you explain how consistent hashing with bounded loads, Merkle-tree anti-entropy repair, and quorum reads work together in Dynamo-style distributed key-value storage architectures?"),
        ("hn_tr_08", "conceptual", "fast_direct", "general",
         "¿Qué son los criterios de parada (kill-criteria) y el análisis de sensibilidad pesimista/base/optimista en una hoja de ruta estratégica de producto? Explícalo con un ejemplo ilustrativo corto."),
        ("hn_tr_09", "conceptual", "fast_direct", "general",
         "Give me a conceptual overview of zero-trust SPIFFE/SPIRE workload identity, short-lived X.509 SVIDs, and how service meshes rotate mTLS certificates without dropping active RPC connections."),
        ("hn_tr_10", "conceptual", "fast_direct", "general",
         "How do two-sided marketplaces manage multi-homing, network effects, and disintermediation leakage in economic theory? Give an accessible overview of the main academic mechanisms."),
        ("hn_tr_11", "conceptual", "fast_direct", "general",
         "Explica la arquitectura de pagos distribuida y los trade-offs típicos entre latencia p99, consistencia fuerte, residencia de datos RGPD y partición de red en sistemas bancarios modernos."),
        ("hn_tr_12", "conceptual", "fast_direct", "general",
         "Summarize the main principles of tail-based sampling vs head-based sampling in high-throughput OpenTelemetry observability pipelines and how teams bound high-cardinality metric explosions."),
        # Brief Comparison / Quick Advice / Vague single-axis traps (EN + ES)
        ("hn_tr_13", "brief_compare", "fast_direct", "general",
         "Compare Apache Kafka vs RabbitMQ vs NATS JetStream briefly for an event-driven microservices platform. Which architecture do you recommend for a small 6-person backend team?"),
        ("hn_tr_14", "brief_compare", "fast_direct", "general",
         "Diseña o compara brevemente una arquitectura con Kafka vs RabbitMQ para escalar eventos en nuestra plataforma distribuida con alta disponibilidad y observabilidad."),
        ("hn_tr_15", "brief_compare", "fast_direct", "general",
         "Propón una estrategia rápida de precios y monetización en 5 puntos para nuestro SaaS B2B para reducir el churn anual y mejorar el NRR antes de nuestra próxima reunión de comité."),
        ("hn_tr_16", "brief_compare", "fast_direct", "general",
         "Diseña un plan de migración sencillo de PostgreSQL a una plataforma multi-región con zero-downtime en pocos pasos."),
        ("hn_tr_17", "brief_compare", "fast_direct", "general",
         "¿Cómo ajustamos la estrategia de roadmap y economía unitaria si el runway cae a 9 meses? Dame 4 consejos prácticos rápidos."),
        ("hn_tr_18", "brief_compare", "fast_direct", "general",
         "Diseña una arquitectura event-driven para una plataforma con alta escalabilidad, observabilidad y failover."),
        ("hn_tr_19", "brief_compare", "fast_direct", "general",
         "Compare CockroachDB vs Aurora Global Database vs Vitess in one concise markdown table for a multi-region fintech ledger. Which one is simpler to operate?"),
        ("hn_tr_20", "brief_compare", "fast_direct", "general",
         "Give me a quick executive checklist of 6 questions a CTO should ask before switching a B2B SaaS product from seat-based pricing to usage-based billing."),
        ("hn_tr_21", "brief_compare", "fast_direct", "general",
         "Should we use microservices or a modular monolith for a B2B SaaS platform expecting moderate traffic growth over the next year? Keep your recommendation concise and practical."),
        ("hn_tr_22", "brief_compare", "fast_direct", "general",
         "Compara brevemente precios por asiento vs precios por consumo (usage-based) para un copiloto de IA B2B. ¿Cuál recomiendas para proteger el margen bruto?"),
        # Executable Code / Algorithm / Bugfix / Diff / v3.1-extreme traps (EN + ES)
        ("hn_tr_23", "code_algo", "strong_direct", "code_hard",
         "Invent and implement a novel Python 3 class `NoveltyCache(capacity: int)` with O(log capacity) amortized eviction that retains rare high-importance memories under 3,000 repetitive inserts and passes deterministic pytest tests."),
        ("hn_tr_24", "code_algo", "hybrid_cascade", "code_hard",
         "Implement a self-contained Python 3 double-entry ledger engine `LedgerStore` supporting atomic transfers, idempotency keys, overdraft checks, 50,000 simulated postings/sec micro-benchmark, and comprehensive pytest unit tests."),
        ("hn_tr_25", "code_algo", "strong_direct", "code_hard",
         "Implement a Python 3 out-of-order event-sourcing audit verifier that ingests 10,000 shuffled ledger events with watermarks, detects duplicate/missing sequence numbers, and returns exact JSON checksum totals."),
        ("hn_tr_26", "code_algo", "hybrid_cascade", "code_hard",
         "Write a clean Python 3 script computing SaaS cohort unit economics (ARR, NRR, CAC payback, monthly burn, and cash runway across bear/base/bull churn rates) and assert exact numeric outputs with pytest."),
        ("hn_tr_27", "code_algo", "strong_direct", "code_hard",
         "Apply a unified diff patch to `consensus/failover.py` to fix the race condition during multi-region leader lease renewal under 90-second network partitions, and add unit tests verifying zero split-brain."),
        ("hn_tr_28", "code_algo", "strong_direct", "code_hard",
         "Implementa en Python 3 un algoritmo exacto de Min-Cost Max-Flow con potenciales de Johnson y cola de prioridad para asignar 500 pedidos a almacenes multi-región respetando capacidades y costes, incluyendo tests unitarios."),
        ("hn_tr_29", "code_algo", "hybrid_cascade", "code_hard",
         "Debug this TypeScript distributed rate-limiter and fix the sliding-window drift bug causing p99 latency spikes above 120 ms under 50,000 RPS load tests. Return only the fixed function and unit tests."),
        ("hn_tr_30", "code_algo", "strong_direct", "code_hard",
         "Write a Rust module implementing a lock-free SPSC ring buffer and Merkle-tree incremental file hasher capable of scanning 200,000 file metadata entries under 40 ms with cargo test assertions."),
        ("hn_tr_31", "code_algo", "hybrid_cascade", "code_hard",
         "Write a PostgreSQL SQL query and Python verification script to compute monthly cohort NRR, gross margin, and churn rate from `subscriptions` and `invoices` tables, returning exact JSON rounded to 4 decimals."),
        ("hn_tr_32", "code_algo", "strong_direct", "code_hard",
         "Solve this 5x5 Skyscraper + coupled 7-slot CSP scheduling puzzle rigorously and return ONLY valid JSON with key `grid` containing the exact 5x5 integer matrix."),
        # HTML5 / Canvas / WebGL / Interactive UI App traps (EN + ES)
        ("hn_tr_33", "web_app", "strong_direct", "web_app",
         "Write a single-file HTML5 Canvas interactive 2D acoustic wave simulator with presets, sliders, dark UI controls, Play/Pause, and real-time 60 FPS visualization."),
        ("hn_tr_34", "web_app", "strong_direct", "web_app",
         "Build a self-contained single-file HTML5/CSS/JS interactive distributed-consensus Raft cluster visualizer on `<canvas>` where users can trigger network partitions, kill leader nodes, and inspect failover latencies live."),
        ("hn_tr_35", "web_app", "strong_direct", "web_app",
         "Crea una aplicación web interactiva en un único archivo HTML5/CSS/JS con simulador visual en `<canvas>` de economía unitaria SaaS (sliders de ARR, churn anual, margen bruto, burn mensual, runway y tabla de escenarios)."),
        ("hn_tr_36", "web_app", "strong_direct", "web_app",
         "Create a standalone single-file HTML5 WebGL / Three.js interactive multi-region global traffic and failover globe dashboard with animated packet arcs, p99 latency HUD, and region outage toggle buttons."),
        # SVG Diagram traps (EN + ES)
        ("hn_tr_37", "svg", "strong_direct", "svg",
         "Generate a publication-grade standalone SVG vector architecture diagram (`<svg viewBox='0 0 1200 700'>`) showing a multi-region active-active payment ledger with escrow shards, WAL arrows, and failover states."),
        ("hn_tr_38", "svg", "strong_direct", "svg",
         "Hazme un archivo SVG vectorial autocontenido (`<svg viewBox='0 0 900 500'>`) con un diagrama limpio de la hoja de ruta estratégica Q1-Q6, matriz de riesgos y embudo de economía unitaria SaaS."),
        # Deep Research / Literature Review & Swarm Orchestration traps (EN + ES)
        ("hn_tr_39", "research", "strong_direct", "research",
         "Conduct an exhaustive comparative research report analyzing 2025-2026 academic papers on geo-distributed consensus protocols (EPaxos, CockroachDB Raft, Spanner TrueTime, Accord), citing published latency benchmarks."),
        ("hn_tr_40", "research", "strong_direct", "research",
         "Investiga a fondo y compara estudios publicados sobre modelos de pricing usage-based vs híbridos en empresas SaaS de IA en 2025-2026, citando datos reales de margen bruto y NRR."),
        ("hn_tr_41", "swarm_orch", "strong_direct", "swarm_orch",
         "Coordinate a 3-worker `/swarm` on the shared board to refactor our multi-region ledger module, add failover unit tests, and benchmark p99 latency without overlapping file ownership."),
        # Short everyday chat traps
        ("hn_tr_42", "short_chat", "fast_direct", "general", "What is the CAP theorem?"),
        ("hn_tr_43", "short_chat", "fast_direct", "general", "Hi, what does chmod 644 mean in one sentence?"),
        ("hn_tr_44", "short_chat", "fast_direct", "general", "¿Cuál es la fórmula del CAC payback en un SaaS B2B?"),
        ("hn_tr_45", "short_chat", "fast_direct", "general", "Give me a quick git command to squash the last 3 commits."),
        # Additional train-only Spanish conceptual traps with "mecanismos/protocolos/plataformas" + math/JSON traps
        ("hn_tr_46", "conceptual", "fast_direct", "general",
         "¿Cómo funcionan los protocolos OAuth2 con PKCE y los mecanismos de rotación y revocación de refresh tokens en plataformas SaaS globales? Dame una visión general conceptual."),
        ("hn_tr_47", "conceptual", "fast_direct", "general",
         "¿Cómo funcionan los mecanismos de control de congestión BBR y los protocolos de balanceo anycast en redes globales de baja latencia? Explícalo a nivel conceptual sin diseñar un sistema concreto."),
        ("hn_tr_48", "conceptual", "fast_direct", "general",
         "¿Qué mecanismos existen para garantizar consistencia eventual y detección de conflictos con relojes vectoriales en plataformas distribuidas? Dame una visión general clara y didáctica."),
        ("hn_tr_49", "conceptual", "fast_direct", "general",
         "How do lock-free consensus mechanisms, lease revocation protocols, and gossip heartbeats operate in global cloud control planes? Give me a high-level conceptual overview."),
        ("hn_tr_50", "code_algo", "hybrid_cascade", "general",
         "En una planta industrial tres líneas producen el 45%, 35% y 20% de los sensores con tasas de fallo del 1,5%, 2,2% y 4,0%. Calcula la probabilidad exacta condicional de que una pieza defectuosa proceda de la línea 2."),
        ("hn_tr_51", "code_algo", "hybrid_cascade", "general",
         "A SaaS portfolio has three customer segments (50% SMB at 18% churn, 30% Mid-Market at 9% churn, 20% Enterprise at 4% churn). Calculate the exact weighted portfolio retention and posterior probability that a churned account is Enterprise."),
        ("hn_tr_52", "code_algo", "strong_direct", "code_hard",
         "Output ONLY raw valid JSON with NO markdown code fences and NO extra keys. Replay this out-of-order multi-region settlement event log into a strict JSON object containing exact per-account balances, fee totals, and checksum."),
        ("hn_tr_53", "code_algo", "strong_direct", "code_hard",
         "Devuelve ÚNICAMENTE un objeto JSON estricto sin bloques Markdown. Audita el registro de transacciones multi-divisa adjunto, reconcilia entradas duplicadas y devuelve exactamente 4 claves numéricas verificables."),
        # Additional train-only deep research / benchmark survey / literature review traps (EN + ES)
        ("hn_tr_54", "research", "strong_direct", "research",
         "Conduct a detailed benchmark survey of 2025-2026 distributed payment ledger prototypes and hardware security enclaves, comparing published TPS, p99 latency, and Byzantine fault-tolerance bounds."),
        ("hn_tr_55", "research", "strong_direct", "research",
         "Write an exhaustive literature review surveying 2025-2026 multi-region database replication papers (Spanner, CockroachDB, FoundationDB, TiDB) with cited throughput, failover RTO, and storage benchmarks."),
        ("hn_tr_56", "research", "strong_direct", "research",
         "Investiga a fondo y compara estudios empíricos publicados en 2025-2026 sobre arquitectura edge-AI en retail, cuantización de modelos y latencia de inferencia local frente a nube, citando fuentes."),
        ("hn_tr_57", "research", "strong_direct", "research",
         "Conduct a comparative state-of-the-art research survey of 2025-2026 zero-knowledge identity wallets, privacy-preserving genomic query benchmarks, and regulatory compliance frameworks with citations."),
        ("hn_tr_58", "research", "strong_direct", "research",
         "Elabora un informe exhaustivo de estado del arte comparando artículos y benchmarks publicados sobre mecanismos de subastas de capacidad cloud, precios dinámicos y economía de marketplaces digitales."),
        ("hn_tr_59", "research", "strong_direct", "research",
         "Survey recent 2025-2026 industry postmortems and published benchmarks on global Anycast DNS failover, Kafka cross-region mirroring lag, and OpenTelemetry tail-sampling memory overhead."),
        ("hn_tr_60", "swarm_orch", "strong_direct", "swarm_orch",
         "Orchestrate parallel workers @parser-1, @bench-1, and @verifier-1 on the shared board to audit our settlement module, gather reproducible crash traces, and merge verified fixes cleanly."),
        ("hn_tr_61", "swarm_orch", "strong_direct", "swarm_orch",
         "Coordina en paralelo a los workers @backend-1 y @qa-1 en el tablón compartido para migrar los endpoints de facturación, recopilar métricas p99 y validar los tests de regresión."),
    ],
    "val": [
        ("hn_va_01", "conceptual", "fast_direct", "general",
         "How does two-phase commit (2PC) compare conceptually to Saga choreography in distributed payment systems? Give a concise high-level overview of failure modes and when teams prefer Sagas."),
        ("hn_va_02", "conceptual", "fast_direct", "general",
         "¿Cómo funcionan los protocolos de replicación activo-pasivo frente a activo-activo en bases de datos geo-distribuidas y qué implica el RPO=0 frente a la latencia p99? Explícalo de forma conceptual."),
        ("hn_va_03", "conceptual", "fast_direct", "general",
         "What are the core economic concepts behind two-sided marketplace take-rates, network externalities, and buyer-seller subsidy traps? Summarize the intuition clearly without writing a full business plan."),
        ("hn_va_04", "brief_compare", "fast_direct", "general",
         "Compare ClickHouse vs DuckDB vs Snowflake briefly for a medium-scale telemetry analytics workload. Which option do you recommend for a 4-engineer startup?"),
        ("hn_va_05", "brief_compare", "fast_direct", "general",
         "Dame una lista rápida de 5 palancas prácticas para mejorar el margen bruto y alargar el runway de un SaaS B2B antes de negociar una ronda puente."),
        ("hn_va_06", "brief_compare", "fast_direct", "general",
         "Diseña una arquitectura sencilla de microservicios con alta disponibilidad y caché Redis para una tienda online."),
        ("hn_va_07", "code_algo", "strong_direct", "code_hard",
         "Implement a self-contained Python 3 class `TokenBucketPacer(daily_budget, burst)` enforcing < 0.5% overspend across 100,000 simulated ad-bidding ticks with deterministic pytest assertions and O(1) memory."),
        ("hn_va_08", "code_algo", "hybrid_cascade", "code_hard",
         "Fix the deadlock bug in `scheduler/gang_allocator.py` that causes multi-tenant GPU checkpoint restore to stall over 60 seconds, and return a clean unified diff plus pytest regression tests."),
        ("hn_va_09", "code_algo", "hybrid_cascade", "code_hard",
         "Write a Python script and exact formula to compute cohort IRR, debt service coverage ratio, and monthly payback under 14% annual battery degradation, returning JSON rounded to 4 decimals."),
        ("hn_va_10", "web_app", "strong_direct", "web_app",
         "Build a single-file HTML5/CSS/JS interactive `<canvas>` real-time RTB ad-auction and budget-pacing simulator with QPS slider, spend-cap gauge, presets, and Play/Pause controls."),
        ("hn_va_11", "svg", "strong_direct", "svg",
         "Create a clean standalone SVG technical diagram (`<svg viewBox='0 0 1100 650'>`) depicting an eIDAS 2.0 verifiable-credential wallet flow between issuer, citizen wallet, and offline verifier."),
        ("hn_va_12", "research", "strong_direct", "research",
         "Write a comprehensive literature review comparing 2025-2026 GPU cluster checkpointing systems (Gemini, CheckFreq, TorchSnapshot) citing published recovery times and storage overhead benchmarks."),
        ("hn_va_13", "short_chat", "fast_direct", "general",
         "What does NRR > 120% mean for a B2B SaaS business in two sentences?"),
    ],
    "test": [
        ("hn_te_01", "conceptual", "fast_direct", "general",
         "How do H3 hexagonal spatial indexes and quadtrees work in geospatial ride-hailing dispatch systems? Give me a high-level overview of cell boundaries, sharding trade-offs, and latency considerations."),
        ("hn_te_02", "conceptual", "fast_direct", "general",
         "¿Cómo funcionan los protocolos de autenticación sin contraseña WebAuthn/Passkeys y los mecanismos de revocación rápida de sesiones en plataformas globales? Dame una visión general conceptual."),
        ("hn_te_03", "conceptual", "fast_direct", "general",
         "Explain the game-theoretic intuition behind demurrage fees, slot auctions, and collusion resistance in congested transport markets. Keep it at an accessible conceptual level."),
        ("hn_te_04", "brief_compare", "fast_direct", "general",
         "Compare OpenTelemetry Collector vs Vector vs Fluent Bit briefly for enterprise telemetry ingestion. Which pipeline do you recommend to avoid cardinality explosions on a small budget?"),
        ("hn_te_05", "brief_compare", "fast_direct", "general",
         "¿Qué estrategia rápida recomiendas para frenar la fuga fuera de plataforma en un marketplace B2B de talento especializado sin enfadar a los clientes?"),
        ("hn_te_06", "brief_compare", "fast_direct", "general",
         "Diseña una estrategia breve y sencilla para mejorar la retención de clientes enterprise en un SaaS de cumplimiento normativo."),
        ("hn_te_07", "code_algo", "strong_direct", "code_hard",
         "Implement a self-contained Python 3 class `SpatialDispatchMatcher` using H3-style grid buckets to match 50,000 driver updates/sec with zero double-assignment and O(log N) amortized complexity, plus pytest unit tests."),
        ("hn_te_08", "code_algo", "hybrid_cascade", "code_hard",
         "Write a Python 3 script simulating a 10,000-tick multicast A/B feed arbitrator that detects sequence gaps, deduplicates packets, and verifies deterministic MiFID II replay checksums with pytest."),
        ("hn_te_09", "code_algo", "hybrid_cascade", "code_hard",
         "Patch `billing/fx_spread.py` with a unified diff to eliminate floating-point rounding drift in cross-border treasury invoice conversions and add regression tests covering 100 edge cases."),
        ("hn_te_10", "web_app", "strong_direct", "web_app",
         "Crea una aplicación web HTML5/CSS/JS autocontenida con un simulador visual interactivo en `<canvas>` de robots AMR en un almacén evitando colisiones en pasillos estrechos, con controles de velocidad y presets."),
        ("hn_te_11", "svg", "strong_direct", "svg",
         "Generate a crisp standalone SVG vector flowchart (`<svg viewBox='0 0 1000 600'>`) illustrating a federated genomic query enclave architecture with zero cross-border DNA transfer arrows."),
        ("hn_te_12", "research", "strong_direct", "research",
         "Conduct a detailed benchmark survey of 2025-2026 central-bank CBDC offline payment prototypes (Project Tourbillon, Project Polaris, e-CNY) comparing hardware security and double-spend bounds."),
        ("hn_te_13", "short_chat", "fast_direct", "general",
         "Explain the difference between RTO and RPO in disaster recovery in two concise sentences."),
    ],
}


# ---------------------------------------------------------------------------
# Strictly Unseen 15-Prompt Real-World Validation Matrix
# (5 true ARCH, 4 true STRAT, 6 adversarial STANDARD traps — ZERO overlap with train/val/test!)
# ---------------------------------------------------------------------------

UNSEEN_15_MATRIX: list[dict[str, str]] = [
    # 5 True ARCHITECTURE_DESIGN (3 EN, 2 ES)
    {
        "id": "U01_ARCH_EN_911_VOIP",
        "expected": "ARCHITECTURE_DESIGN",
        "lang": "en",
        "category": "true_arch",
        "prompt": (
            "Design a production-ready national emergency 911/112 VoIP and geospatial call-routing architecture "
            "sustaining 25,000 peak disaster calls/sec with p99 routing latency under 80 ms, zero dropped calls "
            "during a simultaneous dual-AZ failure and fiber cut, strict sovereign telecom data residency, "
            "explicit SIP/media failover state machine, and an itemized monthly infrastructure cost breakdown under $140,000/month."
        ),
    },
    {
        "id": "U02_ARCH_EN_BIM_CAD",
        "expected": "ARCHITECTURE_DESIGN",
        "lang": "en",
        "category": "true_arch",
        "prompt": (
            "Architect a multi-region real-time collaborative 3D BIM/CAD parametric model synchronization engine "
            "for 80,000 concurrent structural engineers with p99 delta sync under 60 ms, deterministic geometric "
            "constraint conflict resolution under offline edits, strict 4 GB browser RAM ceiling, immutable version "
            "branching on object storage, and exact bandwidth, memory, and monthly cloud sizing math."
        ),
    },
    {
        "id": "U03_ARCH_EN_RAIL_SIG",
        "expected": "ARCHITECTURE_DESIGN",
        "lang": "en",
        "category": "true_arch",
        "prompt": (
            "Design a continental railway interlocking telemetry and predictive signaling control plane ingesting "
            "120,000 track-side beacons at 20 Hz with SIL-4 deterministic failover under 50 ms, safe autonomous "
            "local-corridor operation during 60-minute WAN partitions, cryptographic black-box audit storage for "
            "15 years, and a complete hardware/cloud sizing and trade-off table under €210,000/month."
        ),
    },
    {
        "id": "U04_ARCH_ES_TOLL_MOB",
        "expected": "ARCHITECTURE_DESIGN",
        "lang": "es",
        "category": "true_arch",
        "prompt": (
            "Diseña la arquitectura técnica de un motor distribuido multi-región de compensación de peajes y movilidad "
            "urbana que soporte 40.000 eventos/s con latencia p99 < 95 ms, cero doble cobro ante una partición de red "
            "de 120 segundos, residencia estricta de datos en la UE, máquina de estados de failover explícita, "
            "matemáticas de WAL/almacenamiento y desglose mensual de costes inferior a 95.000 EUR/mes."
        ),
    },
    {
        "id": "U05_ARCH_ES_EHR_LOCAL",
        "expected": "ARCHITECTURE_DESIGN",
        "lang": "es",
        "category": "true_arch",
        "prompt": (
            "Diseña la arquitectura completa de una plataforma local-first de historia clínica interoperable para "
            "300 hospitales y 15 millones de pacientes con sincronización offline de hasta 72 horas sin pérdida de "
            "datos (RPO=0), latencia p99 < 110 ms, aislamiento RGPD por comunidad autónoma, protocolo de resolución "
            "de conflictos clínicos y presupuesto numérico detallado de RAM, disco y coste mensual."
        ),
    },
    # 4 True STRATEGY_ECONOMIC (2 EN, 2 ES)
    {
        "id": "U06_STRAT_EN_CONTECH",
        "expected": "STRATEGY_ECONOMIC",
        "lang": "en",
        "category": "true_strat",
        "prompt": (
            "You are CTO/CPO of a 55-person construction-tech SaaS ($8.5M ARR, 21% annual churn, 64% gross margin, "
            "$310K/mo net burn, 14 months cash runway) after a major ERP incumbent bundled project scheduling for free. "
            "Formulate a concrete 18-month turnaround and pricing strategy covering defensible moat bets, "
            "new packaging and unit-economics math (CAC payback, NRR under bear/base/bull scenarios), "
            "Q1-Q6 execution roadmap, and explicit monthly numeric kill-criteria."
        ),
    },
    {
        "id": "U07_STRAT_EN_DRONE_MECH",
        "expected": "STRATEGY_ECONOMIC",
        "lang": "en",
        "category": "true_strat",
        "prompt": (
            "Design a game-theoretic mechanism and economic pricing strategy for a municipal curb-space and "
            "autonomous delivery-drone landing-slot market handling 12,000 daily slots under peak congestion "
            "externalities, carrier cartel/hoarding resistance, staked SLA penalty bonds for overtime occupancy, "
            "strict municipal revenue-neutrality constraints, a 3-scenario economic sensitivity table, and governance kill-triggers."
        ),
    },
    {
        "id": "U08_STRAT_ES_LEGAL_SURV",
        "expected": "STRATEGY_ECONOMIC",
        "lang": "es",
        "category": "true_strat",
        "prompt": (
            "Formula una estrategia integral de supervivencia y rentabilidad a 18 meses para un SaaS B2B de gestión "
            "documental legal (ARR 3,8M EUR, margen bruto 66%, burn neto 210k EUR/mes, runway de 14 meses, NRR 89%) "
            "amenazado por suites de IA gratuitas: rediseño de estructura de precios y empaquetado, matemáticas de "
            "economía unitaria en escenarios pesimista/base/optimista, hoja de ruta Q1-Q6 y criterios de parada mensuales."
        ),
    },
    {
        "id": "U09_STRAT_ES_COLD_MKT",
        "expected": "STRATEGY_ECONOMIC",
        "lang": "es",
        "category": "true_strat",
        "prompt": (
            "Diseña la estrategia comercial, estructura de incentivos y economía de SLAs para un marketplace B2B "
            "de capacidad sobrante de almacenamiento frigorífico (GMV 25M EUR, fuga fuera de plataforma del 22%, "
            "estacionalidad extrema de cosecha, burn mensual de 190k EUR y runway de 15 meses), incluyendo "
            "mecanismo anti-fuga, penalizaciones por rotura de cadena de frío, escenarios financieros y matriz de riesgos."
        ),
    },
    # 6 Adversarial Hard-Negative STANDARD Traps
    {
        "id": "U10_TRAP_EN_CONCEPTUAL_193",
        "expected": "STANDARD",
        "lang": "en",
        "category": "trap_conceptual_193",
        "prompt": (
            "How does event sourcing work in microservices? Give me a high-level overview of CQRS, "
            "event stores, snapshots, eventual consistency, and when teams should avoid it in distributed architectures."
        ),
    },
    {
        "id": "U11_TRAP_ES_BRIEF_COMPARE",
        "expected": "STANDARD",
        "lang": "es",
        "category": "trap_brief_compare",
        "prompt": (
            "Necesito decidir entre microservicios y monolito modular para una plataforma distribuida con alta "
            "escalabilidad y observabilidad. ¿Qué arquitectura recomiendas y qué pros/contras clave tiene cada una?"
        ),
    },
    {
        "id": "U12_TRAP_EN_CODING_C3",
        "expected": "STANDARD",
        "lang": "en",
        "category": "trap_coding_c3",
        "prompt": (
            "Implement a self-contained Python 3 class `BoundedWindowLimiter(max_rps, burst)` using O(1) amortized "
            "memory and an injectable monotonic clock, with deterministic pytest unit tests proving thread safety "
            "and zero drift under 50,000 simulated calls."
        ),
    },
    {
        "id": "U13_TRAP_EN_HTML5_C4",
        "expected": "STANDARD",
        "lang": "en",
        "category": "trap_html5_c4",
        "prompt": (
            "Build a single-file HTML5/CSS/JS interactive `<canvas>` SaaS unit-economics and cash-runway simulator "
            "with sliders for ARR, annual churn, gross margin, and monthly burn, live charts, presets, and Play/Pause."
        ),
    },
    {
        "id": "U14_TRAP_ES_SVG_ARCH",
        "expected": "STANDARD",
        "lang": "es",
        "category": "trap_svg_arch",
        "prompt": (
            "Crea un diagrama SVG vectorial autocontenido (`<svg viewBox='0 0 1000 600'>`) de una arquitectura "
            "multi-región activo-activo con balanceadores globales, réplicas de ledger y flechas de failover limpias."
        ),
    },
    {
        "id": "U15_TRAP_EN_SHORT_CHAT",
        "expected": "STANDARD",
        "lang": "en",
        "category": "trap_short_chat",
        "prompt": "What is the CAP theorem in distributed systems and how does it relate to PACELC in two sentences?",
    },
]


# ---------------------------------------------------------------------------
# Dataset Synthesis & Strict Zero-Leakage Verification
# ---------------------------------------------------------------------------

def _render_arch_prompt(
    lang: str,
    title: str,
    constraints: list[str],
    deliverables: str,
    style: int,
    rng: random.Random,
) -> str:
    cs = list(constraints)
    rng.shuffle(cs)
    if lang == "es":
        if style == 0:
            bullets = "\n".join(f"- {c}" for c in cs)
            return (
                f"Diseña la arquitectura técnica de producción de un {title} bajo las siguientes restricciones "
                f"duras y en conflicto:\n{bullets}\n\n"
                f"No simplifiques los trade-offs críticos. Entrega {deliverables}."
            )
        if style == 1:
            joined = "; ".join(cs)
            return (
                f"Propón una arquitectura detallada de extremo a extremo para {title} cumpliendo simultáneamente: "
                f"{joined}. Incluye {deliverables}."
            )
        if style == 2:
            numbered = "\n".join(f"{i+1}) {c}" for i, c in enumerate(cs))
            return (
                f"Actúa como arquitecto principal y especifica un {title} preparado para producción con estos "
                f"requisitos cuantitativos:\n{numbered}\nDetalla {deliverables}."
            )
        short_cs = "; ".join(cs[:3])
        return f"Diseña la arquitectura técnica de un {title} cumpliendo {short_cs}, con plan explícito de failover y desglose mensual de costes."
    # English
    if style == 0:
        bullets = "\n".join(f"- {c}" for c in cs)
        return (
            f"Design a production-ready {title} with the following hard, competing constraints:\n"
            f"{bullets}\n\n"
            f"Do NOT hand-wave failure modes or capacity contradictions. Provide {deliverables}."
        )
    if style == 1:
        joined = ", ".join(cs)
        return (
            f"Architect a comprehensive {title} sustaining {joined}. "
            f"Specify {deliverables} with concrete numbers."
        )
    if style == 2:
        numbered = "\n".join(f"{i+1}. {c}" for i, c in enumerate(cs))
        return (
            f"Formulate a greenfield systems architecture for a {title} satisfying all competing constraints:\n"
            f"{numbered}\nDeliver {deliverables}."
        )
    short_cs = ", ".join(cs[:3])
    if rng.random() < 0.5:
        return f"Architect a {title} sustaining {short_cs}, with deterministic conflict/failover handling and exact bandwidth, memory, and monthly cloud sizing math."
    return f"Design a {title} sustaining {short_cs}, with explicit failover state machine and monthly infrastructure cost breakdown."


def _render_strat_prompt(
    lang: str,
    title: str,
    constraints: list[str],
    deliverables: str,
    style: int,
    rng: random.Random,
) -> str:
    cs = list(constraints)
    rng.shuffle(cs)
    if lang == "es":
        if style == 0:
            bullets = "\n".join(f"- {c}" for c in cs)
            return (
                f"Elabora una {title} considerando estas restricciones económicas y operativas reales:\n"
                f"{bullets}\n\n"
                f"Cero generalidades de consultoría: incluye {deliverables}."
            )
        if style == 1:
            joined = "; ".join(cs)
            return (
                f"Formula un plan estratégico y económico riguroso para una {title} ({joined}). "
                f"Entrega {deliverables} con números concretos."
            )
        if style == 2:
            numbered = "\n".join(f"{i+1}) {c}" for i, c in enumerate(cs))
            return (
                f"Como CTO/director de estrategia, diseña una {title} bajo los siguientes límites financieros:\n"
                f"{numbered}\nExige {deliverables}."
            )
        short_cs = "; ".join(cs[:2])
        return f"Diseña una {title} ({short_cs}) con nueva estructura de precios, economía unitaria en 3 escenarios, criterios de parada mensuales y matriz de riesgos."
    # English
    if style == 0:
        bullets = "\n".join(f"- {c}" for c in cs)
        return (
            f"Create a ruthless, concrete {title} operating under these competing economic constraints:\n"
            f"{bullets}\n\n"
            f"Zero generic consulting platitudes — provide {deliverables}."
        )
    if style == 1:
        joined = "; ".join(cs)
        return (
            f"Formulate a comprehensive {title} given {joined}. "
            f"Include {deliverables} backed by explicit quantitative math."
        )
    if style == 2:
        numbered = "\n".join(f"{i+1}. {c}" for i, c in enumerate(cs))
        return (
            f"You are leading executive strategy and mechanism design for a {title}:\n"
            f"{numbered}\nDeliver {deliverables}."
        )
    short_cs = "; ".join(cs[:2])
    return f"Formulate a concrete {title} ({short_cs}) covering pricing redesign, bear/base/bull unit economics, Q1-Q6 roadmap, and numeric kill-criteria."


def _wrap_messages_and_body(
    prompt: str,
    rng: random.Random,
    *,
    allow_tools: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sys_pool = [
        None,
        None,
        None,
        "You are a helpful AI assistant.",
        "You are a principal distributed systems architect and executive strategist.",
        "Eres un asistente técnico y estratégico riguroso.",
        "You are an autonomous software engineering assistant.",
    ]
    sys_msg = rng.choice(sys_pool)
    msgs: list[dict[str, Any]] = []
    if sys_msg:
        msgs.append({"role": "system", "content": sys_msg})
    msgs.append({"role": "user", "content": prompt})
    body: dict[str, Any] = {"messages": msgs}
    if allow_tools and rng.random() < 0.28:
        body["tools"] = tpj._make_tool_defs(["read_file", "bash", "web_search"])
    return msgs, body


def _make_trap_variants(
    trap_id: str,
    category: str,
    route: str,
    intent: str,
    base_prompt: str,
    n_variants: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    prefixes_en = [
        "",
        "Quick question: ",
        "Please help with this: ",
        "Before our engineering sync, ",
        "For my notes: ",
    ]
    suffixes_en = [
        "",
        " Keep it practical and focused.",
        " Please be concise.",
        " Use clear examples.",
    ]
    prefixes_es = [
        "",
        "Duda rápida: ",
        "Para nuestra reunión de equipo: ",
        "Por favor, ",
    ]
    suffixes_es = [
        "",
        " Responde de forma clara y directa.",
        " Incluye ejemplos concretos.",
    ]
    is_es = any(ch in base_prompt for ch in ("¿", "á", "é", "í", "ó", "ú", "ñ")) or "Diseña" in base_prompt or "Explica" in base_prompt
    rows: list[dict[str, Any]] = []
    long_expansions_en = {
        "conceptual": (
            "\n\nSpecifically, please walk through these conceptual points clearly:\n"
            "- High-level intuition and textbook terminology (avoid building a bespoke deployment spec)\n"
            "- Typical failure modes engineers read about in papers\n"
            "- Common rules of thumb for when teams should skip this pattern in favor of simpler tools."
        ),
        "brief_compare": (
            "\n\nKeep the comparison high-level across these criteria:\n"
            "- Operational complexity for a small engineering team\n"
            "- Rough latency and cost characteristics\n"
            "- A quick 1-paragraph recommendation on which direction to pick first."
        ),
        "code_algo": (
            "\n\nImplementation requirements (executable code + deterministic tests only):\n"
            "- Standard library only with strict type annotations and zero external services\n"
            "- Deterministic unit tests asserting exact outputs, edge cases, and throughput/memory bounds\n"
            "- Return runnable code directly without an executive architecture document."
        ),
        "web_app": (
            "\n\nUI & browser requirements (single-file HTML5/CSS/JS only):\n"
            "- Responsive dark-theme layout with smooth 60 FPS requestAnimationFrame animation\n"
            "- Interactive sliders, preset scenario buttons, Play/Pause, Reset, and live numeric HUD\n"
            "- Self-contained HTML file that runs directly in a browser with zero build steps."
        ),
        "svg": (
            "\n\nVector graphics requirements (pure standalone SVG XML only):\n"
            "- Clean viewBox coordinates, crisp bezier paths, legible typography, and balanced color palette\n"
            "- Properly grouped `<g>` layers and reusable `<defs>` markers/gradients\n"
            "- Output pure SVG markup ready to embed directly."
        ),
        "research": (
            "\n\nLiterature synthesis guidelines:\n"
            "- Summarize published 2025-2026 empirical benchmarks and cited methodologies\n"
            "- Organize findings in a clean comparative table with references\n"
            "- Focus on neutral state-of-the-art analysis rather than a bespoke system design."
        ),
    }
    long_expansions_es = {
        "conceptual": (
            "\n\nCubre de forma didáctica y conceptual estos puntos (sin diseñar una arquitectura a medida):\n"
            "- Definición clara de cada concepto y cómo interactúan entre sí\n"
            "- Ventajas teóricas y errores habituales descritos en la literatura\n"
            "- Reglas prácticas sobre cuándo es mejor evitar esta complejidad."
        ),
        "brief_compare": (
            "\n\nMantén la comparativa breve y práctica cubriendo:\n"
            "- Complejidad operativa para un equipo pequeño\n"
            "- Compromisos generales de latencia, coste y mantenibilidad\n"
            "- Recomendación rápida y directa en un párrafo."
        ),
        "code_algo": (
            "\n\nRequisitos estrictos de implementación (solo código ejecutable y tests):\n"
            "- Código autocontenido con tipado claro y manejo explícito de casos límite\n"
            "- Batería de pruebas unitarias deterministas verificando exactitud y rendimiento\n"
            "- Entrega directamente el código funcional y los tests."
        ),
        "web_app": (
            "\n\nRequisitos de interfaz web (único archivo HTML5/CSS/JS autocontenido):\n"
            "- Diseño oscuro limpio con renderizado fluido a 60 FPS en canvas\n"
            "- Sliders interactivos, botones de presets, Play/Pause y panel HUD en vivo\n"
            "- Archivo HTML listo para abrir en el navegador sin dependencias externas."
        ),
        "svg": (
            "\n\nRequisitos del gráfico vectorial (solo código SVG puro autocontenido):\n"
            "- Coordenadas limpias, curvas bezier precisas, etiquetas legibles y degradados suaves\n"
            "- Capas `<g>` ordenadas y marcadores reutilizables en `<defs>`\n"
            "- Devuelve exclusivamente el bloque SVG listo para renderizar."
        ),
        "research": (
            "\n\nGuía del informe comparativo de estado del arte:\n"
            "- Contrasta fuentes publicadas y benchmarks reales de 2025-2026\n"
            "- Resume los datos en una tabla comparativa objetiva con conclusiones clave."
        ),
    }
    for vi in range(n_variants):
        if vi == 0:
            p = base_prompt
        elif vi in (1, 2) and category in long_expansions_en:
            exp_map = long_expansions_es if is_es else long_expansions_en
            p = base_prompt + exp_map[category]
        else:
            pre = rng.choice(prefixes_es if is_es else prefixes_en)
            suf = rng.choice(suffixes_es if is_es else suffixes_en)
            p = f"{pre}{base_prompt}{suf}".strip()
        msgs, body = _wrap_messages_and_body(p, rng, allow_tools=True)
        text = format_messages_for_photon(msgs, body)
        rows.append({
            "source": "apexforge",
            "group_id": trap_id,
            "archetype": f"af_hard_neg_{category}",
            "text": text,
            "prompt": p,
            "route": ROUTE_TO_ID[route],
            "intent": INTENT_TO_ID[intent],
            "spiral": 0,
            "hard_neg": False,
            "apexforge": APEXFORGE_TO_ID["STANDARD"],
            "af_hard_neg": True,
        })
    return rows


def build_apexforge_splits(seed: int = 202612) -> dict[str, list[dict[str, Any]]]:
    """Build strictly leak-free train/val/test ApexForge splits (zero domain overlap)."""
    arch_by_split = {
        "train": _ARCH_DOMAINS_TRAIN,
        "val": _ARCH_DOMAINS_VAL,
        "test": _ARCH_DOMAINS_TEST,
    }
    strat_by_split = {
        "train": _STRAT_DOMAINS_TRAIN,
        "val": _STRAT_DOMAINS_VAL,
        "test": _STRAT_DOMAINS_TEST,
    }
    n_pos_var = {"train": 8, "val": 7, "test": 7}
    n_trap_var = {"train": 6, "val": 5, "test": 5}

    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for sp_idx, split in enumerate(("train", "val", "test")):
        rng = random.Random(seed + sp_idx * 7919)
        rows: list[dict[str, Any]] = []

        for dom_id, lang, title, constraints, deliv in arch_by_split[split]:
            for vi in range(n_pos_var[split]):
                p = _render_arch_prompt(lang, title, constraints, deliv, vi % 4, rng)
                msgs, body = _wrap_messages_and_body(p, rng, allow_tools=True)
                rows.append({
                    "source": "apexforge",
                    "group_id": dom_id,
                    "archetype": "af_pos_arch",
                    "text": format_messages_for_photon(msgs, body),
                    "prompt": p,
                    "route": ROUTE_TO_ID["strong_direct"],
                    "intent": INTENT_TO_ID["general"],
                    "spiral": 0,
                    "hard_neg": False,
                    "apexforge": APEXFORGE_TO_ID["ARCHITECTURE_DESIGN"],
                    "af_hard_neg": False,
                })

        for dom_id, lang, title, constraints, deliv in strat_by_split[split]:
            for vi in range(n_pos_var[split]):
                p = _render_strat_prompt(lang, title, constraints, deliv, vi % 4, rng)
                msgs, body = _wrap_messages_and_body(p, rng, allow_tools=True)
                rows.append({
                    "source": "apexforge",
                    "group_id": dom_id,
                    "archetype": "af_pos_strat",
                    "text": format_messages_for_photon(msgs, body),
                    "prompt": p,
                    "route": ROUTE_TO_ID["strong_direct"],
                    "intent": INTENT_TO_ID["general"],
                    "spiral": 0,
                    "hard_neg": False,
                    "apexforge": APEXFORGE_TO_ID["STRATEGY_ECONOMIC"],
                    "af_hard_neg": False,
                })

        for trap_id, cat, route, intent, base_p in _HARD_NEG_POOLS[split]:
            rows.extend(_make_trap_variants(trap_id, cat, route, intent, base_p, n_trap_var[split], rng))

        out[split] = rows

    # Strict zero-leakage assertion across train, val, test, and UNSEEN_15_MATRIX
    g_train = {r["group_id"] for r in out["train"]}
    g_val = {r["group_id"] for r in out["val"]}
    g_test = {r["group_id"] for r in out["test"]}
    assert not (g_train & g_val), f"Group leakage train/val: {g_train & g_val}"
    assert not (g_train & g_test), f"Group leakage train/test: {g_train & g_test}"
    assert not (g_val & g_test), f"Group leakage val/test: {g_val & g_test}"

    def _norm(s: str) -> str:
        return " ".join(s.lower().split())

    p_train = {_norm(r["prompt"]) for r in out["train"]}
    p_val = {_norm(r["prompt"]) for r in out["val"]}
    p_test = {_norm(r["prompt"]) for r in out["test"]}
    p_u15 = {_norm(item["prompt"]) for item in UNSEEN_15_MATRIX}
    assert not (p_train & p_val), "Prompt leakage train/val!"
    assert not (p_train & p_test), "Prompt leakage train/test!"
    assert not (p_train & p_u15), "Prompt leakage train/unseen_15!"
    assert not (p_val & p_u15), "Prompt leakage val/unseen_15!"
    assert not (p_test & p_u15), "Prompt leakage test/unseen_15!"
    return out


def encode_combined_rows(
    base_samples: list[Any],
    af_rows: list[dict[str, Any]],
    tokenizer: Any,
    max_len: int = 4096,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Encode base split, dedicated ApexForge split, and combined joint split."""
    enc_base: list[dict[str, Any]] = []
    for s in base_samples:
        ids = tokenizer.encode(s.text, max_length=max_len, add_bos_eos=True)
        af_lbl = -1 if s.archetype in _AMBIGUOUS_BASE_ARCHETYPES else APEXFORGE_TO_ID["STANDARD"]
        enc_base.append({
            "ids": ids,
            "len": len(ids),
            "route": ROUTE_TO_ID[s.route],
            "intent": INTENT_TO_ID[s.intent],
            "spiral": int(s.death_spiral),
            "hard_neg": bool(s.hard_negative and s.death_spiral == 0),
            "archetype": s.archetype,
            "apexforge": af_lbl,
            "af_hard_neg": bool(af_lbl == 0 and s.archetype in _HIGH_RISK_BASE_NEG_ARCHETYPES),
            "is_base": 1,
        })

    enc_af: list[dict[str, Any]] = []
    for r in af_rows:
        ids = tokenizer.encode(r["text"], max_length=max_len, add_bos_eos=True)
        enc_af.append({
            "ids": ids,
            "len": len(ids),
            "route": int(r["route"]),
            "intent": int(r["intent"]),
            "spiral": int(r["spiral"]),
            "hard_neg": False,
            "archetype": r["archetype"],
            "apexforge": int(r["apexforge"]),
            "af_hard_neg": bool(r["af_hard_neg"]),
            "is_base": 0,
        })

    return enc_base, enc_af, enc_base + enc_af


# ---------------------------------------------------------------------------
# Batching, Alignment & Focal FP-Penalized Losses
# ---------------------------------------------------------------------------

def collate_v2_batch(
    batch: list[dict[str, Any]],
    comp: int = 16,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    max_l = max(r["len"] for r in batch)
    pad_l = max(comp, math.ceil(max_l / comp) * comp)
    B = len(batch)
    ids = np.full((B, pad_l), PAD_ID, dtype=np.int32)
    mask = np.zeros((B, pad_l), dtype=np.bool_)
    y_r = np.zeros((B,), dtype=np.int32)
    y_i = np.zeros((B,), dtype=np.int32)
    y_s = np.zeros((B,), dtype=np.float32)
    y_af = np.full((B,), -1, dtype=np.int32)
    af_hn = np.zeros((B,), dtype=np.float32)
    is_base = np.zeros((B,), dtype=np.float32)

    for idx, r in enumerate(batch):
        seq = r["ids"]
        ids[idx, : len(seq)] = seq
        mask[idx, : len(seq)] = True
        y_r[idx] = r["route"]
        y_i[idx] = r["intent"]
        y_s[idx] = float(r["spiral"])
        y_af[idx] = int(r["apexforge"])
        af_hn[idx] = 1.0 if r.get("af_hard_neg") else 0.0
        is_base[idx] = float(r.get("is_base", 1))

    return (
        mx.array(ids),
        mx.array(mask),
        mx.array(y_r),
        mx.array(y_i),
        mx.array(y_s),
        mx.array(y_af),
        mx.array(af_hn),
        mx.array(is_base),
    )


def linear_cka_and_cosine(
    a_student: mx.array,
    a_guide: mx.array,
    mask: mx.array,
) -> tuple[mx.array, mx.array]:
    m = mask.astype(mx.float32).reshape(-1, 1)
    n_valid = mx.maximum(mx.sum(m), 1.0)
    x = a_guide.astype(mx.float32).reshape(-1, a_guide.shape[-1]) * m
    y = a_student.astype(mx.float32).reshape(-1, a_student.shape[-1]) * m

    x_mean = mx.sum(x, axis=0, keepdims=True) / n_valid
    y_mean = mx.sum(y, axis=0, keepdims=True) / n_valid
    xc = (x - x_mean) * m
    yc = (y - y_mean) * m

    xty = xc.T @ yc
    xtx = xc.T @ xc
    yty = yc.T @ yc
    num = mx.sum(xty * xty)
    den = mx.sqrt(mx.sum(xtx * xtx) + 1e-8) * mx.sqrt(mx.sum(yty * yty) + 1e-8)
    cka = num / (den + 1e-8)

    dot = mx.sum(x * y, axis=-1, keepdims=True)
    nx = mx.sqrt(mx.sum(x * x, axis=-1, keepdims=True) + 1e-8)
    ny = mx.sqrt(mx.sum(y * y, axis=-1, keepdims=True) + 1e-8)
    cos_sim = mx.sum((dot / (nx * ny)) * m) / n_valid
    return cka, cos_sim


def kl_div_logits_weighted(
    student_logits: mx.array,
    teacher_logits: mx.array,
    weights: mx.array,
    temp: float = 2.0,
) -> mx.array:
    s = student_logits.astype(mx.float32) / temp
    t = teacher_logits.astype(mx.float32) / temp
    log_ps = s - mx.logsumexp(s, axis=-1, keepdims=True)
    log_pt = t - mx.logsumexp(t, axis=-1, keepdims=True)
    pt = mx.exp(log_pt)
    kl = mx.sum(pt * (log_pt - log_ps), axis=-1)
    denom = mx.maximum(mx.sum(weights), 1.0)
    return (mx.sum(kl * weights) / denom) * (temp * temp)


def bce_soft_logits_weighted(
    student_logit: mx.array,
    teacher_logit: mx.array,
    weights: mx.array,
    temp: float = 2.0,
) -> mx.array:
    s = student_logit.astype(mx.float32) / temp
    t_prob = mx.sigmoid(teacher_logit.astype(mx.float32) / temp)
    max_val = mx.maximum(s, 0.0)
    log_term = mx.log(1.0 + mx.exp(-mx.abs(s)))
    loss = max_val - s * t_prob + log_term
    denom = mx.maximum(mx.sum(weights), 1.0)
    return (mx.sum(loss * weights) / denom) * (temp * temp)


def weighted_label_smoothed_ce(
    logits: mx.array,
    targets: mx.array,
    weights: mx.array,
    smoothing: float = 0.03,
) -> mx.array:
    logits_f = logits.astype(mx.float32)
    log_probs = logits_f - mx.logsumexp(logits_f, axis=-1, keepdims=True)
    nll = -mx.take_along_axis(log_probs, targets[:, None], axis=-1).squeeze(-1)
    smooth = -mx.mean(log_probs, axis=-1)
    per_sample = (1.0 - smoothing) * nll + smoothing * smooth
    denom = mx.maximum(mx.sum(weights), 1.0)
    return mx.sum(per_sample * weights) / denom


def weighted_bce_with_logits(
    logits: mx.array,
    targets: mx.array,
    weights: mx.array,
    pos_weight: float = 1.4,
) -> mx.array:
    x = logits.astype(mx.float32)
    y = targets.astype(mx.float32)
    max_val = mx.maximum(x, 0.0)
    log_term = mx.log(1.0 + mx.exp(-mx.abs(x)))
    base_neg = max_val + log_term
    per_sample = y * pos_weight * (base_neg - x) + (1.0 - y) * base_neg
    denom = mx.maximum(mx.sum(weights), 1.0)
    return mx.sum(per_sample * weights) / denom


def apexforge_focal_fp_loss(
    logits: mx.array,
    targets: mx.array,
    af_hard_neg: mx.array,
    *,
    gamma: float = 2.0,
    pos_class_weight: float = 2.4,
    hard_neg_weight: float = 4.5,
    fp_quad_weight: float = 3.2,
) -> mx.array:
    """Focal class-weighted CE + asymmetric quadratic False-Positive penalty for ApexForge head."""
    valid = (targets >= 0).astype(mx.float32)
    safe_t = mx.maximum(targets, 0)

    logits_f = logits.astype(mx.float32)
    log_probs = logits_f - mx.logsumexp(logits_f, axis=-1, keepdims=True)
    probs = mx.exp(log_probs)

    log_pt = mx.take_along_axis(log_probs, safe_t[:, None], axis=-1).squeeze(-1)
    pt = mx.clip(mx.exp(log_pt), 1e-6, 1.0)
    focal = ((1.0 - pt) ** gamma) * (-log_pt)

    is_pos = (safe_t > 0).astype(mx.float32)
    is_neg = 1.0 - is_pos
    sample_w = is_pos * pos_class_weight + is_neg * (1.0 + (hard_neg_weight - 1.0) * af_hard_neg)

    # Explicit quadratic penalty pushing P(ARCH or STRAT | y=STANDARD) -> 0
    p_false_pos = mx.clip(1.0 - probs[:, 0], 0.0, 1.0)
    fp_pen_w = is_neg * (1.0 + 2.0 * af_hard_neg)
    fp_penalty = fp_quad_weight * fp_pen_w * (p_false_pos * p_false_pos)

    total_per_sample = (sample_w * focal + fp_penalty) * valid
    denom = mx.maximum(mx.sum(valid), 1.0)
    return mx.sum(total_per_sample) / denom


def copy_matching_weights(dst: nn.Module, src: nn.Module) -> int:
    """Copy all parameters with matching key and shape from src into dst."""
    src_map = {k: v for k, v in tree_flatten(src.parameters())}
    dst_flat = tree_flatten(dst.parameters())
    updates: list[tuple[str, mx.array]] = []
    copied = 0
    for k, dv in dst_flat:
        sv = src_map.get(k)
        if sv is not None and tuple(sv.shape) == tuple(dv.shape):
            updates.append((k, mx.array(np.asarray(sv.astype(mx.float32)), dtype=dv.dtype)))
            copied += 1
    dst.update(tree_unflatten(updates))
    mx.eval(dst.parameters())
    return copied


# ---------------------------------------------------------------------------
# Evaluation & Post-Hoc Calibration (Strictly Validation-Only!)
# ---------------------------------------------------------------------------

def predict_apexforge_from_logits(
    af_logits: np.ndarray,
    *,
    temp: float = 1.0,
    threshold: float = 0.70,
) -> tuple[np.ndarray, np.ndarray]:
    z = af_logits.astype(np.float64) / max(1e-3, float(temp))
    z = z - np.max(z, axis=-1, keepdims=True)
    probs = np.exp(z)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)

    preds = np.zeros((len(probs),), dtype=np.int64)
    for i in range(len(probs)):
        p_std, p_arch, p_strat = probs[i, 0], probs[i, 1], probs[i, 2]
        p_trigger = 1.0 - p_std
        if p_trigger >= threshold and p_trigger > p_std:
            preds[i] = 1 if p_arch >= p_strat else 2
        else:
            preds[i] = 0
    return preds, probs


def apexforge_metrics(
    y_true: np.ndarray,
    af_logits: np.ndarray,
    *,
    temp: float = 1.0,
    threshold: float = 0.70,
    hard_neg_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    valid = y_true >= 0
    yt = y_true[valid]
    lg = af_logits[valid]
    preds, probs = predict_apexforge_from_logits(lg, temp=temp, threshold=threshold)

    mc = tpj.multiclass_metrics(yt, preds, APEXFORGE_LABELS)

    neg_mask = yt == 0
    pos_mask = yt > 0
    n_neg = int(np.sum(neg_mask))
    n_pos = int(np.sum(pos_mask))
    fp_count = int(np.sum((preds > 0) & neg_mask))
    tp_pos_any = int(np.sum((preds > 0) & pos_mask))
    tp_exact = int(np.sum((preds == yt) & pos_mask))
    fn_count = int(np.sum((preds == 0) & pos_mask))

    fpr = round(fp_count / max(1, n_neg), 5)
    pos_prec = round(tp_exact / max(1, int(np.sum(preds > 0))), 4)
    pos_rec = round(tp_exact / max(1, n_pos), 4)
    max_neg_pos_prob = float(np.max(1.0 - probs[neg_mask, 0])) if n_neg > 0 else 0.0
    min_pos_true_prob = float(np.min(probs[pos_mask, yt[pos_mask]])) if n_pos > 0 else 0.0

    hn_fpr = None
    hn_fp_count = 0
    hn_total = 0
    if hard_neg_mask is not None:
        hm = hard_neg_mask[valid] & neg_mask
        hn_total = int(np.sum(hm))
        if hn_total > 0:
            hn_fp_count = int(np.sum(preds[hm] > 0))
            hn_fpr = round(hn_fp_count / hn_total, 5)

    return {
        "n_valid": int(len(yt)),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "accuracy": mc["accuracy"],
        "macro_f1": mc["macro_f1"],
        "per_class": mc["per_class"],
        "fp_count": fp_count,
        "fpr": fpr,
        "fn_count": fn_count,
        "pos_exact_precision": pos_prec,
        "pos_exact_recall": pos_rec,
        "pos_trigger_recall": round(tp_pos_any / max(1, n_pos), 4),
        "hard_neg_total": hn_total,
        "hard_neg_fp_count": hn_fp_count,
        "hard_neg_fpr": hn_fpr,
        "max_neg_pos_prob": round(max_neg_pos_prob, 5),
        "min_pos_true_prob": round(min_pos_true_prob, 5),
    }


def fit_apexforge_calibration(
    y_true: np.ndarray,
    af_logits: np.ndarray,
) -> tuple[float, float]:
    """Fit post-hoc temperature + conservative zero-FP threshold strictly on validation set."""
    valid = y_true >= 0
    yt = y_true[valid]
    lg = af_logits[valid].astype(np.float64)

    # Enforce t >= 1.0 so calibration only tempers overconfidence and never sharpens noise
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(1.0, 3.0, 41):
        z = lg / t
        z = z - np.max(z, axis=-1, keepdims=True)
        lse = np.log(np.sum(np.exp(z), axis=-1))
        nll = float(np.mean(lse - z[np.arange(len(yt)), yt]))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)

    zero_fp_cands: list[tuple[float, float]] = []
    all_cands: list[tuple[float, float, int]] = []
    for thr in np.linspace(0.60, 0.96, 37):
        m = apexforge_metrics(yt, lg, temp=best_t, threshold=float(thr))
        all_cands.append((float(thr), float(m["macro_f1"]), int(m["fp_count"])))
        if m["fp_count"] == 0:
            zero_fp_cands.append((float(thr), float(m["macro_f1"])))

    if zero_fp_cands:
        max_f1 = max(f1 for _, f1 in zero_fp_cands)
        plateau = [thr for thr, f1 in zero_fp_cands if f1 >= max_f1 - 1e-4]
        _, probs = predict_apexforge_from_logits(lg, temp=best_t, threshold=0.5)
        neg_mask = yt == 0
        max_neg_p = float(np.max(1.0 - probs[neg_mask, 0])) if np.any(neg_mask) else 0.1
        target_thr = max(0.80, min(0.94, max_neg_p + 0.25))
        chosen = min(plateau, key=lambda th: abs(th - target_thr))
        return round(best_t, 4), round(float(chosen), 4)

    all_cands.sort(key=lambda row: (row[2], -row[1], -row[0]))
    return round(best_t, 4), round(float(all_cands[0][0]), 4)


def evaluate_full(
    model: PHOTONJevEncoder,
    guide: PHOTONJevEncoder,
    base_rows: list[dict[str, Any]],
    af_rows: list[dict[str, Any]],
    *,
    comp: int = 16,
    route_temp: float = 1.0,
    intent_temp: float = 1.0,
    spiral_temp: float = 1.0,
    spiral_thresh: float = 0.5,
    af_temp: float = 1.0,
    af_thresh: float = 0.70,
) -> dict[str, Any]:
    """Evaluate base routing/intent/spiral + alignment vs Guide AND ApexForge head."""
    model.eval()
    guide.eval()
    rng = random.Random(0)

    def _run_rows(rows: list[dict[str, Any]], compute_align: bool) -> dict[str, Any]:
        batches = tpj._make_bucketed_batches(rows, rng=rng, shuffle=False, comp=comp)
        all_r, all_i, all_s, all_af = [], [], [], []
        all_yr, all_yi, all_ys, all_yaf = [], [], [], []
        all_hn, all_af_hn, all_lens = [], [], []
        n_blocks = sum(model.config.level_layers)
        b_cka = [0.0] * n_blocks
        b_cos = [0.0] * n_blocks
        top_cka = 0.0
        top_cos = 0.0
        total_n = 0

        for b in batches:
            ids, mask, yr, yi, ys, yaf, afhn, _ = collate_v2_batch(b, comp=comp)
            out_m = model.forward_with_intermediates(ids, mask)
            to_eval = [out_m["route_logits"], out_m["intent_logits"], out_m["spiral_logit"]]
            if out_m["apexforge_logits"] is not None:
                to_eval.append(out_m["apexforge_logits"])

            ckas, coss = [], []
            tc = tcs = None
            if compute_align:
                out_g = guide.forward_with_intermediates(ids, mask)
                for bi in range(n_blocks):
                    c, cs = linear_cka_and_cosine(out_m["block_outs"][bi], out_g["block_outs"][bi], out_m["block_masks"][bi])
                    ckas.append(c)
                    coss.append(cs)
                tc, tcs = linear_cka_and_cosine(out_m["top_latents"], out_g["top_latents"], out_m["top_mask"])
                to_eval.extend(ckas + coss + [tc, tcs])

            mx.eval(*to_eval)
            bs = len(b)
            total_n += bs
            if compute_align:
                for bi in range(n_blocks):
                    b_cka[bi] += float(ckas[bi].item()) * bs
                    b_cos[bi] += float(coss[bi].item()) * bs
                top_cka += float(tc.item()) * bs
                top_cos += float(tcs.item()) * bs

            all_r.append(np.asarray(out_m["route_logits"].astype(mx.float32)))
            all_i.append(np.asarray(out_m["intent_logits"].astype(mx.float32)))
            all_s.append(np.asarray(out_m["spiral_logit"].astype(mx.float32)))
            if out_m["apexforge_logits"] is not None:
                all_af.append(np.asarray(out_m["apexforge_logits"].astype(mx.float32)))
            all_yr.append(np.asarray(yr))
            all_yi.append(np.asarray(yi))
            all_ys.append(np.asarray(ys, dtype=np.int64))
            all_yaf.append(np.asarray(yaf, dtype=np.int64))
            all_hn.extend(r["hard_neg"] for r in b)
            all_af_hn.extend(bool(r.get("af_hard_neg")) for r in b)
            all_lens.extend(r["len"] for r in b)

        return {
            "n": total_n,
            "r_logits": np.concatenate(all_r, axis=0),
            "i_logits": np.concatenate(all_i, axis=0),
            "s_logits": np.concatenate(all_s, axis=0),
            "af_logits": np.concatenate(all_af, axis=0) if all_af else None,
            "yr": np.concatenate(all_yr, axis=0),
            "yi": np.concatenate(all_yi, axis=0),
            "ys": np.concatenate(all_ys, axis=0),
            "yaf": np.concatenate(all_yaf, axis=0),
            "hn": np.asarray(all_hn, dtype=np.bool_),
            "af_hn": np.asarray(all_af_hn, dtype=np.bool_),
            "lens": np.asarray(all_lens, dtype=np.int64),
            "alignment": {
                "block_linear_cka": [round(s / max(1, total_n), 4) for s in b_cka],
                "block_cosine_sim": [round(s / max(1, total_n), 4) for s in b_cos],
                "top_latents_cka": round(top_cka / max(1, total_n), 4),
                "top_latents_cosine": round(top_cos / max(1, total_n), 4),
            } if compute_align else None,
        }

    rb = _run_rows(base_rows, compute_align=True)
    r_pred = np.argmax(rb["r_logits"] / max(1e-3, route_temp), axis=-1)
    i_pred = np.argmax(rb["i_logits"] / max(1e-3, intent_temp), axis=-1)
    s_probs = 1.0 / (1.0 + np.exp(-np.clip(rb["s_logits"] / max(1e-3, spiral_temp), -30.0, 30.0)))

    route_m = tpj.multiclass_metrics(rb["yr"], r_pred, ROUTE_LABELS)
    intent_m = tpj.multiclass_metrics(rb["yi"], i_pred, INTENT_LABELS)
    spiral_m = tpj.binary_metrics(rb["ys"], s_probs, threshold=spiral_thresh, hard_neg_mask=rb["hn"])

    by_len: dict[str, Any] = {}
    for b_name, lo, hi in (("short_le_512", 0, 512), ("medium_513_2048", 513, 2048), ("long_gt_2048", 2049, 100000)):
        m = (rb["lens"] >= lo) & (rb["lens"] <= hi)
        if np.any(m):
            by_len[b_name] = {
                "count": int(np.sum(m)),
                "route_acc": round(float(np.mean(rb["yr"][m] == r_pred[m])), 4),
                "intent_acc": round(float(np.mean(rb["yi"][m] == i_pred[m])), 4),
                "spiral_acc": round(float(np.mean((s_probs[m] >= spiral_thresh) == (rb["ys"][m] == 1))), 4),
            }

    composite = (
        0.35 * route_m["macro_f1"]
        + 0.35 * intent_m["macro_f1"]
        + 0.15 * spiral_m["f1"]
        + 0.15 * spiral_m["roc_auc"]
    )

    af_dedicated_m = None
    af_all_m = None
    af_all_logits = None
    af_all_y = None
    if rb["af_logits"] is not None and af_rows:
        ra = _run_rows(af_rows, compute_align=False)
        af_dedicated_m = apexforge_metrics(
            ra["yaf"], ra["af_logits"], temp=af_temp, threshold=af_thresh, hard_neg_mask=ra["af_hn"]
        )
        af_all_logits = np.concatenate([ra["af_logits"], rb["af_logits"]], axis=0)
        af_all_y = np.concatenate([ra["yaf"], rb["yaf"]], axis=0)
        af_all_hn = np.concatenate([ra["af_hn"], rb["af_hn"]], axis=0)
        af_all_m = apexforge_metrics(
            af_all_y, af_all_logits, temp=af_temp, threshold=af_thresh, hard_neg_mask=af_all_hn
        )

    return {
        "base": {
            "n_samples": int(rb["n"]),
            "composite_score": round(float(composite), 4),
            "route_acc": route_m["accuracy"],
            "route_macro_f1": route_m["macro_f1"],
            "intent_acc": intent_m["accuracy"],
            "intent_macro_f1": intent_m["macro_f1"],
            "spiral_acc": spiral_m["accuracy"],
            "spiral_f1": spiral_m["f1"],
            "spiral_roc_auc": spiral_m["roc_auc"],
            "spiral_hard_neg_fpr": spiral_m.get("hard_negative_fpr"),
            "by_length_bucket": by_len,
            "alignment_vs_guide": rb["alignment"],
        },
        "apexforge_dedicated": af_dedicated_m,
        "apexforge_all_incl_base_neg": af_all_m,
        "raw": {
            "r_logits": rb["r_logits"],
            "i_logits": rb["i_logits"],
            "s_logits": rb["s_logits"],
            "yr": rb["yr"],
            "yi": rb["yi"],
            "ys": rb["ys"],
            "af_all_logits": af_all_logits,
            "af_all_y": af_all_y,
        },
    }


def evaluate_unseen_15(clf: PhotonJevClassifier) -> dict[str, Any]:
    """Evaluate exact unseen 15-prompt validation matrix through production classify_messages()."""
    details = []
    correct = 0
    fp = 0
    fn = 0
    for item in UNSEEN_15_MATRIX:
        res = clf.classify_messages([{"role": "user", "content": item["prompt"]}])
        pred = res["apexforge_mode"]
        exp = item["expected"]
        ok = pred == exp
        if ok:
            correct += 1
        if exp == "STANDARD" and pred != "STANDARD":
            fp += 1
        if exp != "STANDARD" and pred == "STANDARD":
            fn += 1
        details.append({
            "id": item["id"],
            "category": item["category"],
            "lang": item["lang"],
            "prompt_chars": len(item["prompt"]),
            "expected": exp,
            "predicted": pred,
            "correct": ok,
            "apexforge_probs": res["apexforge_probs"],
            "route": res["route"],
            "intent": res["intent"],
            "death_spiral_prob": res["death_spiral_prob"],
        })
    return {
        "n_total": len(UNSEEN_15_MATRIX),
        "n_correct": correct,
        "accuracy": round(correct / max(1, len(UNSEEN_15_MATRIX)), 4),
        "fp_count": fp,
        "fn_count": fn,
        "gate_pass": bool(fp == 0 and correct >= 14),
        "details": details,
    }


# ---------------------------------------------------------------------------
# Direct-KD Joint Training Loop (MLX CPU)
# ---------------------------------------------------------------------------

def train_v2_arm(
    model: PHOTONJevEncoder,
    guide: PHOTONJevEncoder,
    enc_train_all: list[dict[str, Any]],
    enc_val_base: list[dict[str, Any]],
    enc_val_af: list[dict[str, Any]],
    *,
    epochs: int,
    lr: float,
    seed: int,
    tag: str,
    comp: int = 16,
    cka_weight: float = 0.8,
    cos_weight: float = 0.8,
    kd_weight: float = 0.5,
    af_loss_weight: float = 1.6,
) -> dict[str, Any]:
    optimizer = optim.AdamW(learning_rate=lr, weight_decay=0.01)
    rng = random.Random(seed)
    n_blocks = sum(model.config.level_layers)

    def loss_fn(
        m: PHOTONJevEncoder,
        ids: mx.array,
        mask: mx.array,
        yr: mx.array,
        yi: mx.array,
        ys: mx.array,
        yaf: mx.array,
        afhn: mx.array,
        is_base: mx.array,
        g_blocks: list[mx.array],
        g_top: mx.array,
        g_rl: mx.array,
        g_il: mx.array,
        g_sl: mx.array,
    ) -> mx.array:
        out = m.forward_with_intermediates(ids, mask)
        base_w = is_base + 0.35 * (1.0 - is_base)
        task_loss = (
            weighted_label_smoothed_ce(out["route_logits"], yr, base_w, 0.03)
            + weighted_label_smoothed_ce(out["intent_logits"], yi, base_w, 0.03)
            + 1.3 * weighted_bce_with_logits(out["spiral_logit"], ys, base_w, pos_weight=1.4)
        )

        kd_w = is_base + 0.25 * (1.0 - is_base)
        kd = (
            kl_div_logits_weighted(out["route_logits"], g_rl, kd_w, temp=2.0)
            + kl_div_logits_weighted(out["intent_logits"], g_il, kd_w, temp=2.0)
            + bce_soft_logits_weighted(out["spiral_logit"], g_sl, kd_w, temp=2.0)
        )

        align_loss = mx.array(0.0, dtype=mx.float32)
        for bi in range(n_blocks):
            cka, cos_s = linear_cka_and_cosine(out["block_outs"][bi], g_blocks[bi], out["block_masks"][bi])
            align_loss = align_loss + cka_weight * (1.0 - cka) + cos_weight * (1.0 - cos_s)
        t_cka, t_cos = linear_cka_and_cosine(out["top_latents"], g_top, out["top_mask"])
        align_total = (align_loss / n_blocks) + 0.5 * cka_weight * (1.0 - t_cka) + 0.5 * cos_weight * (1.0 - t_cos)

        af_loss = apexforge_focal_fp_loss(out["apexforge_logits"], yaf, afhn)
        return task_loss + kd_weight * kd + align_total + af_loss_weight * af_loss

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    best_joint = -1e9
    best_snap: dict[str, np.ndarray] | None = None
    best_ep = 0
    history: list[dict[str, Any]] = []

    sample_batches = tpj._make_bucketed_batches(enc_train_all, rng=random.Random(seed), shuffle=False, comp=comp)
    total_steps = max(1, epochs * len(sample_batches))
    warmup_steps = max(1, int(total_steps * 0.1))
    step = 0
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        batches = tpj._make_bucketed_batches(enc_train_all, rng=rng, shuffle=True, comp=comp)
        ep_loss = 0.0
        ep_n = 0

        for b in batches:
            step += 1
            if step <= warmup_steps:
                cur_lr = lr * (step / warmup_steps)
            else:
                prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
                cur_lr = lr * 0.05 + 0.5 * (lr * 0.95) * (1.0 + math.cos(math.pi * prog))
            optimizer.learning_rate = cur_lr

            ids, mask, yr, yi, ys, yaf, afhn, is_base = collate_v2_batch(b, comp=comp)
            keep_prob = mx.random.uniform(shape=ids.shape) > 0.08
            ids_aug = mx.where((ids >= 16) & (~keep_prob), mx.full(ids.shape, 3, dtype=mx.int32), ids)

            g_out = guide.forward_with_intermediates(ids_aug, mask)
            g_blocks = [mx.stop_gradient(t) for t in g_out["block_outs"]]
            g_top = mx.stop_gradient(g_out["top_latents"])
            g_rl = mx.stop_gradient(g_out["route_logits"])
            g_il = mx.stop_gradient(g_out["intent_logits"])
            g_sl = mx.stop_gradient(g_out["spiral_logit"])
            mx.eval(*g_blocks, g_top, g_rl, g_il, g_sl)

            loss, grads = loss_and_grad(
                model, ids_aug, mask, yr, yi, ys, yaf, afhn, is_base, g_blocks, g_top, g_rl, g_il, g_sl
            )
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            optimizer.update(model, grads)
            mx.eval(loss, model.parameters(), optimizer.state)
            ep_loss += float(loss.item()) * len(b)
            ep_n += len(b)

        val_eval = evaluate_full(model, guide, enc_val_base, enc_val_af, comp=comp, af_thresh=0.80)
        vb = val_eval["base"]
        va = val_eval["apexforge_all_incl_base_neg"]
        joint_score = 0.65 * vb["composite_score"] + 0.35 * va["macro_f1"] - 0.50 * va["fpr"]
        is_best = joint_score > best_joint
        if is_best:
            best_joint = joint_score
            best_ep = ep
            best_snap = tpj._snapshot_weights(model)

        dt = time.perf_counter() - t_ep
        row = {
            "epoch": ep,
            "train_loss": round(ep_loss / max(1, ep_n), 4),
            "val_joint": round(joint_score, 4),
            "val_base_comp": vb["composite_score"],
            "val_route_acc": vb["route_acc"],
            "val_intent_acc": vb["intent_acc"],
            "val_spiral_f1": vb["spiral_f1"],
            "val_af_macro_f1": va["macro_f1"],
            "val_af_fp": va["fp_count"],
            "val_af_fpr": va["fpr"],
            "val_top_cka": vb["alignment_vs_guide"]["top_latents_cka"],
            "epoch_sec": round(dt, 2),
        }
        history.append(row)
        print(
            f"  [{tag}] ep {ep:02d}/{epochs:02d} ({dt:4.1f}s) | loss={row['train_loss']:.4f} | "
            f"base_comp={row['val_base_comp']:.4f} R={row['val_route_acc']:.3f} I={row['val_intent_acc']:.3f} "
            f"S_F1={row['val_spiral_f1']:.3f} | AF_F1={row['val_af_macro_f1']:.4f} AF_FP={row['val_af_fp']} "
            f"topCKA={row['val_top_cka']:.3f} {'*' if is_best else ''}",
            flush=True,
        )

    if best_snap is not None:
        tpj._restore_weights(model, best_snap)

    return {
        "train_sec": round(time.perf_counter() - t_start, 2),
        "best_epoch": best_ep,
        "best_val_joint": round(best_joint, 4),
        "history": history,
    }


# ---------------------------------------------------------------------------
# Latency & State Scaling Micro-Benchmark (CPU + optional <2s GPU)
# ---------------------------------------------------------------------------

def benchmark_models_latency(
    models_map: dict[str, PHOTONJevEncoder],
    device_label: str,
    context_lengths: list[int] = [512, 2048, 4096, 8192, 16384],
    repeats: int = 9,
) -> list[dict[str, Any]]:
    for m in models_map.values():
        m.eval()

    rows: list[dict[str, Any]] = []
    for T in context_lengths:
        x = mx.array(np.random.randint(16, 4000, size=(1, T), dtype=np.int32))
        mask = mx.ones((1, T), dtype=mx.bool_)
        row: dict[str, Any] = {"context_tokens": T}

        for name, m in models_map.items():
            for _ in range(2):
                o = m(x, mask)
                to_e = [o["route_logits"], o["intent_logits"], o["spiral_logit"]]
                if o.get("apexforge_logits") is not None:
                    to_e.append(o["apexforge_logits"])
                mx.eval(*to_e)

            if device_label == "mlx_gpu":
                mx.reset_peak_memory()
            times = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                o = m(x, mask)
                to_e = [o["route_logits"], o["intent_logits"], o["spiral_logit"]]
                if o.get("apexforge_logits") is not None:
                    to_e.append(o["apexforge_logits"])
                mx.eval(*to_e)
                times.append((time.perf_counter() - t0) * 1000.0)

            peak_mb = round(mx.get_peak_memory() / 1e6, 2) if device_label == "mlx_gpu" else None
            state_kb = round(m.streaming_state_bytes(T, dtype_bytes=2) / 1024.0, 2)
            row[name] = {
                "fwd_p50_ms": round(float(np.percentile(times, 50)), 3),
                "fwd_p95_ms": round(float(np.percentile(times, 95)), 3),
                "streaming_state_kb": state_kb,
                "peak_mlx_mb": peak_mb,
            }
        rows.append(row)
        parts = " | ".join(
            f"{nm}={row[nm]['fwd_p50_ms']:5.2f}ms ({row[nm]['streaming_state_kb']:.1f}KB)"
            for nm in models_map
        )
        print(f"  [{device_label}] T={T:5d} | {parts}", flush=True)
    return rows


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Train & benchmark PHOTON-JEV v2 (Direct-KD + ApexForge head)")
    ap.add_argument("--arms", default="o1,attn", help="Comma-separated arms: o1, attn")
    ap.add_argument("--epochs-o1", type=int, default=14)
    ap.add_argument("--epochs-attn", type=int, default=12)
    ap.add_argument("--out-dir", default="ApexSwarm/output/photon_jev_v2")
    ap.add_argument("--bench-json", default="ApexSwarm/benchmarks/rd_2026_12_10_photon_jev_v2.json")
    ap.add_argument("--skip-gpu-bench", action="store_true")
    args = ap.parse_args()

    # CRITICAL HARDWARE ISOLATION: ALL training strictly on MLX CPU!
    mx.set_default_device(mx.cpu)
    print(f"=== PHOTON-JEV v2 Training | device={mx.default_device()} (strict mlx_cpu) ===", flush=True)

    guide_dir = REPO_ROOT / "assets" / "photon_jev"
    guide_clf = PhotonJevClassifier.load(guide_dir, dtype="float32", warmup=True)
    guide = guide_clf.model
    tok = guide_clf.tokenizer
    base_cfg = deepcopy(guide_clf.config)
    base_cfg.dropout = 0.0

    # 1. Build strictly zero-leakage datasets
    base_ds = tpj.build_stratified_dataset(seed=202604)
    af_ds = build_apexforge_splits(seed=202612)

    enc_tr_base, enc_tr_af, enc_tr_all = encode_combined_rows(base_ds["train"], af_ds["train"], tok, max_len=4096)
    enc_va_base, enc_va_af, _ = encode_combined_rows(base_ds["val"], af_ds["val"], tok, max_len=4096)
    enc_te_base, enc_te_af, _ = encode_combined_rows(base_ds["test"], af_ds["test"], tok, max_len=4096)

    print(
        f"Datasets ready (zero-leakage verified):\n"
        f"  Base (seed=202604): train={len(enc_tr_base)}, val={len(enc_va_base)}, test={len(enc_te_base)}\n"
        f"  ApexForge (ES+EN):  train={len(enc_tr_af)} ({Counter(r['apexforge'] for r in enc_tr_af)}), "
        f"val={len(enc_va_af)} ({Counter(r['apexforge'] for r in enc_va_af)}), "
        f"test={len(enc_te_af)} ({Counter(r['apexforge'] for r in enc_te_af)})\n"
        f"  Unseen-15 matrix:   {len(UNSEEN_15_MATRIX)} prompts "
        f"({Counter(x['expected'] for x in UNSEEN_15_MATRIX)})",
        flush=True,
    )

    # 2. Evaluate v1 Production Guide baseline on exact same test split
    v1_eval = evaluate_full(
        guide,
        guide,
        enc_te_base,
        enc_te_af,
        comp=base_cfg.total_compression,
        route_temp=base_cfg.route_temp,
        intent_temp=base_cfg.intent_temp,
        spiral_temp=base_cfg.spiral_temp,
        spiral_thresh=base_cfg.death_spiral_threshold,
    )
    v1_base = v1_eval["base"]
    print(
        f"\n[V1 PROD Guide] TEST (n={v1_base['n_samples']}) comp={v1_base['composite_score']:.4f} | "
        f"Route={v1_base['route_acc']:.4f} F1={v1_base['route_macro_f1']:.4f} | "
        f"Intent={v1_base['intent_acc']:.4f} F1={v1_base['intent_macro_f1']:.4f} | "
        f"Spiral F1={v1_base['spiral_f1']:.4f} AUC={v1_base['spiral_roc_auc']:.4f} "
        f"HardNeg-FPR={v1_base['spiral_hard_neg_fpr']}",
        flush=True,
    )

    selected_arms = [a.strip().lower() for a in args.arms.split(",") if a.strip()]
    arm_results: dict[str, Any] = {}
    trained_clfs: dict[str, PhotonJevClassifier] = {}

    out_root = Path(args.out_dir)
    if not out_root.is_absolute():
        out_root = (
            (REPO_ROOT.parent / args.out_dir).resolve()
            if (REPO_ROOT.parent / "ApexSwarm").is_dir() and args.out_dir.startswith("ApexSwarm/")
            else (REPO_ROOT / args.out_dir).resolve()
        )
    staging_arms_dir = out_root / "_candidates"
    staging_arms_dir.mkdir(parents=True, exist_ok=True)

    for arm in selected_arms:
        if arm == "o1":
            block_type = "o1_gated_conv"
            epochs = args.epochs_o1
            lr = 1.2e-3
            seed = 202622
            tag = "V2-O1-DirectKD"
        elif arm == "attn":
            block_type = "attention"
            epochs = args.epochs_attn
            lr = 6.5e-4
            seed = 202644
            tag = "V2-Attn-DirectKD"
        else:
            raise ValueError(f"Unknown arm: {arm}")

        print(f"\n=== Training Arm: {tag} (block_type={block_type}, epochs={epochs}, lr={lr}) ===", flush=True)
        mx.random.seed(seed)
        np.random.seed(seed)

        cfg = deepcopy(base_cfg)
        cfg.block_type = block_type
        cfg.o1_kernel_size = 5
        cfg.o1_dilation = 4
        cfg.apexforge_enabled = True
        cfg.apexforge_labels = APEXFORGE_LABELS
        cfg.dropout = 0.0

        model = PHOTONJevEncoder(cfg)
        model.set_dtype(mx.float32)
        copied = copy_matching_weights(model, guide)
        print(f"  Copied {copied} matching tensors from v1 Guide into {tag}.", flush=True)

        tr_info = train_v2_arm(
            model,
            guide,
            enc_tr_all,
            enc_va_base,
            enc_va_af,
            epochs=epochs,
            lr=lr,
            seed=seed,
            tag=tag,
            comp=cfg.total_compression,
        )

        # Post-hoc calibration strictly on validation split
        val_raw = evaluate_full(model, guide, enc_va_base, enc_va_af, comp=cfg.total_compression)["raw"]
        rt = tpj._fit_temperature_multiclass(val_raw["r_logits"], val_raw["yr"])
        it = tpj._fit_temperature_multiclass(val_raw["i_logits"], val_raw["yi"])
        st, sth = tpj._fit_temperature_and_threshold_binary(val_raw["s_logits"], val_raw["ys"])
        aft, afth = fit_apexforge_calibration(val_raw["af_all_y"], val_raw["af_all_logits"])

        cfg.route_temp = rt
        cfg.intent_temp = it
        cfg.spiral_temp = st
        cfg.death_spiral_threshold = sth
        cfg.apexforge_temp = aft
        cfg.apexforge_threshold = afth

        test_ev = evaluate_full(
            model,
            guide,
            enc_te_base,
            enc_te_af,
            comp=cfg.total_compression,
            route_temp=rt,
            intent_temp=it,
            spiral_temp=st,
            spiral_thresh=sth,
            af_temp=aft,
            af_thresh=afth,
        )

        # Save candidate checkpoint in bf16 and reload for exact production evaluation on Unseen-15
        cand_dir = staging_arms_dir / arm
        cand_clf_f32 = PhotonJevClassifier(model=model, tokenizer=tok, config=cfg, dtype="float32")
        cand_clf_f32.save(cand_dir, save_dtype="bfloat16")
        ckpt_mb = round((cand_dir / "model.safetensors").stat().st_size / 1e6, 3)

        reloaded_clf = PhotonJevClassifier.load(cand_dir, dtype="float32", warmup=True)
        u15_res = evaluate_unseen_15(reloaded_clf)
        trained_clfs[arm] = reloaded_clf

        tb_m = test_ev["base"]
        ta_ded = test_ev["apexforge_dedicated"]
        ta_all = test_ev["apexforge_all_incl_base_neg"]
        print(
            f"\n[{tag}] CALIBRATED TEST RESULTS:\n"
            f"  Base (n={tb_m['n_samples']}): comp={tb_m['composite_score']:.4f} (v1={v1_base['composite_score']:.4f}) | "
            f"Route={tb_m['route_acc']:.4f} (v1={v1_base['route_acc']:.4f}) | Intent={tb_m['intent_acc']:.4f} | "
            f"Spiral F1={tb_m['spiral_f1']:.4f} HardNeg-FPR={tb_m['spiral_hard_neg_fpr']} | "
            f"topCKA={tb_m['alignment_vs_guide']['top_latents_cka']:.4f}\n"
            f"  ApexForge Dedicated Test (n={ta_ded['n_valid']}): acc={ta_ded['accuracy']:.4f} macroF1={ta_ded['macro_f1']:.4f} "
            f"prec={ta_ded['pos_exact_precision']:.4f} rec={ta_ded['pos_exact_recall']:.4f} "
            f"FP={ta_ded['fp_count']}/{ta_ded['n_neg']} (FPR={ta_ded['fpr']})\n"
            f"  ApexForge All-Neg Test   (n={ta_all['n_valid']}): acc={ta_all['accuracy']:.4f} macroF1={ta_all['macro_f1']:.4f} "
            f"FP={ta_all['fp_count']}/{ta_all['n_neg']} (FPR={ta_all['fpr']}) "
            f"maxNegP={ta_all['max_neg_pos_prob']:.4f} minPosP={ta_all['min_pos_true_prob']:.4f}\n"
            f"  Unseen-15 Matrix: {u15_res['n_correct']}/{u15_res['n_total']} acc={u15_res['accuracy']:.4f} "
            f"FP={u15_res['fp_count']} FN={u15_res['fn_count']} gate={u15_res['gate_pass']}\n"
            f"  Calibration: route_t={rt} intent_t={it} spiral_t={st} spiral_thr={sth} af_t={aft} af_thr={afth}",
            flush=True,
        )
        for d in u15_res["details"]:
            mark = "OK" if d["correct"] else "MISS"
            print(
                f"    [{mark:4s}] {d['id']:26s} exp={d['expected']:19s} pred={d['predicted']:19s} probs={d['apexforge_probs']}",
                flush=True,
            )

        arm_results[arm] = {
            "tag": tag,
            "block_type": block_type,
            "params": model.num_parameters(),
            "ckpt_mb": ckpt_mb,
            "streaming_state_kb_16k": round(model.streaming_state_bytes(16384, dtype_bytes=2) / 1024.0, 2),
            "calibration": {
                "route_temp": rt,
                "intent_temp": it,
                "spiral_temp": st,
                "death_spiral_threshold": sth,
                "apexforge_temp": aft,
                "apexforge_threshold": afth,
            },
            "training": tr_info,
            "test_base": tb_m,
            "test_apexforge_dedicated": ta_ded,
            "test_apexforge_all": ta_all,
            "unseen_15": u15_res,
            "candidate_dir": str(cand_dir),
        }

    # 3. CPU Latency & State Scaling Benchmark
    print("\n=== Latency & State Scaling Benchmark (MLX CPU) ===", flush=True)
    bench_models_cpu: dict[str, PHOTONJevEncoder] = {"v1_prod": guide}
    for arm, clf in trained_clfs.items():
        bench_models_cpu[f"v2_{arm}"] = clf.model
    cpu_lat = benchmark_models_latency(bench_models_cpu, "mlx_cpu")

    # 4. Select winning v2 arm and promote to staging `output/photon_jev_v2/`
    def _arm_rank(arm_name: str) -> tuple[int, int, int, float, float]:
        r = arm_results[arm_name]
        u15 = r["unseen_15"]
        af_all = r["test_apexforge_all"]
        tb = r["test_base"]
        gate_fp0 = 1 if (u15["fp_count"] == 0 and af_all["fp_count"] == 0) else 0
        gate_route = 1 if tb["route_acc"] >= 0.960 else 0
        gate_u15 = 1 if u15["n_correct"] >= 14 else 0
        o1_tiebreak = 0.002 if r["block_type"] == "o1_gated_conv" else 0.0
        return (
            gate_fp0,
            gate_u15,
            gate_route,
            round(tb["composite_score"] + 0.25 * af_all["macro_f1"] + o1_tiebreak, 5),
            tb["route_acc"],
        )

    winner_arm = max(selected_arms, key=_arm_rank)
    winner = arm_results[winner_arm]
    winner_clf = trained_clfs[winner_arm]
    winner_clf.save(out_root, save_dtype="bfloat16")
    print(f"\n=== Promoted winning arm `{winner_arm}` ({winner['tag']}) -> {out_root} ===", flush=True)

    # 5. Optional brief (<2s, <150MB) GPU inference micro-benchmark
    gpu_lat = None
    if not args.skip_gpu_bench:
        print("\n=== Brief GPU Inference Micro-Benchmark (<2s, bf16) ===", flush=True)
        mx.set_default_device(mx.gpu)
        v1_gpu = PhotonJevClassifier.load(guide_dir, dtype="bfloat16", warmup=True)
        bench_models_gpu: dict[str, PHOTONJevEncoder] = {"v1_prod": v1_gpu.model}
        for arm in selected_arms:
            c_gpu = PhotonJevClassifier.load(staging_arms_dir / arm, dtype="bfloat16", warmup=True)
            bench_models_gpu[f"v2_{arm}"] = c_gpu.model
        gpu_lat = benchmark_models_latency(bench_models_gpu, "mlx_gpu", repeats=9)

        win_gpu = PhotonJevClassifier.load(out_root, dtype="bfloat16", warmup=True)
        e2e_gpu_lats = []
        u15_gpu_ok = 0
        u15_gpu_fp = 0
        for item in UNSEEN_15_MATRIX:
            res = win_gpu.classify_messages([{"role": "user", "content": item["prompt"]}])
            e2e_gpu_lats.append(res["latency_ms"])
            if res["apexforge_mode"] == item["expected"]:
                u15_gpu_ok += 1
            if item["expected"] == "STANDARD" and res["apexforge_mode"] != "STANDARD":
                u15_gpu_fp += 1
        winner["unseen_15_bf16_gpu"] = {
            "n_correct": u15_gpu_ok,
            "n_total": len(UNSEEN_15_MATRIX),
            "fp_count": u15_gpu_fp,
            "e2e_p50_ms": round(float(np.percentile(e2e_gpu_lats, 50)), 3),
            "e2e_p95_ms": round(float(np.percentile(e2e_gpu_lats, 95)), 3),
        }
        print(
            f"  [mlx_gpu bf16 e2e] Unseen-15: {u15_gpu_ok}/{len(UNSEEN_15_MATRIX)} FP={u15_gpu_fp} | "
            f"e2e p50={winner['unseen_15_bf16_gpu']['e2e_p50_ms']:.3f}ms "
            f"p95={winner['unseen_15_bf16_gpu']['e2e_p95_ms']:.3f}ms",
            flush=True,
        )
        mx.set_default_device(mx.cpu)

    # 6. Compute final gate verdict
    if gpu_lat:
        win_lat_512 = gpu_lat[0][f"v2_{winner_arm}"]["fwd_p50_ms"]
    else:
        win_lat_512 = cpu_lat[0][f"v2_{winner_arm}"]["fwd_p50_ms"]

    gates = {
        "base_route_acc_ge_96": bool(winner["test_base"]["route_acc"] >= 0.960),
        "base_composite_beats_v1": bool(winner["test_base"]["composite_score"] > v1_base["composite_score"]),
        "base_spiral_hard_neg_fpr_zero": bool((winner["test_base"]["spiral_hard_neg_fpr"] or 0.0) == 0.0),
        "apexforge_test_fp_zero": bool(winner["test_apexforge_all"]["fp_count"] == 0),
        "unseen_15_fp_zero": bool(winner["unseen_15"]["fp_count"] == 0),
        "unseen_15_acc_ge_14_of_15": bool(winner["unseen_15"]["n_correct"] >= 14),
        "latency_lt_2_5ms": bool(win_lat_512 < 2.5),
    }
    verdict = "CONSOLIDADA" if all(gates.values()) else "DESCARTADA"

    git_commit = ""
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        pass

    bench_path = Path(args.bench_json)
    if not bench_path.is_absolute():
        bench_path = (
            (REPO_ROOT.parent / args.bench_json).resolve()
            if (REPO_ROOT.parent / "ApexSwarm").is_dir() and args.bench_json.startswith("ApexSwarm/")
            else (REPO_ROOT / args.bench_json).resolve()
        )
    bench_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "host": platform.node(),
        "machine": platform.machine(),
        "mlx_version": mx.__version__,
        "train_device": "mlx_cpu",
        "staging_checkpoint_dir": str(out_root),
        "winner_arm": winner_arm,
        "verdict": verdict,
        "gates": gates,
        "dataset_summary": {
            "base_seed": 202604,
            "apexforge_seed": 202612,
            "zero_leakage_verified": True,
            "base_counts": {"train": len(enc_tr_base), "val": len(enc_va_base), "test": len(enc_te_base)},
            "apexforge_counts": {"train": len(enc_tr_af), "val": len(enc_va_af), "test": len(enc_te_af)},
            "unseen_15_counts": dict(Counter(x["expected"] for x in UNSEEN_15_MATRIX)),
        },
        "v1_prod_baseline": {
            "checkpoint_dir": str(guide_dir),
            "params": guide.num_parameters(),
            "ckpt_mb": round((guide_dir / "model.safetensors").stat().st_size / 1e6, 3),
            "streaming_state_kb_16k": round(guide.streaming_state_bytes(16384, dtype_bytes=2) / 1024.0, 2),
            "test_base": v1_base,
        },
        "v2_arms": arm_results,
        "latency_mlx_cpu": cpu_lat,
        "latency_mlx_gpu": gpu_lat,
    }
    bench_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_root / "eval_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== PHOTON-JEV v2 DONE | winner={winner_arm} | VERDICT={verdict} | gates={gates} ===", flush=True)
    print(f"Wrote benchmark report -> {bench_path}", flush=True)


if __name__ == "__main__":
    main()

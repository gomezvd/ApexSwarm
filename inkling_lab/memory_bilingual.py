"""Zero-Dependency Bilingual ES<->EN Technical Concept Bridge & Optional Dense RRF.

Provides deterministic cross-lingual technical concept matching between Spanish
and English software engineering queries/memories with strict anti-false-positive
calibration (returns 0.0 on generic prose / unrelated queries), plus optional
int8 dense-vector cosine similarity (cosine floor >= 0.58) and Reciprocal Rank
Fusion (`rrf_fuse`).
"""

from __future__ import annotations

import math
import re
import struct
from typing import Any, Hashable, Mapping, Sequence
import unicodedata

DENSE_COSINE_FLOOR: float = 0.58

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")

# Generic Spanish & English stopwords + common non-technical chatter words
_BILINGUAL_STOPWORDS: frozenset[str] = frozenset(
    {
        # Spanish
        "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al",
        "en", "con", "sin", "por", "para", "sobre", "entre", "hacia", "desde",
        "como", "que", "cual", "cuales", "quien", "quienes", "donde", "cuando",
        "porque", "pero", "sino", "aunque", "muy", "mas", "menos", "todo", "toda",
        "todos", "todas", "este", "esta", "estos", "estas", "ese", "esa", "esos",
        "esas", "eso", "esto", "aquel", "hay", "ser", "soy", "eres", "es", "son",
        "era", "fue", "estar", "esta", "estan", "tener", "tiene", "tienen", "hacer",
        "hace", "hacen", "poder", "puede", "pueden", "deber", "debe", "deben",
        "usar", "usa", "usan", "usando", "necesito", "quiero", "dime", "explica",
        "explicame", "muestra", "muestrame", "ayuda", "hola", "gracias", "buenos",
        "buenas", "dias", "tardes", "noches", "hoy", "ayer", "manana", "ahora",
        "aqui", "alli", "si", "no", "tambien", "solo", "solamente", "cada", "otro",
        "otra", "otros", "otras", "mismo", "misma", "algo", "nada", "algun", "ningun",
        "cual", "cuanto", "cuanta", "favor", "puedes", "podrias", "dame", "escribe",
        "cuenta", "cuentame", "traduce", "cual", "funciona", "funcionan", "sirve",
        # English
        "the", "and", "for", "with", "that", "this", "from", "into", "have", "has",
        "had", "not", "are", "was", "were", "been", "can", "will", "what", "when",
        "where", "why", "how", "who", "does", "did", "but", "all", "any", "our",
        "your", "their", "about", "should", "would", "could", "please", "tell",
        "explain", "show", "give", "write", "make", "need", "want", "help", "hello",
        "thanks", "today", "good", "best", "short", "long", "some", "more", "most",
        "very", "just", "also", "only", "each", "other", "same", "something", "nothing",
    }
)

# Canonical technical concept groups: ~190 fine-grained ES<->EN engineering concepts.
# Each entry maps canonical concept_id -> tuple of normalized terms / phrases.
# Multi-word phrases are matched cleanly on normalized text; single words match via
# exact token or lightweight ES/EN stem.
CONCEPT_GROUPS: dict[str, tuple[str, ...]] = {
    # --- Memory, Context, Prefix Cache & LLM Orchestration ---
    "prefix_cache": ("prefijo", "prefijos", "prefix", "prefixes", "cache de prefijo", "prefix_cache", "cache_bust", "zona3", "zone3"),
    "kv_cache": ("kv", "kvcache", "kv_cache", "cache kv", "radix", "splash", "clover", "prefill", "prellenado"),
    "four_zone": ("cuatro zonas", "four_zone", "fourzone", "zona4", "zone4", "zona1", "zone1", "volatile_tail", "cola volatil"),
    "blackboard": ("pizarra", "pizarras", "blackboard", "working_blackboard", "nogoods", "failed_tools"),
    "memory_recall": ("memoria", "memorias", "recordar", "recuerdo", "recuerdos", "recall", "memory", "episodio", "episodios", "episode", "episodes"),
    "playbook_rule": ("playbook", "playbooks", "guardrail", "guardrails", "leccion", "lecciones", "lesson", "lessons", "regla operativa", "reglas operativas", "procedural"),
    "stale_freshness": ("obsoleto", "obsoleta", "obsoletos", "caduco", "caduca", "desactualizado", "desactualizada", "desfasado", "frescura", "stale", "staleness", "freshness", "experience_rot", "pudricion"),
    "supersession": ("reemplazar", "reemplazo", "sustituir", "sustitucion", "suplantar", "supersede", "superseded", "supersession", "bitemporal", "bi_temporal", "valid_to", "valid_from", "vigencia"),
    "invalidation": ("invalidar", "invalidacion", "revocar", "revocacion", "invalidate", "invalidated", "invalidation", "revoke"),
    "quarantine_breaker": ("cuarentena", "quarantine", "quarantined", "cortacircuito", "circuit_breaker", "breaker", "auto_quarantine"),
    "truncation_cliff": ("truncar", "truncado", "truncamiento", "recortar", "recorte", "truncate", "truncated", "truncation", "acantilado", "cliff"),
    "prompt_injection": ("inyeccion de prompt", "prompt_injection", "minja", "jailbreak", "envenenamiento", "poison", "poisoned", "breakout", "recalled_memory"),
    "anti_parrot": ("repeticion", "repetitivo", "loro", "parrot", "eco", "echo", "bucle de repeticion", "anti_parrot", "constraints_only"),
    "cooldown": ("enfriamiento", "cooldown", "cooldown_turns", "recently_shown", "periodo de espera"),
    "diversity_mmr": ("diversidad", "diversity", "mmr", "jaccard", "deduplicar", "deduplicacion", "dedup", "deduplicate", "simhash"),
    "compaction": ("compactar", "compactacion", "compactor", "compaction", "context_summary", "meta_summary", "resumen de contexto", "resumen", "summary", "recgen"),
    "thinking_mode": ("enable_thinking", "razonamiento", "reasoning_effort", "pensamiento", "thinking_budget", "cot"),
    "token_budget": ("presupuesto de tokens", "max_tokens", "token_budget", "tokens", "tokenizer", "tokenizador", "cuota de tokens"),
    "mcp_tools": ("herramienta", "herramientas", "mcp", "tool_call", "tool_swarm", "tools_spec", "pull_only"),
    "swarm_lanes": ("enjambre", "enjambres", "swarm", "carril", "carriles", "lane", "lanes", "coordinador", "coordinator", "subagente", "subagent"),
    "oracle_verifier": ("oraculo", "oracle", "determinista", "deterministic", "deterministic_oracle", "verified_oracle", "verificador", "verifier"),
    "trust_lattice": ("reticulo de confianza", "nivel de confianza", "confianza", "trust", "trust_level", "trust_rank", "untrusted", "no fiable", "provenance", "procedencia", "min_trust"),
    "bilingual_search": ("bilingue", "espanol", "cross_lingual", "bilingual", "concepto", "conceptos", "rrf", "fusion de rangos"),
    "embedding_vector": ("vector", "vectores", "embedding", "embeddings", "coseno", "cosine", "sqlite_vec", "int8", "cuantizacion", "quantize", "semantica", "semantic"),
    "hit_feedback": ("hit_count", "bucle de retroalimentacion", "feedback_loop", "update_hits", "popularidad", "popularity"),
    "hygiene_cleanup": ("higiene", "limpieza", "depuracion de memoria", "hygiene", "nrem", "prune", "podar", "compact"),
    "speculation_turn": ("especulacion", "no verificado", "unverified_turn", "alucinacion", "hallucination", "speculation"),
    "ace_utility": ("utilidad", "helpful", "harmful", "util", "danino", "danina", "autograduacion", "self_grading", "ace"),
    # --- Concurrency, Async, Reliability & Systems ---
    "retry_backoff": ("reintento", "reintentos", "reintentar", "retroceso", "backoff", "retry", "retries", "exponential_backoff", "jitter", "fluctuacion"),
    "timeout_ttl": ("caducidad", "expiracion", "expirar", "vencimiento", "tiempo de espera", "tiempo limite", "timeout", "timeouts", "ttl", "deadline", "inactividad", "inactivity", "expires_at"),
    "concurrency_threads": ("concurrencia", "concurrente", "hilo", "hilos", "hebra", "hebras", "multihilo", "thread", "threads", "threading", "multithread", "paralelo", "paralelismo", "parallel"),
    "lock_mutex": ("bloqueo", "bloqueos", "cerrojo", "candado", "interbloqueo", "mutex", "rlock", "lock", "locks", "deadlock", "contention", "contencion", "busy_timeout", "begin_immediate"),
    "async_coroutine": ("asincrono", "asincrona", "asincronia", "corrutina", "bucle de eventos", "async", "await", "asyncio", "coroutine", "event_loop", "nonblocking"),
    "crash_recovery": ("caida de servicio", "caida del servidor", "caida", "colapso", "cierre abrupto", "recuperacion", "crash", "sigkill", "crash_recovery", "recovery", "resiliencia", "resilience", "power_loss"),
    "queue_buffer": ("cola de mensajes", "cola fifo", "cola de tareas", "cola", "colas", "bufer", "buffer", "queue", "fifo", "lifo", "deque", "ring_buffer", "anillo"),
    "batch_stream": ("lote", "lotes", "procesamiento por lotes", "flujo", "batch", "batches", "streaming", "stream", "chunk", "fragmento"),
    "rate_limit": ("limite de tasa", "limitador", "estrangulamiento", "rate_limit", "ratelimit", "throttle", "throttling", "token_bucket", "leaky_bucket", "http 429", "error 429"),
    "scheduler_cron": ("planificador", "programador", "cron", "temporizador", "scheduler", "schedule", "timer", "intervalo", "interval", "periodic"),
    "subprocess_daemon": ("subproceso", "demonio", "proceso en segundo plano", "subprocess", "daemon", "pid", "spawn", "fork", "signal", "senal"),
    "pool_lru": ("piscina de conexiones", "pool", "lru", "expulsion", "desalojo", "evict", "eviction", "max_open", "bounded"),
    "checkpoint_fsync": ("punto de control", "instantanea", "volcado", "checkpoint", "snapshot", "fsync", "flush", "durabilidad", "durability", "atomic", "atomico", "os_replace"),
    "idempotency": ("idempotente", "idempotencia", "idempotent", "idempotency", "rejugar", "replay", "repetible"),
    "memory_ram_vram": ("ram", "vram", "gpu", "cpu", "metal", "mlx", "oom", "memoria unificada", "memory_leak", "fuga de memoria"),
    "os_sleep_lock": ("suspension del sistema", "reposo del sistema", "suspension", "reposo", "bloqueo de pantalla", "lock_all", "os_sleep", "sleep_lock", "willsleepnotification", "screen_lock", "zeroize", "zeroizar"),
    # --- Security, Cryptography, Auth & Compliance ---
    "aes_encryption": ("cifrado", "cifrar", "encriptado", "encriptar", "descifrado", "descifrar", "criptografia", "encrypt", "encrypted", "encryption", "decrypt", "decryption", "aes", "gcm", "aesgcm", "aead", "cryptography", "ciphertext"),
    "plaintext_ban": ("texto plano", "sin cifrar", "en claro", "plaintext", "cleartext", "memory_md", "export_markdown"),
    "key_management": ("clave", "claves", "llave", "llaves", "llavero", "dek", "kek", "key", "keys", "keychain", "dpapi", "kms", "key_provider", "rotacion de clave", "key_rotation", "cryptprotectdata"),
    "nonce_aad": ("nonce", "aad", "etiqueta de autenticacion", "invalidtag", "initialization_vector", "vector de inicializacion", "auth_tag"),
    "secret_scrubber": ("secreto", "secretos", "credencial", "credenciales", "contrasena", "contrasenas", "password", "apikey", "api_key", "secret", "secrets", "scrubber", "scrub", "redact", "redactado", "redacted", "enmascarar", "fuga de secretos", "model_iq"),
    "pii_privacy": ("pii", "datos personales", "privacidad", "iban", "ssn", "correo electronico", "email", "gdpr", "rgpd", "anonimizar"),
    "jwt_bearer": ("jwt", "bearer", "oauth", "oauth2", "token de acceso", "access_token", "refresh_token", "basic_auth", "cabecera authorization"),
    "pem_tls": ("pem", "clave privada", "private_key", "rsa", "ecdsa", "ed25519", "certificado", "certificate", "tls", "ssl", "https", "x509"),
    "auth_http": ("autenticacion", "autenticar", "autorizacion", "autorizar", "permisos", "auth", "authentication", "authorization", "http 401", "http 403", "unauthorized", "forbidden", "local_token"),
    "acl_rbac": ("acl", "rbac", "rol", "roles", "politica de acceso", "policy", "privilegio", "privilege", "scope", "alcance"),
    "csrf_cors": ("csrf", "cors", "rebinding", "dns_rebinding", "sec_fetch_site", "same_origin", "origin", "referer", "cabecera host", "cross_site"),
    "ssrf_xss": ("ssrf", "xss", "html_escape", "xml_escape", "escapar atributos", "sanitizar", "sanitize", "inyeccion sql", "sqli"),
    "tenant_isolation": ("aislamiento", "cliente", "inquilino", "multicliente", "tenant", "multitenant", "namespace", "espacio de nombres", "isolation", "cross_client", "segregacion"),
    "purge_shred": ("purga", "purgar", "triturar", "borrado seguro", "destruir", "olvidar", "purge", "shred", "wipe", "forget", "receipt", "recibo", "audit_receipt"),
    "audit_log": ("auditoria", "auditar", "bitacora", "audit_log", "compliance", "cumplimiento", "trazabilidad"),
    "integrity_hash": ("integridad", "manipulacion", "manipulado", "alterado", "corrupto", "corrupcion", "checksum", "sha256", "hmac", "blake2b", "digest", "integrity", "tamper", "tampered", "corrupted"),
    "path_traversal": ("recorrido de ruta", "path_traversal", "symlink", "enlace simbolico", "escape de directorio", "path_outside_repo", "dotdot"),
    "file_permissions": ("chmod", "0600", "0700", "permisos de archivo", "solo propietario", "owner_only", "umask"),
    # --- Database, Storage, Files & Search ---
    "sqlite_wal": ("sqlite", "sqlite3", "wal", "write_ahead_log", "pragma", "integrity_check", "serialize", "deserialize", "db_enc", "wal_enc"),
    "sql_query": ("sql", "consulta", "consultas", "tabla", "tablas", "columna", "columnas", "fila", "filas", "join", "select", "insert", "update", "delete", "where", "transaccion", "transaction", "commit", "rollback"),
    "db_connection": ("postgres", "postgresql", "mysql", "mariadb", "mongodb", "redis", "amqp", "cockroachdb", "cadena de conexion", "connection_url", "db_credentials"),
    "schema_migration": ("esquema", "esquemas", "migracion", "migraciones", "alter_table", "schema", "migration", "migrate", "backwards_compatible", "retrocompatible"),
    "trigger_immutable": ("disparador", "trigger", "inmutable", "inmutabilidad", "immutable", "append_only", "solo adicion"),
    "fts_bm25": ("fts", "fts5", "bm25", "texto completo", "full_text", "porter", "unicode61", "match", "busqueda lexica", "lexical"),
    "engram_symbol": ("engram", "byte_engram", "huella", "fingerprint", "rolling_hash", "camelcase", "snake_case", "identificador", "identifier"),
    "file_anchor": ("ancla", "anclas", "anclado", "file_anchors", "archivo", "archivos", "fichero", "ficheros", "ruta de archivo", "rutas de archivo", "ruta", "rutas", "path", "mtime", "hash_drift", "stat_drift"),
    "file_io": ("lectura de archivo", "escritura de archivo", "directorio", "directorios", "carpeta", "disco", "filesystem", "read_file", "write_file", "unlink", "rename"),
    "encoding_bom": ("codificacion", "encoding", "utf8", "utf-8", "bom", "unicode", "unicodedecodeerror", "ascii", "diacriticos", "diacritics", "crlf", "lf"),
    "git_vcs": ("git", "repositorio", "repo", "rama git", "rama de git", "rama", "branch", "commit", "diff", "porcelain", "git_status", "dirty", "worktree", "git_head", "git_sha", "merge", "rebase", "cherry_pick"),
    "semver_version": ("semver", "version", "versiones", "versionado", "versioning", "monotonico", "monotonic", "changelog", "release", "lanzamiento"),
    # --- Networking, APIs, Serialization & UI ---
    "http_rest": ("http", "https", "endpoint", "endpoints", "rest", "api", "fastapi", "uvicorn", "starlette", "route", "rutas http", "peticion", "solicitud", "request", "respuesta", "response"),
    "http_status": ("codigo de estado", "status_code", "http 200", "http 400", "http 404", "http 422", "http 500", "http 502", "http 503", "not_found", "bad_request", "service_unavailable"),
    "http_headers": ("cabecera", "cabeceras", "encabezado", "encabezados", "header", "headers", "content_type", "user_agent", "x_apex"),
    "network_socket": ("puerto", "puertos", "port", "ports", "socket", "tcp", "udp", "dns", "localhost", "127.0.0.1", "proxy", "puente", "bridge", "tunnel", "tunel"),
    "sse_webhook": ("sse", "server_sent_events", "websocket", "webhook", "webhooks", "notificacion", "notification", "push", "pull"),
    "json_format": ("json", "jsonl", "jsondecodeerror", "json_schema", "payload", "carga util", "serializar", "deserializar", "serialize", "deserialize"),
    "xml_html": ("xml", "html", "dom", "etiqueta", "etiquetas", "tag", "tags", "atributo", "atributos", "attribute", "svg", "css"),
    "csv_yaml_toml": ("csv", "yaml", "yml", "toml", "ini", "markdown", "parser", "parsear", "analizador", "codec", "base64", "regex", "expresion regular"),
    "web_ui": ("interfaz", "interfaz web", "pestana", "pestanas", "tab", "tabs", "boton", "botones", "inspector", "panel", "web_ui", "frontend", "javascript", "node", "browser", "navegador"),
    "desktop_app": ("aplicacion de escritorio", "desktop", "swiftui", "swift", "app_bundle", "macos", "windows", "app_support", "localappdata"),
    # --- Code Quality, Architecture, Testing & Debugging ---
    "bug_exception": ("bug", "bugs", "defecto", "excepcion", "exception", "traceback", "stacktrace", "traza", "fallo", "fallos", "error_code", "codigo de error"),
    "syntax_type_err": ("sintaxis", "syntaxerror", "typeerror", "valueerror", "keyerror", "attributeerror", "importerror", "modulenotfounderror", "permissionerror", "runtimeerror"),
    "counterexample_fix": ("contrajemplo", "counterexample", "parche", "patch", "bugfix", "corregir", "correccion", "reparar", "repair", "depurar", "debug", "root_cause", "causa raiz"),
    "unit_testing": ("prueba", "pruebas", "test", "tests", "pytest", "unittest", "testclient", "aserto", "assertion", "fixture", "mock", "regresion", "regression", "cobertura", "coverage", "smoke"),
    "benchmark_metrics": ("benchmark", "evaluacion", "eval", "metrica", "metricas", "metrics", "latencia", "latency", "p50", "p95", "p99", "throughput", "rendimiento", "performance", "bottleneck", "cuello de botella"),
    "code_symbols": ("funcion", "funciones", "metodo", "metodos", "simbolo", "simbolos", "firma", "firmas", "signature", "function", "method", "symbol", "callable", "callback", "decorator", "decorador"),
    "contracts_invariants": ("contrato", "contratos", "invariante", "invariantes", "restriccion", "restricciones", "especificacion", "contract", "invariant", "constraint", "constraints", "spec", "specification", "postcondition", "precondition"),
    "refactor_arch": ("refactorizar", "refactorizacion", "arquitectura", "modulo", "modulos", "paquete", "paquetes", "dependencia", "dependencias", "refactor", "architecture", "module", "package", "dependency", "interface", "abstract", "abc"),
    "config_env": ("configuracion", "config", "entorno", "variable de entorno", "env", "environ", "feature_flag", "flag", "bandera", "por defecto", "default", "opt_in", "fail_closed"),
    # --- Domain: Finance, Math, Events, Graphs & Packaging ---
    "tax_vat": ("impuesto", "impuestos", "iva", "tasa fiscal", "retencion", "tax", "vat", "reverse_charge", "fiscal"),
    "fee_billing": ("comision", "comisiones", "tarifa", "tarifas", "factura", "facturacion", "cobro", "pago", "pagos", "fee", "fees", "billing", "invoice", "payment", "payflow", "pricing", "precio", "coste", "costo", "cost"),
    "decimal_rounding": ("redondeo", "redondear", "decimal", "decimales", "centimos", "centavos", "precision", "permille", "porcentaje", "rounding", "round_half_even", "round_half_up", "cents", "float", "fixed_point"),
    "ledger_account": ("libro mayor", "contabilidad", "asiento", "saldo", "cuenta", "conciliacion", "moneda", "divisa", "ledger", "account", "accounts", "balance", "reconcile", "currency", "vault", "boveda"),
    "event_bus": ("bus de eventos", "evento", "eventos", "publicar", "suscribir", "cola de mensajes", "dead_letter", "dlq", "event_bus", "pubsub", "publish", "subscribe", "topic", "topico"),
    "dag_graph": ("grafo", "grafos", "dag", "nodo", "nodos", "arista", "aristas", "ciclo", "topologico", "dependencias ciclicas", "graph", "node", "edge", "cycle", "topological", "dagops"),
    "routing_dispatch": ("enrutamiento", "enrutar", "enrutador", "despachador", "routing", "router", "dispatch", "dispatcher", "balancer", "load_balancer", "fallback", "respaldo"),
    "installer_pkg": ("instalador", "instalar", "empaquetado", "despliegue", "desplegar", "arranque", "arrancar", "reiniciar", "reinicio", "detener", "installer", "install", "bootstrap", "deploy", "dmg", "powershell", "ps1", "bash", "zsh", "venv", "pip", "uv", "requirements"),
    "codesign_updater": ("codesign", "firma de codigo", "firmado", "notarizacion", "actualizador", "actualizacion", "updater", "auto_update", "launchagent", "plist", "launchctl", "rollback", "reversion"),
    "linter_format": ("linter", "ruff", "flake8", "mypy", "py_compile", "compilar", "compile", "lint", "formato", "format", "bytecode", "pycache"),
    "pagination_filter": ("paginacion", "paginar", "cursor", "desplazamiento", "filtro", "filtrar", "ordenar", "ordenacion", "pagination", "cursor", "offset", "limit", "filter", "sort", "sorted"),
    "compression": ("compresion", "comprimir", "descomprimir", "gzip", "zlib", "zstd", "lz4", "compress", "decompress", "archive", "tar", "zip"),
    "logging_telemetry": ("telemetria", "metricas de uso", "registro", "trazado", "observabilidad", "telemetry", "tracing", "observability", "logging", "logger", "span", "profiler"),
    "session_lifecycle": ("sesion", "sesiones", "turno", "turnos", "ciclo de vida", "session", "session_id", "turn", "turn_index", "lifecycle", "stateless", "sin estado", "stateful"),
    "validation_sanitize": ("validacion", "validar", "validador", "esquema de entrada", "validation", "validate", "validator", "coerce", "normalizar", "normalize", "strict", "estricto"),
    "caching_invalidation": ("invalidacion de cache", "caducidad de cache", "cache_hit", "cache_miss", "acierto de cache", "fallo de cache", "hit_ratio", "memoize", "warm_cache", "cold_cache"),
    "disk_storage": ("almacenamiento", "espacio en disco", "tamano de archivo", "directorio temporal", "storage", "disk_space", "file_size", "tmp", "scratch", "backup", "copia de seguridad", "respaldo"),
    "network_protocol": ("protocolo", "trama", "paquete de red", "multiplexor", "netmux", "framing", "protocol", "frame", "mux", "keepalive", "handshake", "reconexion", "reconnect"),
    "error_handling": ("manejo de errores", "captura de errores", "recuperacion de error", "error_handling", "try_except", "raise", "lanzar excepcion", "fail_fast", "graceful_degradation"),
    "ui_feedback": ("retroalimentacion", "voto", "valoracion", "positivo", "negativo", "pulgar", "feedback", "upvote", "downvote", "rating", "badge", "insignia"),
    "search_ranking": ("relevancia", "clasificacion", "puntuacion", "umbral", "relevance", "ranking", "score", "min_score", "threshold", "top_k", "mrr", "recall_at_k"),
    "cron_idle": ("inactivo", "tiempo ocioso", "alimentacion ac", "bateria", "idle", "idle_seconds", "ac_power", "in_flight", "en vuelo", "background", "segundo plano"),
    "diff_patch": ("diferencia", "diferencias", "hunk", "search_replace", "unified_diff", "editar archivo", "edicion quirurgica", "surgical_edit", "git_diff"),
    # --- Additional Granular Engineering, Cloud, Data, ML & Language Concepts (~80 more -> ~196 total) ---
    "docker_container": ("contenedor", "contenedores", "docker", "dockerfile", "docker compose", "docker_compose", "imagen docker", "container", "containers", "podman"),
    "kubernetes_k8s": ("kubernetes", "k8s", "pod", "pods", "clúster", "cluster", "helm", "ingress", "despliegue k8s", "kubectl"),
    "ci_cd_pipeline": ("integracion continua", "despliegue continuo", "ci/cd", "cicd", "github_actions", "gitlab_ci", "workflow", "pipeline", "artefacto", "artifact"),
    "graphql_rpc": ("graphql", "grpc", "protobuf", "rpc", "jsonrpc", "mutacion", "mutation", "resolver", "esquema graphql"),
    "cookies_csp": ("cookie", "cookies", "csp", "content_security_policy", "httponly", "samesite", "session_cookie"),
    "dns_cdn": ("dns", "cdn", "dominio", "subdominio", "domain", "subdomain", "cname", "resolucion dns", "cloudflare", "cloudfront"),
    "sharding_replica": ("fragmentacion", "sharding", "shard", "replicacion", "replica", "particion", "partition", "partitioning", "read_replica"),
    "acid_isolation": ("acid", "atomicidad", "consistencia", "aislamiento transaccional", "serializable", "read_committed", "mvcc", "dirty_read"),
    "foreign_key_join": ("clave foranea", "llave foranea", "foreign_key", "clave primaria", "primary_key", "indice compuesto", "composite_index", "constraint", "restriccion sql"),
    "orm_migrations": ("orm", "sqlalchemy", "alembic", "django_orm", "prisma", "entidad", "entity", "repositorio orm", "seeding"),
    "timezone_utc": ("zona horaria", "huso horario", "timezone", "utc", "iso8601", "epoch", "timestamp", "marca de tiempo", "calendario", "datetime", "tzinfo"),
    "regex_parsing": ("expresion regular", "expresiones regulares", "regex", "regexp", "patron", "pattern", "captura", "backtracking", "catastrophic_backtracking"),
    "string_unicode": ("cadena", "cadenas", "subcadena", "substring", "regex_match", "whitespace", "espacio en blanco", "normalizacion unicode", "nfkd", "nfc"),
    "cli_stdio": ("linea de comandos", "cli", "argumento", "argumentos", "argparse", "stdin", "stdout", "stderr", "codigo de salida", "exit_code", "returncode"),
    "env_dotenv": ("dotenv", "archivo env", "secretos de entorno", "os_environ", "exportar variable", "env_var", "env_vars"),
    "python_typing": ("tipado", "anotacion de tipo", "typing", "dataclass", "pydantic", "protocol", "generic", "mypy", "pyright", "type_hint"),
    "python_runtime": ("python", "cpython", "venv", "virtualenv", "pyproject", "pip_install", "wheel", "setuptools", "gil", "importlib"),
    "python_iterators": ("generador", "generadores", "iterador", "iteradores", "comprension", "generator", "iterator", "yield", "context_manager", "contextlib"),
    "javascript_ts": ("typescript", "javascript", "nodejs", "npm", "pnpm", "vite", "webpack", "esm", "commonjs", "promise", "promesa"),
    "react_frontend": ("react", "vue", "svelte", "componente", "componentes", "component", "hook", "estado ui", "renderizado", "render", "rehydration"),
    "canvas_webgl": ("canvas", "webgl", "threejs", "shader", "shaders", "textura", "malla", "mesh", "fps", "animacion", "animation", "viewport"),
    "css_layout": ("flexbox", "grid", "estilos", "hoja de estilos", "stylesheet", "responsive", "responsivo", "media_query", "z_index", "contraste"),
    "rust_ffi": ("rust", "cargo", "crate", "ffi", "ctypes", "cffi", "puntero", "pointer", "unsafe", "borrow_checker", "bindgen"),
    "swift_apple": ("xcode", "swiftc", "appkit", "cocoa", "foundation", "nsworkspace", "apple_silicon", "arm64", "universal_binary"),
    "linux_posix": ("posix", "linux", "systemd", "cronjob", "inode", "descriptor de archivo", "file_descriptor", "fd", "pipe", "tuberia", "fifo_pipe"),
    "windows_win32": ("win32", "registry", "registro de windows", "appdata", "localappdata", "msi", "exe", "winget", "cmd", "ntfs"),
    "llm_inference": ("inferencia", "inference", "prefill", "decode", "decodificacion", "logits", "softmax", "temperatura", "temperature", "top_p", "top_k", "sampling", "muestreo"),
    "spec_decoding": ("decodificacion especulativa", "speculative", "draft_model", "borrador", "dflash", "aceptacion", "acceptance_rate", "verificacion paralela"),
    "model_quant": ("cuantizar", "cuantizacion", "gguf", "mlx_4bit", "q4_k", "q8_0", "fp16", "bf16", "int4", "perplexity", "perplejidad"),
    "moe_experts": ("mezcla de expertos", "moe", "experto", "expertos", "expert", "experts", "router_moe", "gating", "sparse"),
    "lora_finetune": ("lora", "qlora", "ajuste fino", "finetune", "fine_tuning", "adaptador", "adapter", "pesos", "weights", "safetensors", "checkpoint_weights"),
    "rag_chunking": ("rag", "chunking", "fragmentacion de texto", "ventana deslizante", "sliding_window", "rerank", "reranker", "reordenar", "hybrid_search"),
    "graph_traversal": ("bfs", "dfs", "dijkstra", "camino mas corto", "shortest_path", "arbol", "tree", "b_tree", "trie", "radix_tree", "heap", "monticulo"),
    "sorting_search": ("busqueda binaria", "binary_search", "bisect", "quicksort", "mergesort", "heapsort", "complejidad", "complexity", "big_o"),
    "hash_table": ("tabla hash", "diccionario", "hashmap", "dict", "colision", "collision", "bloom_filter", "filtro de bloom", "rolling_fingerprint"),
    "memory_mgmt": ("recolector de basura", "garbage_collection", "gc", "referencia circular", "weakref", "buffer_overflow", "desbordamiento", "slice"),
    "network_tls": ("certificado autofirmado", "self_signed", "ca_bundle", "mtls", "sni", "cipher_suite", "handshake_tls", "verify_ssl"),
    "http_retry_codes": ("http 504", "gateway_timeout", "bad_gateway", "too_many_requests", "service_unavailable", "circuit_open", "retry_after"),
    "http_streaming": ("chunked", "transfer_encoding", "text_event_stream", "keep_alive", "long_polling", "backpressure", "contrapresion"),
    "api_versioning": ("deprecado", "obsoleto api", "deprecated", "deprecation", "v1", "v2", "breaking_change", "cambio incompatible", "compatibilidad"),
    "feature_rollout": ("despliegue canario", "canary", "blue_green", "a_b_test", "experimento", "experiment", "kill_gate", "puerta de salida", "guarda"),
    "telemetry_alerts": ("alerta", "alertas", "alert", "alerts", "prometheus", "grafana", "opentelemetry", "otel", "sentry", "healthcheck", "comprobacion de salud"),
    "backup_restore": ("restaurar", "restauracion", "restore", "exportar", "importar", "dump", "volcado de bd", "point_in_time", "pitr"),
    "webhook_signing": ("firma de webhook", "hmac_sha256", "replay_attack", "ataque de repeticion", "timestamp_tolerance", "verify_signature"),
    "oauth_sso": ("sso", "saml", "oidc", "openid", "pkce", "id_token", "client_id", "client_secret", "redirect_uri"),
    "rate_quota": ("cuota mensual", "presupuesto", "budget_cap", "spending_limit", "hard_cap", "soft_cap", "burst", "rafaga"),
    "pagination_api": ("next_page", "page_size", "page_token", "has_more", "total_count", "keyset_pagination"),
    "file_locking": ("flock", "fcntl", "lockfile", "archivo de bloqueo", "pidfile", "exclusive_lock", "shared_lock"),
    "temp_files": ("archivo temporal", "tempfile", "tmp_path", "namedtemporaryfile", "mkdtemp", "atomic_write", "rename_atomic"),
    "symlink_mounts": ("punto de montaje", "mount", "realpath", "readlink", "is_symlink", "is_relative_to", "canonical_path"),
    "charset_locale": ("locale", "localizacion", "i18n", "l10n", "traduccion", "translation", "charset", "latin1", "iso_8859"),
    "email_smtp": ("smtp", "imap", "correo", "remitente", "destinatario", "sender", "recipient", "dkim", "spf", "mime"),
    "cron_retry_dlq": ("cola de mensajes fallidos", "dead_letter_queue", "reprocesar", "reprocess", "redrive", "poison_pill"),
    "state_machine": ("maquina de estados", "state_machine", "fsm", "transicion", "transition", "estado inicial", "estado terminal"),
    "dependency_inject": ("inyeccion de dependencias", "dependency_injection", "factory", "fabrica", "singleton", "provider", "proveedor", "plugin"),
    "middleware_hook": ("middleware", "interceptor", "filtro http", "lifespan", "startup_event", "shutdown_event", "teardown"),
    "cors_preflight": ("preflight", "options", "access_control_allow_origin", "allow_credentials", "allow_headers"),
    "websocket_rtc": ("webrtc", "ws", "wss", "ping_pong", "heartbeat", "latido", "disconnect", "desconexion"),
    "binary_packing": ("struct", "big_endian", "little_endian", "endianness", "bytearray", "memoryview", "bytes", "varint", "tlv"),
    "checksum_crc": ("crc32", "md5", "sha1", "sha512", "xxhash", "murmurhash", "adler32", "merkle"),
    "diff_merge": ("conflicto de fusion", "merge_conflict", "three_way_merge", "fast_forward", "ff_only", "stash", "bisect_git"),
    "code_review": ("revision de codigo", "pull_request", "redteam", "red_team", "auditoria de codigo", "security_review"),
    "docs_readme": ("documentacion", "readme", "contributing", "docstring", "comentario", "markdown_doc", "changelog_md"),
    "fuzz_testing": ("fuzz", "fuzzing", "property_based", "hypothesis", "stress_test", "prueba de estres", "carga", "load_test", "torture"),
    "sandbox_exec": ("entorno aislado", "caja de arena", "sandbox", "seccomp", "chroot", "jail", "restricted_exec", "subprocess_timeout"),
    "metrics_stats": ("mediana", "percentil", "promedio", "desviacion", "varianza", "median", "percentile", "mean", "stddev", "histogram"),
    "financial_fx": ("tipo de cambio", "exchange_rate", "fx", "conversion de divisa", "multi_currency", "settlement", "liquidacion"),
    "audit_immutable": ("registro inmutable", "tamper_evident", "hash_chain", "cadena de hashes", "append_only_log", "worm"),
    "secrets_vault": ("gestor de secretos", "secrets_manager", "vault_kv", "envelope_encryption", "cifrado de sobre", "master_key"),
    "memory_ttl_gc": ("recoleccion", "expirado", "expired", "ttl_seconds", "retention", "retencion", "politica de retencion", "data_retention"),
    "proxy_gateway": ("puerta de enlace", "api_gateway", "reverse_proxy", "proxy inverso", "upstream", "downstream", "forwarding"),
    "browser_dom": ("playwright", "puppeteer", "chromium", "headless", "selector", "xpath", "screenshot", "captura de pantalla"),
    "svg_graphics": ("svg", "vectorial", "path_svg", "viewbox", "poligono", "gradient", "gradiente", "raster", "png"),
    "audio_media": ("audio", "video", "ffmpeg", "pcm", "wav", "mp3", "codec_media", "transcode", "sample_rate"),
    "image_vision": ("imagen", "imagenes", "ocr", "vision", "pixel", "resolucion", "thumbnail", "miniatura", "pillow", "opencv"),
    "math_linear": ("matriz", "matrices", "matrix", "tensor", "dot_product", "producto escalar", "norma", "l2_norm", "svd", "pca"),
    "probability_ml": ("probabilidad", "distribucion", "entropia", "kl_divergence", "calibracion", "calibration", "brier", "roc_auc"),
    "compiler_ast": ("ast", "arbol sintactico", "lexer", "parser_ast", "bytecode", "opcode", "jit", "llvm", "wasm"),
    "database_vacuum": ("vacuum", "checkpoint_wal", "wal_autocheckpoint", "page_size", "cache_size", "mmap_size", "analyze_sql"),
    "error_taxonomy": ("error transitorio", "transient_error", "error permanente", "fatal_error", "retryable", "reintentable", "non_retryable"),
}

# Everyday polysemous single-word terms that mean non-CS things in ordinary prose
# (e.g. "ruta de senderismo", "cola de carpintero", "caída del Imperio Romano",
# "moneda oficial", "candado de maleta", "rama del pino", "suspensión trasera").
# These ONLY activate their concept when the text ALSO contains at least one
# unambiguous CS/SE concept (strict term or compound technical phrase) OR a code symbol!
CONTEXTUAL_POLYSEMOUS_TERMS: frozenset[str] = frozenset(
    {
        "moneda", "monedas", "cuenta", "cuentas", "caida", "caidas", "colapso",
        "ruta", "rutas", "cola", "colas", "candado", "candados", "rama", "ramas",
        "diferencia", "diferencias", "animacion", "animaciones", "animation",
        "summary", "resumen", "resumenes", "resumir", "arbol", "arboles", "tree",
        "puente", "bridge", "peso", "pesos", "pantalla", "ventana", "ventanas",
        "bateria", "pago", "pagos", "precio", "voto", "votos", "positivo", "negativo",
        "imagen", "imagenes", "audio", "video", "correo", "anillo", "cubeta", "carga",
        "alerta", "alertas", "lento", "velocidad", "borde", "filtro", "orden", "estilo",
        "canal", "senal", "firma", "raiz", "ciclo", "flujo", "lote", "boveda", "trama",
        "corte", "salto", "malla", "textura", "poligono", "recibo", "mediana", "promedio",
        "calendario", "traduccion", "historia", "suspension", "reposo", "sleep", "sleeping",
        "compose", "warm", "cold", "pipe", "ring", "burst", "mount", "host", "origin",
        "turn", "window", "stream", "draft", "lane", "zone", "layer", "weight", "weights",
        "round", "balance", "account", "vault", "dirty", "sucio", "head", "kill",
        "panel", "boton", "botones", "estado", "tabla", "fila", "columna", "tag", "tags",
        "pulgar", "valoracion", "guia", "regla", "reglas", "llave", "llaves", "escenario",
        "patron", "captura", "cadena", "cadenas", "promesa", "componente", "componentes",
        "mantenimiento", "limpieza", "retencion", "piscina", "grupo", "caja", "puerta",
        "latido", "desconexion", "conflicto", "fusion", "comentario", "miniatura",
        "resolucion", "producto", "norma", "entropia", "varianza", "distribucion",
        "probabilidad", "transicion", "fabrica", "proveedor", "remitente", "destinatario",
        "olvidar", "olvidado", "olvidada", "forget", "borrar", "borrado", "eliminar", "destruir",
        "cookie", "cookies", "cliff", "canvas", "rust", "swift", "pillow", "wheel", "fork",
        "poison", "disco", "echo", "eco", "smoke", "worm", "seed", "bill", "rat", "espanol",
        "cliente", "bandera", "asiento", "util", "utilidad", "danino", "danina", "helpful",
        "harmful", "frescura", "higiene", "confianza", "ancla", "anclas", "entorno", "dominio",
        "borrador", "recordar", "recuerdo", "recuerdos", "corregir", "reparar", "detener",
        "arrancar", "limpiar", "podar", "recortar", "reemplazar", "reemplazo", "publicar",
        "suscribir", "select", "insert", "update", "delete", "where", "push", "pull", "dump",
        "flush", "slice", "heap", "hook", "span", "frame", "node", "edge", "graph", "burst",
        "pool", "table", "row", "column", "branch", "queue", "lock", "locks", "path", "paths",
        "port", "ports", "route", "state", "scope", "role", "roles", "policy", "budget", "cost",
        "coste", "costo", "rate", "limit", "filter", "sort", "format", "formato", "header",
        "trust", "lesson", "leccion", "rule", "contract", "version", "patch", "fix", "event",
        "evento", "topic", "topico", "project", "buffer", "batch", "timer", "signal", "process",
        "index", "query", "search", "score", "rank", "model", "expert", "experto", "prompt",
        "agent", "agente", "prefix", "cache", "stale", "drift", "audit", "hash", "digest",
        "backup", "restore", "metric", "trace", "log", "logs", "parse", "escape", "cents",
        "centimos", "centavos", "tax", "fee", "ledger", "price", "payment", "client", "tenant",
        "canary", "cluster", "container", "contenedor", "pod", "image", "vision", "pixel",
        "gradient", "matrix", "matriz", "vector", "tensor", "locale", "charset", "archive",
        "storage", "disk", "alert", "badge", "rating", "feedback", "idle", "background",
        "default", "strict", "estricto", "generic", "abstract", "plugin", "factory", "provider",
        "singleton", "promise", "yield", "raise", "exportar", "importar", "restaurar",
        "ordenar", "filtrar", "expirar", "vigencia", "alcance", "cuota", "rafaga", "tuberia",
        "tunel", "tunnel", "espejo", "sombra", "hoja", "clave", "claves", "rol", "roles",
        "recurso", "recursos", "permiso", "permisos", "respuesta", "solicitud", "peticion",
    }
)

_CODE_ANCHOR_RE = re.compile(
    r"(?:`[^`]{2,}`|\b[a-zA-Z][a-zA-Z0-9]*_[a-zA-Z0-9_]+\b|\b[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*\b|\b[A-Z]{2,}_[A-Z0-9_]+\b|\b[A-Za-z0-9_./-]+\.(?:py|js|ts|tsx|json|sql|sh|ps1|md|yaml|yml|toml|rs|go|swift|enc|db)\b)"
)

# Build fast reverse lookup tables at import time
_STRICT_TERM_TO_CONCEPTS: dict[str, set[str]] = {}
_CONTEXTUAL_TERM_TO_CONCEPTS: dict[str, set[str]] = {}
_SINGLE_TERM_TO_CONCEPTS: dict[str, set[str]] = {}  # union kept for inspection
_PHRASE_PATTERNS: list[tuple[str, str]] = []  # (normalized_phrase, concept_id)


def strip_diacritics(text: str) -> str:
    """Fold Unicode diacritics cleanly (e.g. `migración` -> `migracion`, `contraseña` -> `contrasena`)."""
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", str(text))
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _light_stems(tok: str) -> tuple[str, ...]:
    """Generate lightweight normalized ES/EN stems without external libraries."""
    if len(tok) <= 3:
        return (tok,)
    out = [tok]
    # Spanish / English plurals & common suffixes
    if tok.endswith("ciones") and len(tok) > 7:
        out.append(tok[:-2])  # migraciones -> migracion
    elif tok.endswith("siones") and len(tok) > 7:
        out.append(tok[:-2])  # sesiones -> sesion
    elif tok.endswith("ces") and len(tok) > 5:
        out.append(tok[:-3] + "z")
        out.append(tok[:-1])
    elif tok.endswith("ies") and len(tok) > 4:
        out.append(tok[:-3] + "y")  # retries -> retry, queries -> query
    elif tok.endswith("es") and len(tok) > 5:
        out.append(tok[:-2])  # errores -> error
        out.append(tok[:-1])  # claves -> clave, caches -> cache
    elif tok.endswith("s") and not tok.endswith("ss") and len(tok) > 4:
        out.append(tok[:-1])

    # Common EN/ES verb/participle endings (require stem >= 4 chars so 'rating' never becomes 'rat')
    if tok.endswith("ing") and len(tok) >= 7:
        out.append(tok[:-3])
        out.append(tok[:-3] + "e")
    elif tok.endswith("ed") and len(tok) >= 6:
        out.append(tok[:-2])
        out.append(tok[:-1])
    elif tok.endswith("ados") and len(tok) > 6:
        out.append(tok[:-1])
        out.append(tok[:-4] + "ar")
    elif tok.endswith("adas") and len(tok) > 6:
        out.append(tok[:-2] + "o")
        out.append(tok[:-4] + "ar")
    elif tok.endswith("ado") and len(tok) > 5:
        out.append(tok[:-3] + "ar")
    elif tok.endswith("ada") and len(tok) > 5:
        out.append(tok[:-1] + "o")
        out.append(tok[:-3] + "ar")
    elif tok.endswith("ando") and len(tok) > 6:
        out.append(tok[:-4] + "ar")
    elif tok.endswith("iendo") and len(tok) > 7:
        out.append(tok[:-5] + "ir")
        out.append(tok[:-5] + "er")
    return tuple(dict.fromkeys(out))


def _init_concept_tables() -> None:
    seen_phrases: set[tuple[str, str]] = set()
    for cid, terms in CONCEPT_GROUPS.items():
        for raw in terms:
            norm = strip_diacritics(raw).lower().strip()
            if not norm:
                continue
            if " " in norm:
                key = (norm, cid)
                if key not in seen_phrases:
                    seen_phrases.add(key)
                    _PHRASE_PATTERNS.append(key)
            else:
                is_ctx = norm in CONTEXTUAL_POLYSEMOUS_TERMS
                target_map = _CONTEXTUAL_TERM_TO_CONCEPTS if is_ctx else _STRICT_TERM_TO_CONCEPTS
                target_map.setdefault(norm, set()).add(cid)
                _SINGLE_TERM_TO_CONCEPTS.setdefault(norm, set()).add(cid)
                for st in _light_stems(norm):
                    if len(st) >= 3:
                        st_map = (
                            _CONTEXTUAL_TERM_TO_CONCEPTS
                            if (is_ctx or st in CONTEXTUAL_POLYSEMOUS_TERMS)
                            else _STRICT_TERM_TO_CONCEPTS
                        )
                        st_map.setdefault(st, set()).add(cid)
                        _SINGLE_TERM_TO_CONCEPTS.setdefault(st, set()).add(cid)
                if "_" in norm:
                    no_us = norm.replace("_", " ")
                    key = (no_us, cid)
                    if key not in seen_phrases:
                        seen_phrases.add(key)
                        _PHRASE_PATTERNS.append(key)


_init_concept_tables()


def _normalize_for_concepts(text: str) -> tuple[str, list[str]]:
    if not text:
        return "", []
    # Split camelCase before lowercasing so `PrefixCacheBust` exposes `prefix`, `cache`, `bust`
    split_camel = _CAMEL_SPLIT_RE.sub(" ", str(text))
    folded = strip_diacritics(split_camel).lower()
    raw_tokens = _TOKEN_RE.findall(folded)
    tokens: list[str] = []
    for tok in raw_tokens:
        if tok in _BILINGUAL_STOPWORDS:
            continue
        tokens.append(tok)
        if "_" in tok:
            for part in tok.split("_"):
                if len(part) >= 2 and part not in _BILINGUAL_STOPWORDS:
                    tokens.append(part)
    spaced = " ".join(raw_tokens)
    return spaced, tokens


def extract_bilingual_concepts(text: str) -> set[str]:
    """Extract canonical technical ES<->EN concept IDs from `text`.

    Uses two-tier precision disambiguation:
    - Strict technical terms and multi-word CS phrases activate unconditionally.
    - Everyday polysemous single words (e.g. `ruta`, `cola`, `rama`, `candado`, `caida`,
      `moneda`, `suspension`, `summary`, `diferencia`) ONLY activate when the text ALSO
      contains at least one strict CS concept OR a code symbol (`snake_case`, `CamelCase`,
      `file.py`, backticked code).
    Returns an empty set on generic/non-technical prose so unrelated queries never false-match.
    """
    spaced, tokens = _normalize_for_concepts(text)
    if not tokens:
        return set()
    strict_concepts: set[str] = set()
    contextual_concepts: set[str] = set()

    for tok in tokens:
        direct_s = _STRICT_TERM_TO_CONCEPTS.get(tok)
        if direct_s:
            strict_concepts.update(direct_s)
            continue
        direct_c = _CONTEXTUAL_TERM_TO_CONCEPTS.get(tok)
        if direct_c:
            contextual_concepts.update(direct_c)
            continue
        matched = False
        for st in _light_stems(tok):
            hit_s = _STRICT_TERM_TO_CONCEPTS.get(st)
            if hit_s:
                strict_concepts.update(hit_s)
                matched = True
                break
        if not matched:
            for st in _light_stems(tok):
                hit_c = _CONTEXTUAL_TERM_TO_CONCEPTS.get(st)
                if hit_c:
                    contextual_concepts.update(hit_c)
                    break

    if spaced:
        padded = f" {spaced} "
        for phrase, cid in _PHRASE_PATTERNS:
            if f" {phrase} " in padded:
                strict_concepts.add(cid)

    if strict_concepts:
        return strict_concepts | contextual_concepts
    if contextual_concepts and _CODE_ANCHOR_RE.search(str(text or "")):
        return contextual_concepts
    return set()


def bilingual_concept_score(
    query: str,
    doc: str,
    *,
    concept_idf: Mapping[str, float] | None = None,
) -> float:
    """Compute bounded `[0.0, 1.0]` bilingual ES<->EN technical concept relevance score.

    Strictly returns `0.0` when either text has no technical concepts or zero shared concepts.
    """
    q_concepts = extract_bilingual_concepts(query)
    if not q_concepts:
        return 0.0
    d_concepts = extract_bilingual_concepts(doc)
    if not d_concepts:
        return 0.0
    shared = q_concepts & d_concepts
    if not shared:
        return 0.0

    def _w(c: str) -> float:
        return float(concept_idf.get(c, 1.0)) if concept_idf is not None else 1.0

    q_total = sum(_w(c) for c in q_concepts)
    d_total = sum(_w(c) for c in d_concepts)
    s_total = sum(_w(c) for c in shared)
    if q_total <= 0.0 or d_total <= 0.0:
        return 0.0

    q_cov = s_total / q_total
    d_cov = s_total / d_total
    # Multi-concept overlap bonus rewards matching >=2 distinct technical concepts cleanly
    multi_bonus = min(0.18, 0.09 * (len(shared) - 1)) if len(shared) >= 2 else 0.0
    score = 0.72 * q_cov + 0.28 * d_cov + multi_bonus
    return round(min(1.0, max(0.0, score)), 6)


class BilingualConceptIndex:
    """Fast inverted index over canonical ES<->EN concepts for `<1 ms` cross-lingual recall."""

    def __init__(self, blocks: Sequence[str]) -> None:
        self.num_blocks: int = len(blocks)
        self._postings: dict[str, set[int]] = {}
        self._doc_concepts: list[frozenset[str]] = []
        for bid, blk in enumerate(blocks):
            cs = frozenset(extract_bilingual_concepts(blk))
            self._doc_concepts.append(cs)
            for c in cs:
                self._postings.setdefault(c, set()).add(bid)

    def _idf(self, concept: str) -> float:
        df = len(self._postings.get(concept, ()))
        if df <= 0 or self.num_blocks <= 0:
            return 0.0
        return math.log((self.num_blocks + 1.0) / (df + 0.5)) + 1.0

    def score_top_k(
        self,
        query: str,
        *,
        top_k: int = 64,
        max_df_ratio: float = 0.50,
    ) -> list[tuple[int, float, list[str]]]:
        """Return up to `top_k` `(block_id, score, matched_concepts)` sorted by descending score."""
        q_concepts = extract_bilingual_concepts(query)
        if not q_concepts or self.num_blocks == 0:
            return []

        df_cap = max(4, int(self.num_blocks * max_df_ratio)) if self.num_blocks >= 10 else self.num_blocks
        cand_hits: dict[int, list[str]] = {}
        q_weights: dict[str, float] = {}

        for c in q_concepts:
            bids = self._postings.get(c)
            if not bids:
                q_weights[c] = 1.0
                continue
            if len(bids) > df_cap:
                q_weights[c] = 0.25
                continue
            w = self._idf(c)
            q_weights[c] = w
            for bid in bids:
                cand_hits.setdefault(bid, []).append(c)

        if not cand_hits:
            return []

        q_total = sum(q_weights.values()) or 1.0
        scored: list[tuple[int, float, list[str]]] = []
        for bid, matched in cand_hits.items():
            d_cs = self._doc_concepts[bid]
            s_w = sum(q_weights.get(c, 1.0) for c in matched)
            d_w = sum(self._idf(c) for c in d_cs) or 1.0
            q_cov = min(1.0, s_w / q_total)
            d_cov = min(1.0, s_w / d_w)
            multi_bonus = min(0.18, 0.09 * (len(matched) - 1)) if len(matched) >= 2 else 0.0
            sc = min(1.0, 0.72 * q_cov + 0.28 * d_cov + multi_bonus)
            if sc > 0.0:
                scored.append((bid, round(sc, 6), sorted(matched)))

        scored.sort(key=lambda t: (-t[1], t[0]))
        return scored[: int(top_k)]


# ---------------------------------------------------------------------------
# Optional Dense Vector Quantization, Cosine Similarity & RRF
# ---------------------------------------------------------------------------

_INT8_HDR = struct.Struct(">fI")  # scale(float32) + dim(uint32)


def has_sqlite_vec() -> bool:
    """Return True if optional `sqlite_vec` extension package is importable."""
    try:
        import sqlite_vec  # type: ignore[import-not-found]  # noqa: F401

        return True
    except Exception:
        return False


def quantize_embedding_int8(vec: Sequence[float]) -> bytes:
    """Quantize a float embedding vector into compact signed-int8 binary blob."""
    if not vec:
        return b""
    floats = [float(x) for x in vec]
    max_abs = max((abs(x) for x in floats), default=0.0)
    scale = (max_abs / 127.0) if max_abs > 1e-12 else 1.0
    qvals = [max(-127, min(127, int(round(x / scale)))) for x in floats]
    return _INT8_HDR.pack(scale, len(qvals)) + struct.pack(f">{len(qvals)}b", *qvals)


def dequantize_embedding_int8(blob: bytes) -> list[float]:
    """Dequantize a compact int8 embedding blob back into floats."""
    if not blob or len(blob) < _INT8_HDR.size:
        return []
    scale, dim = _INT8_HDR.unpack_from(blob, 0)
    if dim <= 0 or len(blob) != _INT8_HDR.size + dim:
        return []
    qvals = struct.unpack_from(f">{dim}b", blob, _INT8_HDR.size)
    return [float(q) * scale for q in qvals]


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity in `[-1.0, 1.0]` between two float sequences."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for a, b in zip(vec_a, vec_b):
        fa = float(a)
        fb = float(b)
        dot += fa * fb
        na += fa * fa
        nb += fb * fb
    if na <= 1e-18 or nb <= 1e-18:
        return 0.0
    return max(-1.0, min(1.0, dot / math.sqrt(na * nb)))


def cosine_similarity_int8(blob_a: bytes, blob_b: bytes) -> float:
    """Compute cosine similarity directly between two quantized int8 blobs."""
    if not blob_a or not blob_b or len(blob_a) < _INT8_HDR.size or len(blob_b) < _INT8_HDR.size:
        return 0.0
    _sa, dim_a = _INT8_HDR.unpack_from(blob_a, 0)
    _sb, dim_b = _INT8_HDR.unpack_from(blob_b, 0)
    if dim_a <= 0 or dim_a != dim_b:
        return 0.0
    if len(blob_a) != _INT8_HDR.size + dim_a or len(blob_b) != _INT8_HDR.size + dim_b:
        return 0.0
    qa = struct.unpack_from(f">{dim_a}b", blob_a, _INT8_HDR.size)
    qb = struct.unpack_from(f">{dim_b}b", blob_b, _INT8_HDR.size)
    dot = 0
    na = 0
    nb = 0
    for a, b in zip(qa, qb):
        dot += a * b
        na += a * a
        nb += b * b
    if na <= 0 or nb <= 0:
        return 0.0
    return max(-1.0, min(1.0, float(dot) / math.sqrt(float(na) * float(nb))))


def rrf_fuse(
    ranked_lists: Sequence[Sequence[tuple[Hashable, float]]],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> dict[Any, float]:
    """Reciprocal Rank Fusion over one or more ranked `(item_key, score)` sequences."""
    kk = max(1, int(k))
    fused: dict[Any, float] = {}
    for idx, rlist in enumerate(ranked_lists):
        w = float(weights[idx]) if (weights is not None and idx < len(weights)) else 1.0
        if w <= 0.0 or not rlist:
            continue
        for rank, (item_key, score) in enumerate(rlist, start=1):
            if float(score) <= 0.0:
                continue
            fused[item_key] = fused.get(item_key, 0.0) + (w / float(kk + rank))
    return fused


__all__ = [
    "BilingualConceptIndex",
    "CONCEPT_GROUPS",
    "DENSE_COSINE_FLOOR",
    "bilingual_concept_score",
    "cosine_similarity",
    "cosine_similarity_int8",
    "dequantize_embedding_int8",
    "extract_bilingual_concepts",
    "has_sqlite_vec",
    "quantize_embedding_int8",
    "rrf_fuse",
    "strip_diacritics",
]

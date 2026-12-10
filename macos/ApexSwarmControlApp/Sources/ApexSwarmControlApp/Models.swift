import Foundation

enum ApexControlTab: String, CaseIterable, Identifiable {
    case chatStudio = "Estudio"
    case swarm = "Swarm"
    case telemetry = "Telemetría"
    case harnesses = "Integraciones"
    case settings = "Motor y Ajustes"

    var id: String { rawValue }
    var localizedTitle: String {
        switch self {
        case .chatStudio: return L("Estudio", "Studio")
        case .swarm: return "Swarm"
        case .telemetry: return L("Telemetría", "Telemetry")
        case .harnesses: return L("Integraciones", "Integrations")
        case .settings: return L("Motor y Ajustes", "Engine & Settings")
        }
    }
    var icon: String {
        switch self {
        case .chatStudio: return "rectangle.split.2x1"
        case .swarm: return "person.3.sequence.fill"
        case .telemetry: return "waveform.path.ecg"
        case .harnesses: return "terminal"
        case .settings: return "slider.horizontal.3"
        }
    }
}

enum ApexEngineKind: String, CaseIterable, Identifiable, Codable {
    case v52 = "v52"
    case splash = "splash"
    case tensorfold = "tensorfold"
    case hybrid = "hybrid"
    case clover = "clover"
    case mlx = "mlx"

    var id: String { rawValue }
    var title: String {
        switch self {
        case .v52: return L("Multi-Familia v5.3.2 Frontier + PHOTON-JEV (Recomendado)", "Multi-Family v5.3.2 Frontier + PHOTON-JEV (Recommended)")
        case .splash: return L("Splash 1.7.8 (8L rápido + Visión)", "Splash 1.7.8 (Fast 8L + Vision)")
        case .tensorfold: return L("TensorFold EXL3 2.50bpw (Baja VRAM · 8L rápido)", "TensorFold EXL3 2.50bpw (Low VRAM · Fast 8L)")
        case .hybrid: return L("Híbrido Dual-Brain (Clover + Inkling · 16L)", "Dual-Brain Hybrid (Clover + Inkling · 16L)")
        case .clover: return L("Clover Turbo (8L Multi-Canal)", "Clover Turbo (8L Multi-Lane)")
        case .mlx: return L("MLX 0.32.5 (64L contexto largo)", "MLX 0.32.5 (64L long context)")
        }
    }
    var shortTitle: String {
        switch self {
        case .v52: return "v5.3.2 Frontier"
        case .splash: return "Splash 1.7.8"
        case .tensorfold: return "TensorFold EXL3"
        case .hybrid: return L("Híbrido (Clover+Inkling)", "Hybrid (Clover+Inkling)")
        case .clover: return "Clover Turbo"
        case .mlx: return "MLX 0.32.5"
        }
    }
    var subtitle: String {
        switch self {
        case .v52: return L(
            "Inkling-2-Mini 8L + Especialista Qwen3.8-27B ANE + PHOTON-JEV (<2 ms) · auto-adapta 48 GB Eco / 128 GB Max-IQ",
            "Inkling-2-Mini 8L + Qwen3.8-27B ANE Specialist + PHOTON-JEV (<2 ms) · auto-adapts 48 GB Eco / 128 GB Max-IQ"
        )
        case .splash: return L(
            "NVFP4+MXFP8 Metal + DFlash2 + Visión · ~525 tok/s · revisión visual en vivo",
            "NVFP4+MXFP8 Metal + DFlash2 + Vision · ~525 tok/s · live visual review"
        )
        case .tensorfold: return L(
            "Inkling-2-Mini EXL3 2.50bpw + DFlash2 NVFP4 + Visión (PR5610) · ~9.6 GB RAM · hasta 665 tok/s en 8L (ideal poca VRAM o máxima velocidad)",
            "Inkling-2-Mini EXL3 2.50bpw + DFlash2 NVFP4 + Vision (PR5610) · ~9.6 GB RAM · up to 665 tok/s on 8L (ideal for low VRAM or peak speed)"
        )
        case .hybrid: return L(
            "Clover 35B-A3B (borradores ultrarrápidos) + Inkling-2-Mini (juez/verificador/visión) · ~41 GB RAM (Mac ≥64 GB)",
            "Clover 35B-A3B (ultra-fast drafts) + Inkling-2-Mini (judge/verifier/vision) · ~41 GB RAM (≥64 GB Mac)"
        )
        case .clover: return L(
            "Clover 35B-A3B Híbrido Q8/Q4 · Kapitsa 32-row wide dedup + DFlash2 + VCORESET · ~452–577 tok/s en 8L",
            "Clover 35B-A3B Hybrid Q8/Q4 · Kapitsa 32-row wide dedup + DFlash2 + VCORESET · ~452–577 tok/s on 8L"
        )
        case .mlx: return L(
            "Motor Python MLX 64 carriles · ideal para repositorios enormes (>64K tokens)",
            "64-lane Python MLX engine · ideal for massive repositories (>64K tokens)"
        )
        }
    }
    var port: Int {
        switch self {
        case .v52: return 18888
        case .splash: return 18888
        case .tensorfold: return 18960
        case .hybrid: return 18888
        case .clover: return 18938
        case .mlx: return 18936
        }
    }
    var logFilename: String {
        switch self {
        case .v52: return "tensorfold-inkling-18888.log"
        case .splash: return "splash-18888.log"
        case .tensorfold: return "tensorfold-18960.log"
        case .hybrid: return "splash-18888.log"
        case .clover: return "clover-18938.log"
        case .mlx: return "backend-server.log"
        }
    }

    var fallbackLogFilenames: [String] {
        switch self {
        case .v52: return ["splash-18888.log"]
        default: return []
        }
    }
}

enum ApexInstallProfile: String, CaseIterable, Identifiable, Codable {
    case auto = "auto"
    case exl3 = "exl3"

    var id: String { rawValue }
    var title: String {
        switch self {
        case .auto: return L("Estándar según RAM (Splash 1.7.8 · NVFP4 / GGUF)", "Standard by RAM (Splash 1.7.8 · NVFP4 / GGUF)")
        case .exl3: return L("Baja VRAM / Rápido: EXL3 2.50bpw (TensorFold PR5610 · ~9.6 GB)", "Low VRAM / Fast: EXL3 2.50bpw (TensorFold PR5610 · ~9.6 GB)")
        }
    }
    var subtitle: String {
        switch self {
        case .auto: return L(
            "Perfil clásico: NVFP4 (~20 GB, ≥32 GB RAM) o GGUF GSQ-RCO en 16–24 GB con Splash 1.7.8.",
            "Classic profile: NVFP4 (~20 GB, ≥32 GB RAM) or GGUF GSQ-RCO on 16–24 GB with Splash 1.7.8."
        )
        case .exl3: return L(
            "Recomendado para poca VRAM o máxima velocidad: Inkling-2-Mini EXL3 2.50bpw + DFlash2 NVFP4 + Visión (~9.6 GB, 8L máx).",
            "Recommended for low VRAM or peak speed: Inkling-2-Mini EXL3 2.50bpw + DFlash2 NVFP4 + Vision (~9.6 GB, 8L max)."
        )
        }
    }
}

enum ApexComputeDepth: String, CaseIterable, Identifiable, Codable {
    case balanced = "medium"
    case deep = "high"
    case ultra = "xhigh"

    var id: String { rawValue }
    var apexComputeLevel: String {
        switch self {
        case .balanced: return "balanced"
        case .deep: return "deep"
        case .ultra: return "ultra"
        }
    }
    var title: String {
        switch self {
        case .balanced: return L("Rápido <30s", "Fast <30s")
        case .deep: return "Pro"
        case .ultra: return "Ultra"
        }
    }
    var shortTitle: String { title }
    var iconName: String {
        switch self {
        case .balanced: return "bolt.fill"
        case .deep: return "sparkles"
        case .ultra: return "crown.fill"
        }
    }
    var helpText: String {
        switch self {
        case .balanced: return L(
            "Rápido (<30s): síntesis rápida verificada en Chromium con 0 errores (~16–28s)",
            "Balanced (<30s): fast Chromium-verified synthesis with 0 errors (~16–28s)"
        )
        case .deep: return L(
            "Pro (~115s): PlanSearch + arquitectura profunda + juez visual VLM sobre capturas reales",
            "Pro (~115s): PlanSearch + deep architecture + VLM visual critic on real screenshots"
        )
        case .ultra: return L(
            "Ultra (~145s): máxima calidad de estudio (hasta 32K tokens, 3–4 carriles y pulido visual monotónico)",
            "Ultra (~145s): maximum studio quality (up to 32K tokens, 3–4 lanes, monotonic visual polish)"
        )
        }
    }
}

enum ApexModelMode: String, CaseIterable, Identifiable, Codable {
    case auto = "apex-swarm-auto"
    case max = "apex-swarm-max"
    case fast = "apex-swarm-fast"

    var id: String { rawValue }
    var title: String {
        switch self {
        case .auto: return L("Inteligente (Auto)", "Smart (Auto)")
        case .max: return L("Máxima Precisión", "Max Precision")
        case .fast: return L("Respuesta Rápida", "Fast Response")
        }
    }
    var subtitle: String {
        switch self {
        case .auto: return L("Equilibrio automático entre velocidad y verificación", "Automatic balance between speed and verification")
        case .max: return L("Razonamiento profundo con máxima verificación", "Deep reasoning with maximum verification")
        case .fast: return L("Respuesta directa inmediata", "Immediate direct response")
        }
    }
}

enum ArtifactKind: String, Codable {
    case html
    case svg
    case python
    case javascript
    case json
    case code

    var label: String {
        switch self {
        case .html: return "HTML5 / App"
        case .svg: return "SVG"
        case .python: return "Python 3"
        case .javascript: return "JavaScript"
        case .json: return "JSON"
        case .code: return L("Código", "Code")
        }
    }

    var fileExtension: String {
        switch self {
        case .html: return "html"
        case .svg: return "svg"
        case .python: return "py"
        case .javascript: return "js"
        case .json: return "json"
        case .code: return "txt"
        }
    }

    var isWebPreviewable: Bool { self == .html || self == .svg }
    var isSandboxRunnable: Bool { self == .python || self == .javascript }
}

struct ArtifactVersion: Identifiable, Codable, Equatable {
    var id: UUID = UUID()
    var version: Int
    var title: String
    var kind: ArtifactKind
    var code: String
    var createdAt: Date = Date()
    var sourcePrompt: String
    var harnessAction: String? = nil
    var harnessSummary: String? = nil
    var workspacePath: String? = nil

    var isWebPreviewable: Bool { kind.isWebPreviewable }
    var isSandboxRunnable: Bool { kind.isSandboxRunnable }
}

struct DeliberationStep: Identifiable, Codable, Equatable {
    var id: UUID = UUID()
    var timestamp: Double
    var label: String
    var kind: String // route | progress | gate | done
}

struct ChatDocumentAttachment: Identifiable, Codable, Equatable {
    var id: UUID = UUID()
    var filename: String
    var fileExtension: String
    var kind: String // pdf | word | spreadsheet | presentation | code | markdown | text
    var sizeBytes: Int = 0
    var extractedText: String = ""
    var charCount: Int = 0
    var pageCount: Int = 0
    var sheetCount: Int = 0
    var slideCount: Int = 0
    var truncated: Bool = false
    var warning: String? = nil
    var sourcePath: String? = nil

    var sfSymbolName: String {
        switch kind {
        case "pdf": return "doc.richtext.fill"
        case "word": return "doc.text.fill"
        case "spreadsheet": return "tablecells.fill"
        case "presentation": return "play.rectangle.fill"
        case "code": return "chevron.left.forwardslash.chevron.right"
        case "markdown": return "doc.plaintext.fill"
        default: return "doc.fill"
        }
    }

    var badgeLabel: String {
        let ext = fileExtension.trimmingCharacters(in: .whitespacesAndNewlines)
        return String((ext.isEmpty ? kind : ext).uppercased().prefix(5))
    }

    var formattedSize: String {
        if sizeBytes <= 0 { return "" }
        if sizeBytes < 1024 { return "\(sizeBytes) B" }
        if sizeBytes < 1024 * 1024 { return String(format: "%.1f KB", Double(sizeBytes) / 1024.0) }
        return String(format: "%.1f MB", Double(sizeBytes) / (1024.0 * 1024.0))
    }

    var metaSummary: String {
        var bits: [String] = []
        if pageCount > 0 {
            bits.append("\(pageCount) \(pageCount == 1 ? L("pág", "pg") : L("págs", "pgs"))")
        } else if slideCount > 0 {
            bits.append("\(slideCount) \(L("diap.", "slides"))")
        } else if sheetCount > 0 {
            bits.append("\(sheetCount) \(sheetCount == 1 ? L("hoja", "sheet") : L("hojas", "sheets"))")
        }
        if !formattedSize.isEmpty { bits.append(formattedSize) }
        return bits.joined(separator: " · ")
    }
}

struct ChatMessage: Identifiable, Codable, Equatable {
    var id: UUID = UUID()
    var role: String // "user" | "assistant"
    var content: String
    var reasoning: String = ""
    var deliberation: [DeliberationStep] = []
    var artifactId: UUID? = nil
    var imageDataURLs: [String] = []
    var documents: [ChatDocumentAttachment] = []
    var wallSeconds: Double? = nil
    var totalTokens: Int? = nil
    var tierBadge: String? = nil
    var finishReason: String? = nil
    var createdAt: Date = Date()

    enum CodingKeys: String, CodingKey {
        case id, role, content, reasoning, deliberation, artifactId, imageDataURLs, documents, wallSeconds, totalTokens, tierBadge, finishReason, createdAt
    }

    init(
        id: UUID = UUID(),
        role: String,
        content: String,
        reasoning: String = "",
        deliberation: [DeliberationStep] = [],
        artifactId: UUID? = nil,
        imageDataURLs: [String] = [],
        documents: [ChatDocumentAttachment] = [],
        wallSeconds: Double? = nil,
        totalTokens: Int? = nil,
        tierBadge: String? = nil,
        createdAt: Date = Date()
    ) {
        self.id = id
        self.role = role
        self.content = content
        self.reasoning = reasoning
        self.deliberation = deliberation
        self.artifactId = artifactId
        self.imageDataURLs = imageDataURLs
        self.documents = documents
        self.wallSeconds = wallSeconds
        self.totalTokens = totalTokens
        self.tierBadge = tierBadge
        self.createdAt = createdAt
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decodeIfPresent(UUID.self, forKey: .id) ?? UUID()
        role = try c.decode(String.self, forKey: .role)
        content = try c.decode(String.self, forKey: .content)
        reasoning = try c.decodeIfPresent(String.self, forKey: .reasoning) ?? ""
        deliberation = try c.decodeIfPresent([DeliberationStep].self, forKey: .deliberation) ?? []
        artifactId = try c.decodeIfPresent(UUID.self, forKey: .artifactId)
        imageDataURLs = try c.decodeIfPresent([String].self, forKey: .imageDataURLs) ?? []
        documents = try c.decodeIfPresent([ChatDocumentAttachment].self, forKey: .documents) ?? []
        wallSeconds = try c.decodeIfPresent(Double.self, forKey: .wallSeconds)
        totalTokens = try c.decodeIfPresent(Int.self, forKey: .totalTokens)
        tierBadge = try c.decodeIfPresent(String.self, forKey: .tierBadge)
        finishReason = try c.decodeIfPresent(String.self, forKey: .finishReason)
        createdAt = try c.decodeIfPresent(Date.self, forKey: .createdAt) ?? Date()
    }
}

struct ControlSession: Identifiable, Codable {
    var id: UUID = UUID()
    var title: String
    var projectId: String? = nil
    var createdAt: Date = Date()
    var updatedAt: Date = Date()
    var messages: [ChatMessage] = []
    var artifacts: [ArtifactVersion] = []
}

struct ApexProject: Identifiable, Codable, Equatable, Hashable {
    var id: String
    var name: String
    var clientName: String = ""
    var description: String = ""
    var instructions: String = ""
    var namespace: String = ""
    var color: String = "#6366f1"
    var memoryCount: Int = 0
    var hasMemory: Bool = false

    enum CodingKeys: String, CodingKey {
        case id, name, description, instructions, namespace, color
        case clientName = "client_name"
        case memoryCount = "memory_count"
        case hasMemory = "has_memory"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        name = try c.decode(String.self, forKey: .name)
        clientName = try c.decodeIfPresent(String.self, forKey: .clientName) ?? ""
        description = try c.decodeIfPresent(String.self, forKey: .description) ?? ""
        instructions = try c.decodeIfPresent(String.self, forKey: .instructions) ?? ""
        namespace = try c.decodeIfPresent(String.self, forKey: .namespace) ?? ""
        color = try c.decodeIfPresent(String.self, forKey: .color) ?? "#6366f1"
        memoryCount = try c.decodeIfPresent(Int.self, forKey: .memoryCount) ?? 0
        hasMemory = try c.decodeIfPresent(Bool.self, forKey: .hasMemory) ?? false
    }
}

struct ProjectMemoryCard: Identifiable, Codable, Equatable {
    var id: String
    var text: String
    var kindLabel: String = "Nota"
    var category: String = "project_note"
    var fresh: Bool = true

    enum CodingKeys: String, CodingKey {
        case id, text, category, fresh
        case kindLabel = "kind_label"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        text = try c.decode(String.self, forKey: .text)
        kindLabel = try c.decodeIfPresent(String.self, forKey: .kindLabel) ?? "Nota"
        category = try c.decodeIfPresent(String.self, forKey: .category) ?? "project_note"
        fresh = try c.decodeIfPresent(Bool.self, forKey: .fresh) ?? true
    }
}

struct CapturedMemoryToast: Identifiable, Codable, Equatable {
    var id: String
    var text: String
    var category: String = "project_fact"
    var action: String = "saved"
    var namespace: String = ""
    var projectId: String = ""

    enum CodingKeys: String, CodingKey {
        case id, text, category, action, namespace
        case projectId = "project_id"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        text = try c.decode(String.self, forKey: .text)
        category = try c.decodeIfPresent(String.self, forKey: .category) ?? "project_fact"
        action = try c.decodeIfPresent(String.self, forKey: .action) ?? "saved"
        namespace = try c.decodeIfPresent(String.self, forKey: .namespace) ?? ""
        projectId = try c.decodeIfPresent(String.self, forKey: .projectId) ?? ""
    }
}

struct ConsoleEntry: Identifiable, Equatable {
    var id: UUID = UUID()
    var level: String // log | warn | error
    var message: String
    var line: Int? = nil
    var timestamp: Date = Date()
}

struct SandboxRunResult: Codable, Equatable {
    var ok: Bool
    var returncode: Int
    var stdout: String
    var stderr: String
    var seconds: Double
    var language: String?
}

struct SetupStatus: Codable, Equatable {
    var ready: Bool
    var splash_ok: Bool
    var engine_ok: Bool?
    var tensorfold_ok: Bool?
    var exl3_model_ok: Bool?
    var venv_ok: Bool
    var model_ok: Bool
    var draft_ok: Bool
    var free_gb: Double
    var ram_gb: Int?
    var required_disk_gb: Double?
    var recommended_eco: Bool?
    var engine_profile: String?
    var model_profile: String?
    var model_label: String?
    var model_source: String?
    var splash_dir: String
    var tensorfold_bin: String?
    var exl3_model_dir: String?
    var proxy_py: String
    var model_dir: String
    var draft_dir: String
    var data_dir: String
}

// MARK: - Live Telemetry Snapshot (Unified Level 1 + Detailed Level 2)

struct TelemetrySnapshot: Codable {
    var ts: Double
    var backend_ok: Bool
    var backend_engine: String?
    var unified: UnifiedTelemetry
    var detail: DetailedTelemetry
}

struct UnifiedTelemetry: Codable {
    var status: String
    var stage: String
    var aggregate_tps: Double
    var last_aggregate_tps: Double
    var dflash2_speedup_x: Double
    var active_memory_gb: Double
    var total_memory_gb: Double
    var active_lanes: Int
    var max_lanes: Int
    var last_wall_sec: Double
    var avg_wall_sec: Double
    var last_verified_badge: String
    var cascade_fast_hit_pct: Double
    var verified_pct: Double
    var total_requests: Int
}

struct DetailedTelemetry: Codable {
    var engine: EngineDetail
    var memory: MemoryDetail
    var lanes: [LaneDetail]
    var proxy: ProxyDetail
    var recent_runs: [RecentRunRow]
}

struct EngineDetail: Codable {
    var model: String?
    var drafter: String?
    var active_lanes: Int?
    var max_lanes: Int?
    var aggregate_tps: Double?
    var last_aggregate_tps: Double?
    var dflash2_avg_tok_per_step: Double?
    var step_ms_ema: Double?
    var total_tokens_emitted: Int?
}

struct MemoryDetail: Codable {
    var active_gb: Double?
    var peak_gb: Double?
    var weights_gb: Double?
    var pool_kv_gb: Double?
    var prefix_cached_tokens: Int?
    var prefix_hit_ratio: Double?
    var idle_shrink_events: Int?
}

struct LaneDetail: Codable, Identifiable {
    var id: Int { slot }
    var slot: Int
    var req_id: String
    var state: String
    var tokens: Int
    var think_tokens: Int
    var tps: Double
    var tok_per_step: Double
}

struct ProxyDetail: Codable {
    var tier0_fast: Int
    var tier1_tool_swarm: Int
    var tier2_apex_deep: Int
    var cascade_fast_hits: Int
    var invalid_tool_calls_rejected: Int
    var default_deep_lanes: Int
    var default_tool_lanes: Int
}

struct RecentRunRow: Codable, Identifiable {
    var id: String
    var ts: Double
    var tier: String
    var kind: String
    var lanes: Int
    var seconds: Double
    var tokens: Int
    var status: String
}

// MARK: - Unified Studio Review Session SSE Models

struct StudioReviewStepEvent: Identifiable, Codable, Equatable {
    var id: UUID = UUID()
    var ts: Double
    var kind: String
    var label: String

    enum CodingKeys: String, CodingKey {
        case ts, kind, label
    }
}

struct StudioReviewSessionRequest: Codable {
    var code: String
    var prompt: String
    var instruction: String
    var mode: String
    var client_errors: [String]
    var profile: String
    var csp_mode: String
    var stream: Bool
}

struct StudioReviewSessionResponse: Codable {
    var ok: Bool
    var changed: Bool
    var action: String?
    var code: String?
    var summary: String?
    var score: Int?
    var edits_applied: Int?
}


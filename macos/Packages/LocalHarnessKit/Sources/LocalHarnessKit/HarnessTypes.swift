import Foundation

public enum HarnessBackendKind: String, CaseIterable, Codable, Identifiable, Sendable {
    case opencode = "opencode"
    case omp = "omp"
    case directApex = "direct"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .opencode: return "OpenCode v2 (Studio)"
        case .omp: return "OMP v19.4 (Swarm)"
        case .directApex: return "Directo (Sin Harness)"
        }
    }

    public var shortBadge: String {
        switch self {
        case .opencode: return "OpenCode v2"
        case .omp: return "OMP Swarm"
        case .directApex: return "Direct SSE"
        }
    }

    public var descriptionText: String {
        switch self {
        case .opencode:
            return "Harness ACP/IDE generalista con edición quirúrgica, bash, diffs y herramientas MCP."
        case .omp:
            return "Harness multi-agente con roles smol/plan/slow, subagentes en paralelo y mínimo gasto de tokens."
        case .directApex:
            return "Conexión directa SSE a /v1/chat/completions sin loop de herramientas local."
        }
    }
}

public struct HarnessMCPServerSpec: Sendable, Equatable, Codable {
    public var name: String
    public var command: String
    public var args: [String]
    public var env: [String: String]

    public init(name: String, command: String, args: [String], env: [String: String] = [:]) {
        self.name = name
        self.command = command
        self.args = args
        self.env = env
    }

    func acpDictionary() -> [String: Any] {
        let envList: [[String: String]] = env
            .sorted(by: { $0.key < $1.key })
            .map { ["name": $0.key, "value": $0.value] }
        return [
            "name": name,
            "command": command,
            "args": args,
            "env": envList,
        ]
    }
}

public struct HarnessPromptImage: Sendable, Equatable {
    public var mimeType: String
    public var base64Data: String

    public init(mimeType: String, base64Data: String) {
        self.mimeType = mimeType
        self.base64Data = base64Data
    }

    public static func fromDataURL(_ dataURL: String) -> HarnessPromptImage? {
        guard dataURL.hasPrefix("data:"),
              let commaIdx = dataURL.firstIndex(of: ",") else { return nil }
        let meta = String(dataURL[dataURL.index(dataURL.startIndex, offsetBy: 5)..<commaIdx])
        let b64 = String(dataURL[dataURL.index(after: commaIdx)...])
        let mime = meta.components(separatedBy: ";").first ?? "image/jpeg"
        guard !b64.isEmpty else { return nil }
        return HarnessPromptImage(mimeType: mime, base64Data: b64)
    }
}

public enum HarnessPermissionPolicy: String, CaseIterable, Codable, Identifiable, Sendable {
    case readOnly = "read_only"
    case askWriteAndBash = "ask_write_bash"
    case workspaceSafe = "workspace_safe"
    case autoApprove = "auto_approve"

    public var id: String { rawValue }

    public var titleES: String {
        switch self {
        case .readOnly: return "Solo lectura"
        case .askWriteAndBash: return "Pedir en escritura y bash"
        case .workspaceSafe: return "Seguro en workspace"
        case .autoApprove: return "Auto-aprobar todo"
        }
    }

    public var titleEN: String {
        switch self {
        case .readOnly: return "Read-only"
        case .askWriteAndBash: return "Ask on write & bash"
        case .workspaceSafe: return "Workspace-safe"
        case .autoApprove: return "Auto-approve all"
        }
    }
}

/// ACP schema-v1.36.1 stabilized `speed` config option category (#2997).
public enum HarnessSpeedMode: String, CaseIterable, Codable, Identifiable, Sendable {
    case fast = "fast"
    case standard = "standard"
    case thorough = "thorough"
    case eco = "eco"

    public var id: String { rawValue }
    public var acpValue: String { rawValue }
}

public struct HarnessPermissionOption: Sendable, Equatable, Identifiable {
    public let id: String
    public let optionId: String
    public let name: String
    public let kind: String

    public init(optionId: String, name: String, kind: String) {
        self.id = optionId
        self.optionId = optionId
        self.name = name
        self.kind = kind
    }
}

public struct HarnessPermissionRequest: Sendable, Equatable, Identifiable {
    public let id: String
    public let toolName: String
    public let toolKind: String
    public let title: String
    public let commandOrPath: String
    public let isOutsideWorkspace: Bool
    public let isDestructive: Bool
    public let options: [HarnessPermissionOption]

    public init(
        id: String = UUID().uuidString,
        toolName: String,
        toolKind: String,
        title: String,
        commandOrPath: String,
        isOutsideWorkspace: Bool,
        isDestructive: Bool,
        options: [HarnessPermissionOption]
    ) {
        self.id = id
        self.toolName = toolName
        self.toolKind = toolKind
        self.title = title
        self.commandOrPath = commandOrPath
        self.isOutsideWorkspace = isOutsideWorkspace
        self.isDestructive = isDestructive
        self.options = options
    }
}

public enum HarnessPermissionDecision: Sendable, Equatable {
    case allowOnce(optionId: String? = nil)
    case allowAlways(optionId: String? = nil)
    case deny(optionId: String? = nil)
}

public enum HarnessPolicyOutcome: Sendable, Equatable {
    case allow(reason: String)
    case ask(reason: String)
    case deny(reason: String)
}

/// ACP schema-v1.36.1 unstable `quota/status` & `quota/status_update` (#3069).
public struct HarnessQuotaStatus: Sendable, Equatable {
    public let used: Double?
    public let limit: Double?
    public let unit: String
    public let label: String
    public let resetAt: String?

    public init(used: Double?, limit: Double?, unit: String, label: String, resetAt: String? = nil) {
        self.used = used
        self.limit = limit
        self.unit = unit
        self.label = label
        self.resetAt = resetAt
    }
}

public enum HarnessStreamEvent: Sendable {
    case sessionReady(sessionId: String, agentName: String, agentVersion: String)
    case thoughtDelta(String)
    case messageDelta(String)
    case toolCall(id: String, name: String, title: String, kind: String, status: String, paths: [String])
    case usage(usedTokens: Int, contextWindow: Int)
    case completed(stopReason: String, totalTokens: Int?, inputTokens: Int?, outputTokens: Int?, cachedTokens: Int?)
    case quotaStatus(HarnessQuotaStatus)
    case permissionResolved(toolTitle: String, decision: String, reason: String)
}

public enum HarnessError: LocalizedError {
    case binaryNotFound(HarnessBackendKind)
    case processExited(Int32, String)
    case rpcError(Int, String)
    case invalidResponse(String)
    case timedOut(String)
    case cancelled

    public var errorDescription: String? {
        switch self {
        case .binaryNotFound(let kind):
            return "No se encontró el binario del harness \(kind.title) en .runtime/ialocal-clients ni en PATH."
        case .processExited(let code, let stderr):
            let tail = stderr.trimmingCharacters(in: .whitespacesAndNewlines)
            return tail.isEmpty
                ? "El proceso del harness terminó inesperadamente (código \(code))."
                : "El harness terminó (código \(code)): \(tail.suffix(280))"
        case .rpcError(let code, let msg):
            return "Error ACP (\(code)): \(msg)"
        case .invalidResponse(let detail):
            return "Respuesta inválida del harness: \(detail)"
        case .timedOut(let detail):
            return "Tiempo de espera agotado en harness ACP: \(detail)"
        case .cancelled:
            return "Turno del harness cancelado."
        }
    }
}

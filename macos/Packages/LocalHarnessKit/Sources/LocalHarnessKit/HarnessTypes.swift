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

public enum HarnessStreamEvent: Sendable {
    case sessionReady(sessionId: String, agentName: String, agentVersion: String)
    case thoughtDelta(String)
    case messageDelta(String)
    case toolCall(id: String, name: String, title: String, kind: String, status: String, paths: [String])
    case usage(usedTokens: Int, contextWindow: Int)
    case completed(stopReason: String, totalTokens: Int?, inputTokens: Int?, outputTokens: Int?, cachedTokens: Int?)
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

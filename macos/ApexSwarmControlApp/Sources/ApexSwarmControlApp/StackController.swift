import AppKit
import Foundation
import SwiftUI
import UniformTypeIdentifiers

@MainActor
final class StackController: ObservableObject {
    @Published var selectedTab: ApexControlTab = .chatStudio
    @Published var selectedMode: ApexModelMode = .auto
    @Published var selectedComputeDepth: ApexComputeDepth = .balanced
    @Published var selectedEngine: ApexEngineKind = .splash
    @Published var ecoModeEnabled: Bool = UserDefaults.standard.bool(forKey: "apex_eco_mode") {
        didSet { UserDefaults.standard.set(ecoModeEnabled, forKey: "apex_eco_mode") }
    }
    @Published var autoVisualQAEnabled: Bool = (UserDefaults.standard.object(forKey: "apex_auto_visual_qa") as? Bool) ?? true {
        didSet { UserDefaults.standard.set(autoVisualQAEnabled, forKey: "apex_auto_visual_qa") }
    }
    @Published var deepLanesSetting: Int = 12
    @Published var toolLanesSetting: Int = 6
    @Published var attachActiveArtifact: Bool = false
    @Published var showStudioPane: Bool = false
    @Published var isVisualAuditing: Bool = false
    @Published var visualQABadge: String? = nil
    @Published var visualQAOK: Bool = true

    // Live Unified + Detailed Telemetry
    @Published var telemetry: TelemetrySnapshot? = nil
    @Published var tpsHistory: [Double] = []
    @Published var memHistory: [Double] = []
    @Published var stackBusy: Bool = false
    @Published var stackLogPreview: String = ""

    // Sessions, Chat & Live Studio Artifacts
    @Published var sessions: [ControlSession] = []
    @Published var currentSessionId: UUID = UUID()
    @Published var selectedArtifactId: UUID? = nil
    @Published var isGenerating: Bool = false
    @Published var streamStartTime: Date? = nil
    @Published var consoleEntries: [ConsoleEntry] = []
    @Published var liveFPS: Int = 0
    @Published var sandboxResult: SandboxRunResult? = nil
    @Published var isRunningSandbox: Bool = false
    @Published var statusToast: String? = nil
    @Published var pendingImages: [String] = []
    @Published var isCapturingSnapshot: Bool = false

    // Portable First-Run Setup Wizard
    @Published var setupStatus: SetupStatus? = nil
    @Published var showSetupWizard: Bool = false
    @Published var isInstallingSetup: Bool = false
    @Published var setupProgress: Double = 0.0
    @Published var setupStepLabel: String = ""
    @Published var setupLog: String = ""
    @Published var setupError: String? = nil

    var captureWebSnapshot: ((@escaping (String?) -> Void) -> Void)? = nil
    var runWebInteractProbe: ((@escaping ([String: Any]) -> Void) -> Void)? = nil

    let splashPort: Int = 18888
    let cloverPort: Int = 18938
    let mlxPort: Int = 18936
    let proxyPort: Int = 18940
    let repoRoot: URL
    let dataDir: URL
    let logsDir: URL
    let sessionsDir: URL

    var activeBackendPort: Int {
        if let engStr = telemetry?.backend_engine, let eng = ApexEngineKind(rawValue: engStr) {
            return eng.port
        }
        return selectedEngine.port
    }

    var activeEngineKind: ApexEngineKind {
        if let engStr = telemetry?.backend_engine, let eng = ApexEngineKind(rawValue: engStr) {
            return eng
        }
        return selectedEngine
    }

    private var telemetryTask: Task<Void, Never>? = nil
    private var chatTask: Task<Void, Never>? = nil

    init() {
        let fm = FileManager.default
        let appSupport = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
            .appendingPathComponent("ApexSwarm", isDirectory: true)
        self.dataDir = appSupport

        // Resolve portable runtime root:
        // 1) Explicit APEXSWARM_REPO_ROOT env var
        // 2) Bundled Contents/Resources/ApexRuntime (standalone .app / DMG install!)
        // 3) Local dev workspace fallback
        let resolvedRoot: URL
        if let envRoot = ProcessInfo.processInfo.environment["APEXSWARM_REPO_ROOT"],
           fm.fileExists(atPath: envRoot + "/scripts/start_apexswarm_stack.sh") {
            resolvedRoot = URL(fileURLWithPath: envRoot)
        } else if let bundled = Bundle.main.resourceURL?.appendingPathComponent("ApexRuntime", isDirectory: true),
                  fm.fileExists(atPath: bundled.appendingPathComponent("scripts/start_apexswarm_stack.sh").path) {
            resolvedRoot = bundled
        } else {
            resolvedRoot = URL(fileURLWithPath: #filePath)
                .deletingLastPathComponent()
                .appendingPathComponent("../../../..", isDirectory: true)
                .standardizedFileURL
        }
        self.repoRoot = resolvedRoot

        let isBundled = resolvedRoot.path.contains(".app/")
        let devSessions = resolvedRoot.appendingPathComponent("output/apex_swarm/control_sessions", isDirectory: true)
        if !isBundled && fm.fileExists(atPath: resolvedRoot.appendingPathComponent("output").path) {
            self.logsDir = resolvedRoot.appendingPathComponent("output/apex_swarm", isDirectory: true)
            self.sessionsDir = resolvedRoot.appendingPathComponent("output/apex_swarm/control_sessions", isDirectory: true)
        } else if fm.fileExists(atPath: devSessions.path) && !fm.fileExists(atPath: appSupport.appendingPathComponent("sessions").path) {
            self.logsDir = appSupport.appendingPathComponent("logs", isDirectory: true)
            self.sessionsDir = devSessions
        } else {
            self.logsDir = appSupport.appendingPathComponent("logs", isDirectory: true)
            self.sessionsDir = appSupport.appendingPathComponent("sessions", isDirectory: true)
        }

        try? fm.createDirectory(at: appSupport, withIntermediateDirectories: true)
        try? fm.createDirectory(at: self.logsDir, withIntermediateDirectories: true)
        try? fm.createDirectory(at: self.sessionsDir, withIntermediateDirectories: true)
        loadSessions()
        if sessions.isEmpty {
            let fresh = ControlSession(title: "Nueva sesión")
            sessions = [fresh]
            currentSessionId = fresh.id
        } else {
            currentSessionId = sessions[0].id
            selectedArtifactId = sessions[0].artifacts.last?.id
            showStudioPane = (selectedArtifactId != nil)
        }
        startTelemetryLoop()
        checkSetupStatus(openWizardIfMissing: true)
    }

    // MARK: - Portable First-Run Setup Check & Online Downloader

    func checkSetupStatus(openWizardIfMissing: Bool = false) {
        let script = repoRoot.appendingPathComponent("scripts/bootstrap_apexswarm.sh").path
        guard FileManager.default.fileExists(atPath: script) else { return }
        let dataPath = dataDir.path
        Task.detached {
            let p = Process()
            p.executableURL = URL(fileURLWithPath: "/bin/zsh")
            p.arguments = ["-lc", "APEX_DATA_DIR='\(dataPath)' '\(script)' --check"]
            let pipe = Pipe()
            p.standardOutput = pipe
            p.standardError = Pipe()
            try? p.run()
            p.waitUntilExit()
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            if let status = try? JSONDecoder().decode(SetupStatus.self, from: data) {
                await MainActor.run {
                    self.setupStatus = status
                    if openWizardIfMissing && !status.ready {
                        self.showSetupWizard = true
                    }
                }
            }
        }
    }

    func runSetupInstaller() {
        guard !isInstallingSetup else { return }
        let script = repoRoot.appendingPathComponent("scripts/bootstrap_apexswarm.sh").path
        guard FileManager.default.fileExists(atPath: script) else {
            setupError = "No se encontró el script de instalación en \(script)"
            return
        }
        isInstallingSetup = true
        setupError = nil
        setupProgress = 2.0
        setupStepLabel = "Iniciando descarga de componentes..."
        setupLog = ""
        let dataPath = dataDir.path

        Task.detached {
            let p = Process()
            p.executableURL = URL(fileURLWithPath: "/bin/zsh")
            p.arguments = ["-lc", "APEX_DATA_DIR='\(dataPath)' '\(script)' --install"]
            let pipe = Pipe()
            p.standardOutput = pipe
            p.standardError = pipe

            let handle = pipe.fileHandleForReading
            handle.readabilityHandler = { fh in
                let chunk = fh.availableData
                guard !chunk.isEmpty, let txt = String(data: chunk, encoding: .utf8) else { return }
                let lines = txt.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
                Task { @MainActor in
                    for ln in lines {
                        let trimmed = ln.trimmingCharacters(in: .whitespacesAndNewlines)
                        if trimmed.isEmpty { continue }
                        if trimmed.hasPrefix("PROGRESS:") {
                            let parts = trimmed.split(separator: ":", maxSplits: 2).map(String.init)
                            if parts.count >= 3, let pct = Double(parts[1]) {
                                self.setupProgress = pct
                                self.setupStepLabel = parts[2]
                            }
                        } else {
                            self.setupLog += trimmed + "\n"
                            if self.setupLog.count > 8000 {
                                self.setupLog = String(self.setupLog.suffix(6000))
                            }
                        }
                    }
                }
            }

            try? p.run()
            p.waitUntilExit()
            handle.readabilityHandler = nil
            let exitCode = p.terminationStatus
            await MainActor.run {
                self.isInstallingSetup = false
                if exitCode == 0 {
                    self.setupProgress = 100.0
                    self.setupStepLabel = "Instalación completada"
                    self.checkSetupStatus(openWizardIfMissing: false)
                    self.showToast("Componentes instalados correctamente")
                    self.showSetupWizard = false
                    self.startStack()
                } else {
                    self.setupError = "La instalación se detuvo (código \(exitCode)). Puedes reintentar; las descargas se reanudan automáticamente."
                }
            }
        }
    }

    var currentSessionIndex: Int? {
        sessions.firstIndex(where: { $0.id == currentSessionId })
    }

    var currentSession: ControlSession {
        if let idx = currentSessionIndex { return sessions[idx] }
        return ControlSession(title: "Nueva sesión")
    }

    var activeArtifact: ArtifactVersion? {
        let sess = currentSession
        if let aid = selectedArtifactId, let found = sess.artifacts.first(where: { $0.id == aid }) {
            return found
        }
        return sess.artifacts.last
    }

    var proxyBaseURL: String { "http://127.0.0.1:\(proxyPort)" }
    var backendBaseURL: String { "http://127.0.0.1:\(activeBackendPort)" }

    var isOnline: Bool { telemetry?.backend_ok == true }

    var unifiedStatusLabel: String {
        if isGenerating {
            return telemetry?.unified.status ?? "Razonando..."
        }
        return telemetry?.unified.status ?? "Sin conexión"
    }

    // MARK: - Session Management

    func newSession() {
        let s = ControlSession(title: "Nueva sesión")
        sessions.insert(s, at: 0)
        currentSessionId = s.id
        selectedArtifactId = nil
        showStudioPane = false
        consoleEntries = []
        sandboxResult = nil
        visualQABadge = nil
        saveSession(s)
    }

    func selectSession(_ id: UUID) {
        currentSessionId = id
        selectedArtifactId = currentSession.artifacts.last?.id
        showStudioPane = (selectedArtifactId != nil)
        consoleEntries = []
        sandboxResult = nil
        visualQABadge = nil
    }

    func deleteSession(_ id: UUID) {
        let url = sessionsDir.appendingPathComponent("\(id.uuidString).json")
        try? FileManager.default.removeItem(at: url)
        sessions.removeAll(where: { $0.id == id })
        if sessions.isEmpty {
            let fresh = ControlSession(title: "Nueva sesión")
            sessions = [fresh]
            currentSessionId = fresh.id
            selectedArtifactId = nil
            showStudioPane = false
            consoleEntries = []
            sandboxResult = nil
            visualQABadge = nil
            saveSession(fresh)
        } else if currentSessionId == id {
            selectSession(sessions[0].id)
        }
        showToast("Conversación eliminada")
    }

    func deleteAllOtherSessions() {
        let keepId = currentSessionId
        for s in sessions where s.id != keepId {
            let url = sessionsDir.appendingPathComponent("\(s.id.uuidString).json")
            try? FileManager.default.removeItem(at: url)
        }
        sessions.removeAll(where: { $0.id != keepId })
        showToast("Conversaciones anteriores eliminadas")
    }

    func loadSessions() {
        guard let urls = try? FileManager.default.contentsOfDirectory(at: sessionsDir, includingPropertiesForKeys: nil) else {
            return
        }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        var loaded: [ControlSession] = []
        for u in urls where u.pathExtension == "json" {
            if let data = try? Data(contentsOf: u),
               let s = try? decoder.decode(ControlSession.self, from: data) {
                loaded.append(s)
            }
        }
        sessions = loaded.sorted(by: { $0.updatedAt > $1.updatedAt })
    }

    func saveSession(_ s: ControlSession) {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted]
        encoder.dateEncodingStrategy = .iso8601
        let url = sessionsDir.appendingPathComponent("\(s.id.uuidString).json")
        if let data = try? encoder.encode(s) {
            try? data.write(to: url, options: .atomic)
        }
    }

    // MARK: - Telemetry Stream (4Hz SSE with fallback poll)

    func startTelemetryLoop() {
        telemetryTask?.cancel()
        telemetryTask = Task { [weak self] in
            guard let self else { return }
            while !Task.isCancelled {
                await self.pollTelemetryOnce()
                try? await Task.sleep(nanoseconds: 400_000_000)
            }
        }
    }

    private func pollTelemetryOnce() async {
        guard let url = URL(string: "\(proxyBaseURL)/v1/apex/telemetry") else { return }
        var req = URLRequest(url: url)
        req.timeoutInterval = 2.0
        do {
            let (data, resp) = try await URLSession.shared.data(for: req)
            if let http = resp as? HTTPURLResponse, http.statusCode == 200 {
                let snap = try JSONDecoder().decode(TelemetrySnapshot.self, from: data)
                self.telemetry = snap
                self.tpsHistory.append(snap.unified.aggregate_tps)
                if self.tpsHistory.count > 90 { self.tpsHistory.removeFirst(self.tpsHistory.count - 90) }
                self.memHistory.append(snap.unified.active_memory_gb)
                if self.memHistory.count > 90 { self.memHistory.removeFirst(self.memHistory.count - 90) }
            }
        } catch {
            if let prev = self.telemetry {
                var off = prev
                off.backend_ok = false
                off.unified.status = "Stack detenido"
                off.unified.stage = "offline"
                off.unified.active_lanes = 0
                off.unified.aggregate_tps = 0
                self.telemetry = off
            }
        }
    }

    // MARK: - Stack Process Control

    func startStack() {
        guard !stackBusy else { return }
        stackBusy = true
        let root = repoRoot.path
        let eng = selectedEngine.rawValue
        let engLabel = selectedEngine.shortTitle
        let deepL = deepLanesSetting
        let toolL = toolLanesSetting
        let ecoVal = ecoModeEnabled ? "1" : "0"
        Task.detached {
            let p = Process()
            p.executableURL = URL(fileURLWithPath: "/bin/zsh")
            p.arguments = ["-lc", "cd '\(root)' && APEX_ENGINE=\(eng) APEX_ECO_MODE=\(ecoVal) APEX_DEEP_LANES=\(deepL) APEX_TOOL_LANES=\(toolL) scripts/start_apexswarm_stack.sh"]
            let pipe = Pipe()
            p.standardOutput = pipe
            p.standardError = pipe
            try? p.run()
            p.waitUntilExit()
            let out = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
            await MainActor.run {
                self.stackBusy = false
                self.stackLogPreview = out
                self.showToast(p.terminationStatus == 0 ? "Motor \(engLabel) activo" : "Error al iniciar motor")
            }
        }
    }

    func stopStack() {
        guard !stackBusy else { return }
        stackBusy = true
        let sp = splashPort
        let cp = cloverPort
        let mp = mlxPort
        let pp = proxyPort
        Task.detached {
            let p = Process()
            p.executableURL = URL(fileURLWithPath: "/bin/zsh")
            p.arguments = ["-lc", "kill $(lsof -ti :\(sp)) $(lsof -ti :\(cp)) $(lsof -ti :\(mp)) $(lsof -ti :\(pp)) 2>/dev/null || true"]
            try? p.run()
            p.waitUntilExit()
            await MainActor.run {
                self.stackBusy = false
                self.showToast("Motor detenido")
            }
        }
    }

    func restartStack() {
        guard !stackBusy else { return }
        stackBusy = true
        let root = repoRoot.path
        let sp = splashPort
        let cp = cloverPort
        let mp = mlxPort
        let pp = proxyPort
        let eng = selectedEngine.rawValue
        let engLabel = selectedEngine.shortTitle
        let deepL = deepLanesSetting
        let toolL = toolLanesSetting
        let ecoVal = ecoModeEnabled ? "1" : "0"
        Task.detached {
            let p = Process()
            p.executableURL = URL(fileURLWithPath: "/bin/zsh")
            p.arguments = [
                "-lc",
                "kill $(lsof -ti :\(sp)) $(lsof -ti :\(cp)) $(lsof -ti :\(mp)) $(lsof -ti :\(pp)) 2>/dev/null || true; sleep 1; cd '\(root)' && APEX_ENGINE=\(eng) APEX_ECO_MODE=\(ecoVal) APEX_DEEP_LANES=\(deepL) APEX_TOOL_LANES=\(toolL) scripts/start_apexswarm_stack.sh",
            ]
            let pipe = Pipe()
            p.standardOutput = pipe
            p.standardError = pipe
            try? p.run()
            p.waitUntilExit()
            let out = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
            await MainActor.run {
                self.stackBusy = false
                self.stackLogPreview = out
                self.showToast(p.terminationStatus == 0 ? "Motor \(engLabel) reiniciado" : "Error al reiniciar motor")
            }
        }
    }

    func refreshLogs() {
        let eng = activeEngineKind
        let candidateLogDirs = [logsDir, dataDir.appendingPathComponent("logs"), repoRoot.appendingPathComponent("output/apex_swarm")]
        let activeLogDir = candidateLogDirs.first(where: {
            FileManager.default.fileExists(atPath: $0.appendingPathComponent(eng.logFilename).path)
                || FileManager.default.fileExists(atPath: $0.appendingPathComponent("apex-proxy.log").path)
        }) ?? logsDir
        let bLog = activeLogDir.appendingPathComponent(eng.logFilename)
        let pLog = activeLogDir.appendingPathComponent("apex-proxy.log")
        let bTxt = (try? String(contentsOf: bLog, encoding: .utf8)) ?? ""
        let pTxt = (try? String(contentsOf: pLog, encoding: .utf8)) ?? ""
        let bTail = bTxt.split(separator: "\n").suffix(18).joined(separator: "\n")
        let pTail = pTxt.split(separator: "\n").suffix(18).joined(separator: "\n")
        stackLogPreview = "=== \(eng.shortTitle) (:\(eng.port)) ===\n\(bTail)\n\n=== Proxy (:\(proxyPort)) ===\n\(pTail)"
    }

    // MARK: - Vision Image Attachments & Live Web Snapshot

    static func encodeImageToJPEGDataURL(_ image: NSImage, maxDimension: CGFloat = 1024) -> String? {
        guard let cg = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else { return nil }
        let w = CGFloat(cg.width)
        let h = CGFloat(cg.height)
        guard w > 0, h > 0 else { return nil }
        let scale = min(1.0, maxDimension / max(w, h))
        let outW = max(1, Int((w * scale).rounded()))
        let outH = max(1, Int((h * scale).rounded()))

        let rep: NSBitmapImageRep
        if scale < 0.999,
           let ctx = CGContext(
               data: nil,
               width: outW,
               height: outH,
               bitsPerComponent: 8,
               bytesPerRow: 0,
               space: CGColorSpaceCreateDeviceRGB(),
               bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
           ) {
            ctx.interpolationQuality = .high
            ctx.draw(cg, in: CGRect(x: 0, y: 0, width: outW, height: outH))
            guard let scaledCG = ctx.makeImage() else { return nil }
            rep = NSBitmapImageRep(cgImage: scaledCG)
        } else {
            rep = NSBitmapImageRep(cgImage: cg)
        }
        guard let jpegData = rep.representation(using: .jpeg, properties: [.compressionFactor: 0.82]) else {
            return nil
        }
        return "data:image/jpeg;base64,\(jpegData.base64EncodedString())"
    }

    static func decodeDataURLToNSImage(_ dataURL: String) -> NSImage? {
        guard let comma = dataURL.firstIndex(of: ",") else { return nil }
        let b64 = String(dataURL[dataURL.index(after: comma)...])
        guard let data = Data(base64Encoded: b64) else { return nil }
        return NSImage(data: data)
    }

    func pickImagesFromPanel() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = true
        panel.allowedContentTypes = [.image, .png, .jpeg, .webP, .heic]
        panel.prompt = "Adjuntar"
        if panel.runModal() == .OK {
            for url in panel.urls {
                addImage(from: url)
            }
        }
    }

    func addImage(from url: URL) {
        guard let img = NSImage(contentsOf: url) else { return }
        addImage(nsImage: img)
    }

    func addImage(nsImage: NSImage) {
        guard let urlStr = Self.encodeImageToJPEGDataURL(nsImage) else { return }
        if pendingImages.count >= 4 {
            showToast("Máximo 4 imágenes por mensaje")
            return
        }
        pendingImages.append(urlStr)
    }

    func removePendingImage(at index: Int) {
        guard pendingImages.indices.contains(index) else { return }
        pendingImages.remove(at: index)
    }

    func visualReviewActiveArtifact() {
        guard activeArtifact?.isWebPreviewable == true, !isGenerating, !isCapturingSnapshot else { return }
        guard let capture = captureWebSnapshot else {
            showToast("Abre la Vista Previa para capturar la pantalla")
            return
        }
        isCapturingSnapshot = true
        capture { [weak self] dataURL in
            Task { @MainActor in
                guard let self else { return }
                self.isCapturingSnapshot = false
                guard let img = dataURL else {
                    self.showToast("No se pudo capturar la vista previa")
                    return
                }
                let errSummary: String
                let errs = self.consoleEntries.filter { $0.level == "error" }
                if !errs.isEmpty {
                    errSummary = "\nErrores de consola detectados:\n" + errs.suffix(4).map { "- \($0.message)" }.joined(separator: "\n")
                } else {
                    errSummary = ""
                }
                self.sendPrompt(
                    "Inspecciona visualmente esta captura real de la vista previa actual del artefacto HTML5/CSS3/JS. Detecta cualquier problema visual, de contraste, solapamiento, recorte, lienzo vacío, HUD poco legible o fallo de diseño, y devuelve el archivo HTML5 completo ya corregido y mejorado visualmente.\(errSummary)",
                    extraImages: [img],
                    forceAttachArtifact: true
                )
            }
        }
    }

    // MARK: - Chat Streaming + Auto Artifact Extraction

    func cancelGeneration() {
        chatTask?.cancel()
        isGenerating = false
        showToast("Generación cancelada (carriles GPU liberados)")
    }

    private static func compactHistoryMessage(_ text: String, role: String) -> String {
        guard role == "assistant" else { return text }
        var out = text
        // Compact large fenced code blocks (>600 chars) from earlier turns so old HTML/CSS/JS
        // artifacts never pollute unrelated new requests, while keeping prose/stories intact.
        let fencePattern = "```([a-zA-Z0-9_+-]*)\\s*\\n([\\s\\S]*?)```"
        if let regex = try? NSRegularExpression(pattern: fencePattern, options: []) {
            let ns = out as NSString
            let matches = regex.matches(in: out, range: NSRange(location: 0, length: ns.length))
            for m in matches.reversed() {
                let code = ns.substring(with: m.range(at: 2))
                if code.count > 600 {
                    let lang = ns.substring(with: m.range(at: 1)).trimmingCharacters(in: .whitespaces)
                    let label = lang.isEmpty ? "código" : lang.uppercased()
                    let stub = "[Artefacto \(label) generado en un turno anterior omitido para evitar mezclar contexto]"
                    out = (out as NSString).replacingCharacters(in: m.range, with: stub)
                }
            }
        }
        let low = out.lowercased()
        if out.count > 900 && (low.contains("<!doctype html") || low.contains("<html") || low.hasPrefix("<svg")) {
            return "[Artefacto web/SVG generado en un turno anterior omitido para evitar mezclar contexto]"
        }
        if out.count > 3200 {
            return String(out.prefix(3200)) + "\n… [recortado]"
        }
        return out
    }

    func sendPrompt(_ rawPrompt: String, extraImages: [String] = [], forceAttachArtifact: Bool = false, isAutoRepair: Bool = false) {
        let attachedImages = pendingImages + extraImages
        var trimmed = rawPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty && !attachedImages.isEmpty {
            trimmed = "Analiza esta imagen en detalle."
        }
        guard !trimmed.isEmpty, !isGenerating else { return }
        guard let sIdx = currentSessionIndex else { return }
        pendingImages = []

        if sessions[sIdx].messages.isEmpty {
            sessions[sIdx].title = String(trimmed.prefix(46))
        }
        let userMsg = ChatMessage(role: "user", content: trimmed, imageDataURLs: attachedImages)
        sessions[sIdx].messages.append(userMsg)

        let assistantMsg = ChatMessage(role: "assistant", content: "")
        sessions[sIdx].messages.append(assistantMsg)
        let msgId = assistantMsg.id
        sessions[sIdx].updatedAt = Date()
        saveSession(sessions[sIdx])

        isGenerating = true
        streamStartTime = Date()
        let shouldAttach = forceAttachArtifact || attachActiveArtifact
        let activeArt = shouldAttach ? activeArtifact : nil
        let mode = selectedMode
        let computeDepth = selectedComputeDepth
        let ecoFlag = ecoModeEnabled

        // Build OpenAI message history (multimodal image_url + compact prior code + opt-in active artifact!)
        var apiMessages: [[String: Any]] = []
        let prior = Array(sessions[sIdx].messages.dropLast().suffix(6))
        for (idx, m) in prior.enumerated() {
            let isCurrent = (idx == prior.count - 1)
            var textContent = isCurrent ? m.content : Self.compactHistoryMessage(m.content, role: m.role)
            if isCurrent, let art = activeArt {
                textContent =
                    "\(textContent)\n\n[Active Studio Artifact v\(art.version) (\(art.kind.label)) — update/improve this complete artifact directly and return the full updated artifact:]\n```\(art.kind.fileExtension)\n\(String(art.code.prefix(16000)))\n```"
            }
            if !m.imageDataURLs.isEmpty {
                var parts: [[String: Any]] = [["type": "text", "text": textContent]]
                for imgURL in m.imageDataURLs {
                    parts.append(["type": "image_url", "image_url": ["url": imgURL]])
                }
                apiMessages.append(["role": m.role, "content": parts])
            } else {
                apiMessages.append(["role": m.role, "content": textContent])
            }
        }

        chatTask?.cancel()
        chatTask = Task { [weak self] in
            guard let self else { return }
            let t0 = Date()
            var extractedArtifact: (ArtifactKind, String)? = nil
            do {
                guard let url = URL(string: "\(self.proxyBaseURL)/v1/chat/completions") else { return }
                var req = URLRequest(url: url)
                req.httpMethod = "POST"
                req.setValue("application/json", forHTTPHeaderField: "Content-Type")
                req.timeoutInterval = 900
                var payload: [String: Any] = [
                    "model": mode.rawValue,
                    "stream": true,
                    "messages": apiMessages,
                    "max_tokens": computeDepth == .ultra ? 10240 : 8192,
                ]
                if mode != .fast {
                    payload["reasoning_effort"] = computeDepth.rawValue
                }
                if ecoFlag {
                    payload["apex_eco"] = true
                }
                req.httpBody = try JSONSerialization.data(withJSONObject: payload)

                let (bytes, resp) = try await URLSession.shared.bytes(for: req)
                if let http = resp as? HTTPURLResponse, http.statusCode != 200 {
                    throw NSError(domain: "ApexSwarm", code: http.statusCode, userInfo: [NSLocalizedDescriptionKey: "HTTP \(http.statusCode)"])
                }

                var accContent = ""
                var accReasoning = ""
                var totalTok: Int? = nil
                var tierBadge: String? = nil

                for try await line in bytes.lines {
                    if Task.isCancelled { break }
                    guard line.hasPrefix("data: ") else { continue }
                    let bodyStr = String(line.dropFirst(6)).trimmingCharacters(in: .whitespaces)
                    if bodyStr == "[DONE]" { break }
                    guard let jsonData = bodyStr.data(using: .utf8),
                          let obj = try? JSONSerialization.jsonObject(with: jsonData) as? [String: Any] else { continue }

                    let elapsed = Date().timeIntervalSince(t0)

                    if let ev = obj["x_apex_event"] as? [String: Any] {
                        let evType = ev["type"] as? String ?? "progress"
                        if evType == "route" {
                            let tier = ev["tier"] as? String ?? ""
                            let lanes = ev["lanes"] as? Int ?? 0
                            let kind = ev["kind"] as? String ?? ""
                            let piv = (ev["pivoted"] as? Bool ?? false) ? " · Pivot EN" : ""
                            tierBadge = "\(tier) · \(lanes)L · \(kind)"
                            self.appendDeliberation(
                                msgId: msgId,
                                step: DeliberationStep(timestamp: elapsed, label: "Enrutado: \(tier) (\(lanes) carriles · \(kind)\(piv))", kind: "route")
                            )
                        } else if evType == "progress", let msg = ev["message"] as? String, !msg.isEmpty {
                            let clean = msg.replacingOccurrences(of: "[ApexSwarm · ", with: "").replacingOccurrences(of: "]", with: "")
                            self.appendDeliberation(
                                msgId: msgId,
                                step: DeliberationStep(timestamp: elapsed, label: clean, kind: "progress")
                            )
                        }
                    }

                    if let usage = obj["usage"] as? [String: Any], let tot = usage["total_tokens"] as? Int {
                        totalTok = tot
                    }
                    if let xap = obj["x_apex"] as? [String: Any], let tier = xap["tier"] as? String {
                        let lanes = xap["lanes"] as? Int ?? 0
                        tierBadge = "\(tier) · \(lanes)L"
                    }

                    if let choices = obj["choices"] as? [[String: Any]], let c0 = choices.first,
                       let delta = c0["delta"] as? [String: Any] {
                        if let r = delta["reasoning_content"] as? String {
                            accReasoning += r
                        }
                        if let c = delta["content"] as? String {
                            accContent += c
                        }
                        self.updateAssistantMessage(msgId: msgId, content: accContent, reasoning: accReasoning, wallSec: elapsed, tokens: totalTok, badge: tierBadge)
                    }
                }

                let finalElapsed = Date().timeIntervalSince(t0)
                self.updateAssistantMessage(msgId: msgId, content: accContent, reasoning: accReasoning, wallSec: finalElapsed, tokens: totalTok, badge: tierBadge)

                if let extracted = Self.extractArtifact(from: accContent, prompt: trimmed) {
                    self.registerArtifact(extracted, forMessage: msgId)
                    extractedArtifact = extracted
                }
            } catch {
                if !Task.isCancelled {
                    self.updateAssistantMessage(
                        msgId: msgId,
                        content: "Error al conectar con ApexSwarm (`\(self.proxyBaseURL)`): \(error.localizedDescription)\n\nAsegúrate de que el stack esté iniciado en *Motor y Ajustes*.",
                        reasoning: "",
                        wallSec: Date().timeIntervalSince(t0),
                        tokens: nil,
                        badge: "error"
                    )
                }
            }
            if let idx = self.currentSessionIndex {
                self.sessions[idx].updatedAt = Date()
                self.saveSession(self.sessions[idx])
            }
            self.isGenerating = false
            self.streamStartTime = nil

            // Forge-style Post-Delivery Visual QA + Auto-Repair Loop (1 repair pass max)
            if !Task.isCancelled,
               self.autoVisualQAEnabled,
               (self.activeEngineKind == .splash || self.activeEngineKind == .hybrid),
               let ext = extractedArtifact,
               (ext.0 == .html || ext.0 == .svg) {
                self.scheduleAutoVisualQA(
                    forMessage: msgId,
                    originalPrompt: trimmed,
                    repairPass: isAutoRepair ? 1 : 0
                )
            }
        }
    }

    private func scheduleAutoVisualQA(forMessage msgId: UUID, originalPrompt: String, repairPass: Int) {
        isVisualAuditing = true
        visualQABadge = repairPass == 0 ? "Auditando vista..." : "Verificando reparación..."
        visualQAOK = true
        Task { @MainActor [weak self] in
            // Wait ~1.7s for WKWebView to finish loading HTML, render animation frames, and surface runtime JS errors
            try? await Task.sleep(nanoseconds: 1_700_000_000)
            guard let self, !self.isGenerating, self.activeArtifact?.isWebPreviewable == true else {
                self?.isVisualAuditing = false
                return
            }
            guard let capture = self.captureWebSnapshot else {
                self.isVisualAuditing = false
                self.visualQABadge = nil
                return
            }
            // Run live interactive click-to-start + canvas-movement probe BEFORE capturing screenshot!
            var interactReport: [String: Any] = [:]
            if let probe = self.runWebInteractProbe {
                interactReport = await withCheckedContinuation { cont in
                    probe { dict in cont.resume(returning: dict) }
                }
            }

            let capturedImg: String? = await withCheckedContinuation { cont in
                capture { dataURL in
                    cont.resume(returning: dataURL)
                }
            }
            guard let img = capturedImg else {
                self.isVisualAuditing = false
                self.visualQABadge = nil
                return
            }

            let errMsgs = self.consoleEntries
                .filter { $0.level == "error" }
                .suffix(5)
                .map { e in
                    let ln = e.line.map { " (línea \($0))" } ?? ""
                    return "\(e.message)\(ln)"
                }

            struct VisualAuditResp: Decodable {
                let ok: Bool
                let score: Int
                let summary: String
                let issues: [String]
                let seconds: Double
            }

            guard let url = URL(string: "\(self.proxyBaseURL)/v1/apex/visual_audit") else {
                self.isVisualAuditing = false
                return
            }
            var req = URLRequest(url: url)
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.timeoutInterval = 30
            req.httpBody = try? JSONSerialization.data(withJSONObject: [
                "image_data_url": img,
                "prompt": String(originalPrompt.prefix(1200)),
                "code": self.activeArtifact?.code ?? "",
                "console_errors": errMsgs,
                "interaction": interactReport,
            ])

            defer { self.isVisualAuditing = false }
            guard let (data, resp) = try? await URLSession.shared.data(for: req),
                  let http = resp as? HTTPURLResponse, http.statusCode == 200,
                  let audit = try? JSONDecoder().decode(VisualAuditResp.self, from: data) else {
                self.visualQABadge = nil
                return
            }

            if audit.ok && audit.score >= 8 {
                self.visualQAOK = true
                self.visualQABadge = "✓ Visual \(audit.score)/10"
                self.appendDeliberation(
                    msgId: msgId,
                    step: DeliberationStep(
                        timestamp: audit.seconds,
                        label: "✓ Revisión visual automática (\(audit.score)/10): \(audit.summary)",
                        kind: "verify"
                    )
                )
                self.showToast("Verificación visual OK (\(audit.score)/10)")
                if let idx = self.currentSessionIndex { self.saveSession(self.sessions[idx]) }
                return
            }

            // Issues detected!
            self.visualQAOK = false
            let issuesText = audit.issues.isEmpty
                ? "- \(audit.summary)"
                : audit.issues.map { "- \($0)" }.joined(separator: "\n")

            if repairPass == 0 {
                self.visualQABadge = "Reparando (\(audit.score)/10)..."
                self.appendDeliberation(
                    msgId: msgId,
                    step: DeliberationStep(
                        timestamp: audit.seconds,
                        label: "Revisión visual (\(audit.score)/10) detectó fallos → auto-reparando...",
                        kind: "repair"
                    )
                )
                self.showToast("Fallos visuales detectados (\(audit.score)/10) — reparando automáticamente...")
                if let idx = self.currentSessionIndex { self.saveSession(self.sessions[idx]) }
                self.sendPrompt(
                    "Revisión visual automática detectó problemas en la captura real de la vista previa (puntuación \(audit.score)/10):\n\(issuesText)\n\nCorrige todos estos fallos visuales y de ejecución manteniendo toda la jugabilidad y funcionalidad original, y devuelve el archivo HTML5 completo y verificado.",
                    extraImages: [img],
                    forceAttachArtifact: true,
                    isAutoRepair: true
                )
            } else {
                self.visualQABadge = "Visual \(audit.score)/10"
                self.appendDeliberation(
                    msgId: msgId,
                    step: DeliberationStep(
                        timestamp: audit.seconds,
                        label: "Verificación post-reparación (\(audit.score)/10): \(audit.summary)",
                        kind: "verify"
                    )
                )
                if let idx = self.currentSessionIndex { self.saveSession(self.sessions[idx]) }
            }
        }
    }

    func autoFixActiveWebError() {
        let errs = consoleEntries.filter { $0.level == "error" }
        guard !errs.isEmpty else { return }
        let summary = errs.suffix(5).map { e in
            let ln = e.line.map { " (línea \($0))" } ?? ""
            return "- \(e.message)\(ln)"
        }.joined(separator: "\n")
        sendPrompt(
            "Corrige estos errores en tiempo de ejecución del artefacto HTML/JS actual sin romper el diseño ni las funcionalidades existentes:\n\(summary)",
            forceAttachArtifact: true
        )
    }

    // MARK: - Sandbox Execution (Python / Node.js)

    func runActiveArtifactInSandbox() {
        guard let art = activeArtifact, art.isSandboxRunnable, !isRunningSandbox else { return }
        isRunningSandbox = true
        sandboxResult = nil
        let lang = art.kind == .javascript ? "js" : "python"
        let code = art.code
        Task { [weak self] in
            guard let self else { return }
            defer { self.isRunningSandbox = false }
            guard let url = URL(string: "\(self.proxyBaseURL)/v1/apex/sandbox/run") else { return }
            var req = URLRequest(url: url)
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = try? JSONSerialization.data(withJSONObject: ["language": lang, "code": code, "timeout": 8])
            if let (data, _) = try? await URLSession.shared.data(for: req),
               let res = try? JSONDecoder().decode(SandboxRunResult.self, from: data) {
                self.sandboxResult = res
            }
        }
    }

    // MARK: - Export & Harness Launchers

    func openActiveArtifactInBrowser() {
        guard let art = activeArtifact else { return }
        let outDir = dataDir.appendingPathComponent("studio_exports", isDirectory: true)
        try? FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        let slug = art.title.lowercased().replacingOccurrences(of: "[^a-z0-9]+", with: "_", options: .regularExpression).prefix(32)
        let url = outDir.appendingPathComponent("\(slug)_v\(art.version).\(art.kind.fileExtension)")
        try? art.code.write(to: url, atomically: true, encoding: .utf8)
        NSWorkspace.shared.open(url)
        showToast("Abierto: \(url.lastPathComponent)")
    }

    func saveActiveArtifactToWorkspace() {
        guard let art = activeArtifact else { return }
        let outDir = dataDir.appendingPathComponent("studio_exports", isDirectory: true)
        try? FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        let slug = art.title.lowercased().replacingOccurrences(of: "[^a-z0-9]+", with: "_", options: .regularExpression).prefix(32)
        let url = outDir.appendingPathComponent("\(slug)_v\(art.version).\(art.kind.fileExtension)")
        try? art.code.write(to: url, atomically: true, encoding: .utf8)
        showToast("Guardado en ApexSwarm/studio_exports/\(url.lastPathComponent)")
    }

    func launchHarnessInTerminal(scriptName: String) {
        let scriptPath = repoRoot.appendingPathComponent("scripts/\(scriptName)").path
        let fm = FileManager.default
        let devWorkspace = repoRoot.path
        let workDir = fm.fileExists(atPath: devWorkspace) ? devWorkspace : fm.homeDirectoryForCurrentUser.path
        let appleScript = """
        tell application "Terminal"
            activate
            do script "cd '\(workDir)' && '\(scriptPath)'"
        end tell
        """
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
        p.arguments = ["-e", appleScript]
        try? p.run()
        showToast("Lanzando \(scriptName) en Terminal")
    }

    func showToast(_ text: String) {
        statusToast = text
        Task { [weak self] in
            try? await Task.sleep(nanoseconds: 3_000_000_000)
            if self?.statusToast == text { self?.statusToast = nil }
        }
    }

    // MARK: - Helpers

    private func appendDeliberation(msgId: UUID, step: DeliberationStep) {
        guard let sIdx = currentSessionIndex,
              let mIdx = sessions[sIdx].messages.firstIndex(where: { $0.id == msgId }) else { return }
        if sessions[sIdx].messages[mIdx].deliberation.last?.label != step.label {
            sessions[sIdx].messages[mIdx].deliberation.append(step)
        }
    }

    private func updateAssistantMessage(msgId: UUID, content: String, reasoning: String, wallSec: Double, tokens: Int?, badge: String?) {
        guard let sIdx = currentSessionIndex,
              let mIdx = sessions[sIdx].messages.firstIndex(where: { $0.id == msgId }) else { return }
        sessions[sIdx].messages[mIdx].content = content
        sessions[sIdx].messages[mIdx].reasoning = reasoning
        sessions[sIdx].messages[mIdx].wallSeconds = wallSec
        if let tokens { sessions[sIdx].messages[mIdx].totalTokens = tokens }
        if let badge { sessions[sIdx].messages[mIdx].tierBadge = badge }
    }

    private func registerArtifact(_ proto: (ArtifactKind, String), forMessage msgId: UUID) {
        guard let sIdx = currentSessionIndex else { return }
        let nextVer = sessions[sIdx].artifacts.count + 1
        let prompt = sessions[sIdx].messages.last(where: { $0.role == "user" })?.content ?? "Artefacto"
        let title = String(prompt.prefix(36))
        let art = ArtifactVersion(version: nextVer, title: title, kind: proto.0, code: proto.1, sourcePrompt: prompt)
        sessions[sIdx].artifacts.append(art)
        if let mIdx = sessions[sIdx].messages.firstIndex(where: { $0.id == msgId }) {
            sessions[sIdx].messages[mIdx].artifactId = art.id
        }
        selectedArtifactId = art.id
        showStudioPane = true
        consoleEntries = []
        sandboxResult = nil
    }

    static func extractArtifact(from text: String, prompt: String) -> (ArtifactKind, String)? {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        // 1. Look for fenced code blocks (prefer largest HTML/SVG/Python/JS block)
        let pattern = "```([a-zA-Z0-9_+-]*)\\s*\\n([\\s\\S]*?)```"
        if let regex = try? NSRegularExpression(pattern: pattern, options: []) {
            let ns = trimmed as NSString
            let matches = regex.matches(in: trimmed, range: NSRange(location: 0, length: ns.length))
            var best: (ArtifactKind, String)? = nil
            for m in matches {
                let lang = ns.substring(with: m.range(at: 1)).lowercased().trimmingCharacters(in: .whitespaces)
                let code = ns.substring(with: m.range(at: 2)).trimmingCharacters(in: .whitespacesAndNewlines)
                guard code.count >= 20 else { continue }
                let kind: ArtifactKind
                if lang == "html" || lang == "htm" || code.lowercased().contains("<!doctype html") || code.lowercased().contains("<html") {
                    kind = .html
                } else if lang == "svg" || code.lowercased().hasPrefix("<svg") {
                    kind = .svg
                } else if lang == "python" || lang == "py" {
                    kind = .python
                } else if lang == "js" || lang == "javascript" || lang == "node" {
                    kind = .javascript
                } else if lang == "json" {
                    kind = .json
                } else {
                    kind = .code
                }
                if best == nil || (kind == .html && best!.0 != .html) || code.count > best!.1.count {
                    best = (kind, code)
                }
            }
            if let b = best { return b }
        }
        // 2. Raw HTML document without markdown fences
        let low = trimmed.lowercased()
        if low.contains("<!doctype html") || (low.contains("<html") && low.contains("</html>")) {
            return (.html, trimmed)
        }
        if low.hasPrefix("<svg") && low.contains("</svg>") {
            return (.svg, trimmed)
        }
        return nil
    }
}

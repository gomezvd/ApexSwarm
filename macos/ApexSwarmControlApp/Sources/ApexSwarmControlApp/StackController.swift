import AppKit
import Foundation
import ImageIO
import SwiftUI
import UniformTypeIdentifiers
#if canImport(LocalHarnessKit)
import LocalHarnessKit
#endif

@MainActor
final class StackController: ObservableObject {
    @Published var selectedTab: ApexControlTab = .chatStudio
    @Published var swarmModeEnabled: Bool = false
    let swarmCoordinator = SwarmCoordinator()
    @Published var activeContextLength: Int = 65536
    @Published var isHarnessRunning: Bool = false
    @Published var harnessStatusText: String? = nil
    @Published var selectedMode: ApexModelMode = .auto
    @Published var selectedHarnessBackend: HarnessBackendKind = {
        if let raw = UserDefaults.standard.string(forKey: "apex_harness_backend"),
           let parsed = HarnessBackendKind(rawValue: raw) {
            return parsed
        }
        return .opencode
    }() {
        didSet { UserDefaults.standard.set(selectedHarnessBackend.rawValue, forKey: "apex_harness_backend") }
    }
    @Published var harnessPermissionPolicy: HarnessPermissionPolicy = {
        if let raw = UserDefaults.standard.string(forKey: "apex_harness_permission_policy"),
           let parsed = HarnessPermissionPolicy(rawValue: raw) {
            return parsed
        }
        return .workspaceSafe
    }() {
        didSet {
            UserDefaults.standard.set(harnessPermissionPolicy.rawValue, forKey: "apex_harness_permission_policy")
            let policy = harnessPermissionPolicy
            let sessions = Array(harnessSessions.values)
            Task {
                for s in sessions { await s.setPermissionPolicy(policy) }
            }
        }
    }
    @Published var pendingPermissionRequest: HarnessPermissionRequest? = nil
    @Published var lastACPQuotaStatus: HarnessQuotaStatus? = nil
    private var pendingPermissionContinuation: CheckedContinuation<HarnessPermissionDecision, Never>? = nil
    @Published var selectedComputeDepth: ApexComputeDepth = {
        if let raw = UserDefaults.standard.string(forKey: "apex_compute_depth"),
           let parsed = ApexComputeDepth(rawValue: raw) {
            return parsed
        }
        return .balanced
    }() {
        didSet { UserDefaults.standard.set(selectedComputeDepth.rawValue, forKey: "apex_compute_depth") }
    }
    @Published var selectedEngine: ApexEngineKind = {
        if let raw = UserDefaults.standard.string(forKey: "apex_selected_engine"),
           let parsed = ApexEngineKind(rawValue: raw) {
            return parsed
        }
        return .v52
    }() {
        didSet { UserDefaults.standard.set(selectedEngine.rawValue, forKey: "apex_selected_engine") }
    }
    @Published var selectedInstallProfile: ApexInstallProfile = {
        if let raw = UserDefaults.standard.string(forKey: "apex_install_profile"),
           let parsed = ApexInstallProfile(rawValue: raw) {
            return parsed
        }
        return .auto
    }() {
        didSet {
            UserDefaults.standard.set(selectedInstallProfile.rawValue, forKey: "apex_install_profile")
            checkSetupStatus(openWizardIfMissing: false)
        }
    }
    @Published var ecoModeEnabled: Bool = UserDefaults.standard.bool(forKey: "apex_eco_mode") {
        didSet { UserDefaults.standard.set(ecoModeEnabled, forKey: "apex_eco_mode") }
    }
    @Published var artifactsOutputDirPath: String = UserDefaults.standard.string(forKey: "apex_artifacts_output_dir") ?? "" {
        didSet { UserDefaults.standard.set(artifactsOutputDirPath, forKey: "apex_artifacts_output_dir") }
    }
    @Published var autoVisualQAEnabled: Bool = (UserDefaults.standard.object(forKey: "apex_auto_visual_qa") as? Bool) ?? true {
        didSet { UserDefaults.standard.set(autoVisualQAEnabled, forKey: "apex_auto_visual_qa") }
    }
    @Published var deepLanesSetting: Int = {
        let saved = UserDefaults.standard.integer(forKey: "apex_deep_lanes")
        return saved > 0 ? saved : 12
    }() {
        didSet { UserDefaults.standard.set(deepLanesSetting, forKey: "apex_deep_lanes") }
    }
    @Published var toolLanesSetting: Int = {
        let saved = UserDefaults.standard.integer(forKey: "apex_tool_lanes")
        return saved > 0 ? saved : 6
    }() {
        didSet { UserDefaults.standard.set(toolLanesSetting, forKey: "apex_tool_lanes") }
    }
    @Published private var appliedEcoMode: Bool = UserDefaults.standard.bool(forKey: "apex_eco_mode")
    @Published private var appliedDeepLanes: Int = {
        let saved = UserDefaults.standard.integer(forKey: "apex_deep_lanes")
        return saved > 0 ? saved : 12
    }()
    @Published private var appliedToolLanes: Int = {
        let saved = UserDefaults.standard.integer(forKey: "apex_tool_lanes")
        return saved > 0 ? saved : 6
    }()
    @Published var attachActiveArtifact: Bool = false
    @Published var researchModeEnabled: Bool = false
    @Published var showStudioPane: Bool = false {
        didSet { if oldValue && !showStudioPane { invalidatePreview() } }
    }
    @Published var visualQABadge: String? = nil

    var hasPendingRestartSettings: Bool {
        guard isOnline else { return false }
        return selectedEngine != activeEngineKind
            || ecoModeEnabled != appliedEcoMode
            || deepLanesSetting != appliedDeepLanes
            || toolLanesSetting != appliedToolLanes
    }

    // Live Unified + Detailed Telemetry
    let telemetry = ApexTelemetryFeed()
    @Published private(set) var isOnline = false
    @Published private var reportedEngine: ApexEngineKind?
    @Published var stackBusy: Bool = false
    @Published var stackLogPreview: String = ""

    // Sessions, Chat & Live Studio Artifacts
    @Published var sessions: [ControlSession] = []
    @Published var currentSessionId: UUID = UUID() {
        didSet { if currentSessionId != oldValue { invalidatePreview() } }
    }
    @Published var selectedArtifactId: UUID? = nil {
        didSet { if selectedArtifactId != oldValue { invalidatePreview() } }
    }
    @Published var isGenerating: Bool = false
    @Published var streamStartTime: Date? = nil
    @Published var consoleEntries: [ConsoleEntry] = []
    @Published var liveFPS: Int = 0
    @Published var sandboxResult: SandboxRunResult? = nil
    @Published var isRunningSandbox: Bool = false
    @Published var statusToast: String? = nil
    @Published var pendingImages: [String] = []
    @Published var pendingDocuments: [ChatDocumentAttachment] = []
    @Published var extractingDocumentsCount: Int = 0
    var isExtractingDocument: Bool { extractingDocumentsCount > 0 }
    @Published var isCapturingSnapshot: Bool = false

    // First-Class Projects & Zero-Config Memory
    @Published var projects: [ApexProject] = []
    @Published var activeProjectId: String? = UserDefaults.standard.string(forKey: "apex_active_project_id") {
        didSet {
            if let v = activeProjectId, !v.isEmpty {
                UserDefaults.standard.set(v, forKey: "apex_active_project_id")
            } else {
                UserDefaults.standard.removeObject(forKey: "apex_active_project_id")
            }
        }
    }
    @Published var activeProjectMemories: [ProjectMemoryCard] = []
    @Published var lastCapturedMemories: [CapturedMemoryToast] = []
    @Published var projectsError: String? = nil

    // Portable First-Run Setup Wizard
    @Published var setupStatus: SetupStatus? = nil
    @Published var showSetupWizard: Bool = false
    @Published var isInstallingSetup: Bool = false
    @Published var setupProgress: Double = 0.0
    @Published var setupStepLabel: String = ""
    @Published var setupLog: String = ""
    @Published var setupError: String? = nil

    var captureWebSnapshot: ((@escaping (String?) -> Void) -> Void)? = nil

    let splashPort: Int = 18888
    let cloverPort: Int = 18938
    let mlxPort: Int = 18936
    let proxyPort: Int = 18940
    let repoRoot: URL
    let dataDir: URL
    let logsDir: URL
    let sessionsDir: URL

    var activeBackendPort: Int {
        activeEngineKind.port
    }

    var activeEngineKind: ApexEngineKind {
        reportedEngine ?? selectedEngine
    }

    private var telemetryTask: Task<Void, Never>? = nil
    var chatTask: Task<Void, Never>? = nil
    var generationMessageId: UUID?
    var generationSessionId: UUID?
    var harnessSessions: [String: ACPHarnessSession] = [:]
    var workspaceWatcher: WorkspaceFileWatcher? = nil
    private var previewRevision = UUID()
    private var stackTask: Task<Void, Never>?
    private let stackOwner = UUID().uuidString
    private var isQuitting = false
    private var hasStartedStack = false

    init() {
        let fm = FileManager.default
        let appSupportBase = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? fm.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support", isDirectory: true)
        let appSupport = appSupportBase.appendingPathComponent("ApexSwarm", isDirectory: true)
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
            let fresh = ControlSession(title: L("Nueva sesión", "New session"))
            sessions = [fresh]
            currentSessionId = fresh.id
        } else {
            currentSessionId = sessions[0].id
            selectedArtifactId = sessions[0].artifacts.last?.id
            showStudioPane = (selectedArtifactId != nil)
        }
        activateWorkspaceWatcher(for: currentSessionId)
        swarmCoordinator.stackController = self
        swarmCoordinator.refreshSwarmList()
        startTelemetryLoop()
        refreshProjects()
        checkSetupStatus(openWizardIfMissing: true)
    }

    // MARK: - Portable First-Run Setup Check & Online Downloader

    static func formatContextTokens(_ n: Int) -> String {
        if n >= 1024 && n % 1024 == 0 {
            return "\(n / 1024)K"
        }
        if n >= 1000 {
            return "\(n / 1000)K"
        }
        return "\(n)"
    }

    func checkSetupStatus(openWizardIfMissing: Bool = false) {
        guard FileManager.default.fileExists(atPath: repoRoot.appendingPathComponent("scripts/bootstrap_apexswarm.sh").path) else { return }
        Task {
            let profile = selectedInstallProfile.rawValue
            guard let result = try? await Self.runScript(
                "bootstrap_apexswarm.sh", arguments: ["--check", "--profile", profile], root: repoRoot,
                environment: ["APEX_DATA_DIR": dataDir.path, "APEX_MODEL_PROFILE": profile], includeStderr: false
            ), let status = try? JSONDecoder().decode(SetupStatus.self, from: result.output) else { return }
            setupStatus = status
            if openWizardIfMissing && !status.ready {
                showSetupWizard = true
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
        setupStepLabel = L("Iniciando descarga de componentes...", "Starting component download...")
        setupLog = ""
        Task { [self] in
            defer { isInstallingSetup = false }
            do {
                let profile = self.selectedInstallProfile.rawValue
                let result = try await Self.runScript(
                    "bootstrap_apexswarm.sh", arguments: ["--install", "--profile", profile], root: repoRoot,
                    environment: ["APEX_DATA_DIR": dataDir.path, "APEX_MODEL_PROFILE": profile]
                ) { lines in
                    await self.updateSetupLog(lines)
                }
                let exitCode = result.status
                if exitCode == 0 {
                    self.setupProgress = 100.0
                    self.setupStepLabel = L("Instalación completada", "Installation completed")
                    if self.selectedInstallProfile == .exl3 {
                        self.selectedEngine = .tensorfold
                    }
                    self.checkSetupStatus(openWizardIfMissing: false)
                    self.showToast(L("Componentes instalados correctamente", "Components installed successfully"))
                    self.showSetupWizard = false
                    self.startStack()
                } else {
                    self.setupError = "La instalación se detuvo (código \(exitCode)). Puedes reintentar; las descargas se reanudan automáticamente."
                }
            } catch {
                setupError = "No se pudo iniciar el instalador. \(error.localizedDescription)"
            }
        }
    }

    private func updateSetupLog(_ lines: [String]) {
        for line in lines {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            let parts = trimmed.split(separator: ":", maxSplits: 2)
            if parts.count == 3, parts[0] == "PROGRESS", let progress = Double(parts[1]) {
                setupProgress = progress
                setupStepLabel = String(parts[2])
            } else {
                setupLog += trimmed + "\n"
                if setupLog.count > 8000 { setupLog = String(setupLog.suffix(6000)) }
            }
        }
    }

    var currentSessionIndex: Int? {
        sessions.firstIndex(where: { $0.id == currentSessionId })
    }

    var currentSession: ControlSession {
        if let idx = currentSessionIndex { return sessions[idx] }
        return ControlSession(title: L("Nueva sesión", "New session"))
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

    // MARK: - Session Management

    func newSession() {
        let s = ControlSession(title: L("Nueva sesión", "New session"), projectId: activeProjectId)
        sessions.insert(s, at: 0)
        currentSessionId = s.id
        selectedArtifactId = nil
        showStudioPane = false
        consoleEntries = []
        sandboxResult = nil
        visualQABadge = nil
        activateWorkspaceWatcher(for: s.id)
        saveSession(s)
    }

    func selectSession(_ id: UUID) {
        currentSessionId = id
        selectedArtifactId = currentSession.artifacts.last?.id
        showStudioPane = (selectedArtifactId != nil)
        consoleEntries = []
        sandboxResult = nil
        visualQABadge = nil
        activateWorkspaceWatcher(for: id)
    }

    func deleteSession(_ id: UUID) {
        cleanupHarnessSession(for: id)
        let url = sessionsDir.appendingPathComponent("\(id.uuidString).json")
        try? FileManager.default.removeItem(at: url)
        sessions.removeAll(where: { $0.id == id })
        if sessions.isEmpty {
            let fresh = ControlSession(title: L("Nueva sesión", "New session"))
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
        showToast(L("Conversación eliminada", "Conversation deleted"))
    }

    func deleteAllOtherSessions() {
        let keepId = currentSessionId
        for s in sessions where s.id != keepId {
            cleanupHarnessSession(for: s.id)
            let url = sessionsDir.appendingPathComponent("\(s.id.uuidString).json")
            try? FileManager.default.removeItem(at: url)
        }
        sessions.removeAll(where: { $0.id != keepId })
        showToast(L("Conversaciones anteriores eliminadas", "Previous conversations deleted"))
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
            while !Task.isCancelled {
                guard let self else { return }
                await self.consumeTelemetryStream()
                guard !Task.isCancelled else { return }
                await self.pollTelemetryOnce()
                try? await Task.sleep(for: .seconds(1))
            }
        }
    }

    private lazy var telemetrySSESession: URLSession = {
        let cfg = URLSessionConfiguration.default
        cfg.timeoutIntervalForRequest = 300
        cfg.timeoutIntervalForResource = 0
        cfg.waitsForConnectivity = false
        return URLSession(configuration: cfg)
    }()

    func requestHarnessPermission(_ req: HarnessPermissionRequest) async -> HarnessPermissionDecision {
        // If another prompt is already waiting, deny the overlapping one safely rather than leaking continuations.
        if let existing = pendingPermissionContinuation {
            existing.resume(returning: .deny())
            pendingPermissionContinuation = nil
        }
        pendingPermissionRequest = req
        return await withCheckedContinuation { cont in
            self.pendingPermissionContinuation = cont
        }
    }

    func resolvePendingPermission(_ decision: HarnessPermissionDecision) {
        let cont = pendingPermissionContinuation
        pendingPermissionContinuation = nil
        pendingPermissionRequest = nil
        cont?.resume(returning: decision)
    }

    private func consumeTelemetryStream() async {
        guard let url = URL(string: "\(proxyBaseURL)/v1/apex/telemetry/stream") else { return }
        var request = URLRequest(url: url)
        request.timeoutInterval = 300
        request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        do {
            let (bytes, response) = try await telemetrySSESession.bytes(for: request)
            guard let http = response as? HTTPURLResponse, http.statusCode == 200,
                  http.mimeType == "text/event-stream" else { return }
            let decoder = JSONDecoder()
            for try await line in bytes.lines {
                guard !Task.isCancelled else { return }
                if line.hasPrefix("data:"),
                   let snapshot = try? decoder.decode(TelemetrySnapshot.self, from: Data(line.dropFirst(5).utf8)) {
                    updateTelemetry(snapshot)
                }
            }
        } catch {
            // The caller polls once before reconnecting the stream.
        }
    }

    private func pollTelemetryOnce() async {
        guard let url = URL(string: "\(proxyBaseURL)/v1/apex/telemetry") else { return }
        var req = URLRequest(url: url)
        req.timeoutInterval = 2.0
        do {
            let (data, resp) = try await URLSession.shared.data(for: req)
            if (resp as? HTTPURLResponse)?.statusCode == 200 {
                let snapshot = try JSONDecoder().decode(TelemetrySnapshot.self, from: data)
                if !Task.isCancelled { updateTelemetry(snapshot) }
                return
            }
        } catch {
            // An unavailable or incompatible proxy is shown as disconnected.
        }
        guard !Task.isCancelled else { return }
        if isOnline { isOnline = false }
        telemetry.disconnect()
    }

    private func updateTelemetry(_ snapshot: TelemetrySnapshot) {
        if isOnline != snapshot.backend_ok { isOnline = snapshot.backend_ok }
        let engine = snapshot.backend_engine.flatMap(ApexEngineKind.init(rawValue:))
        if reportedEngine != engine { reportedEngine = engine }
        telemetry.update(snapshot)
    }

    // MARK: - Stack Process Control

    private struct ScriptResult: Sendable {
        let status: Int32
        let output: Data
    }

    private nonisolated static func runScript(
        _ script: String, arguments: [String], root: URL, environment: [String: String],
        includeStderr: Bool = true, onLines: (@Sendable ([String]) async -> Void)? = nil
    ) async throws -> ScriptResult {
        let lineStreamPair: (AsyncStream<[String]>, AsyncStream<[String]>.Continuation)? =
            onLines != nil ? AsyncStream<[String]>.makeStream() : nil
        let consumerTask: Task<Void, Never>? = if let onLines, let stream = lineStreamPair?.0 {
            Task {
                for await batch in stream {
                    await onLines(batch)
                }
            }
        } else {
            nil
        }
        let lineCont = lineStreamPair?.1

        let result: ScriptResult = try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                let process = Process()
                process.executableURL = URL(fileURLWithPath: "/bin/zsh")
                process.currentDirectoryURL = root
                process.arguments = [root.appendingPathComponent("scripts/\(script)").path] + arguments
                process.environment = ProcessInfo.processInfo.environment.merging(environment) { _, new in new }
                process.standardInput = FileHandle.nullDevice
                let pipe = Pipe()
                process.standardOutput = pipe
                process.standardError = includeStderr ? pipe : FileHandle.nullDevice

                do {
                    try process.run()
                } catch {
                    lineCont?.finish()
                    continuation.resume(throwing: error)
                    return
                }

                let reader = pipe.fileHandleForReading
                defer { try? reader.close() }

                var output = Data()
                if let lineCont {
                    var partialLine = Data()
                    while true {
                        let chunk = reader.availableData
                        if chunk.isEmpty { break }
                        output.append(chunk)
                        partialLine.append(chunk)
                        if let lastNewline = partialLine.lastIndex(of: 10) {
                            let lines = partialLine[..<lastNewline].split(separator: 10).map {
                                String(decoding: $0, as: UTF8.self)
                            }
                            lineCont.yield(lines)
                            partialLine.removeSubrange(...lastNewline)
                        }
                    }
                    if !partialLine.isEmpty {
                        lineCont.yield([String(decoding: partialLine, as: UTF8.self)])
                    }
                    lineCont.finish()
                } else {
                    output = reader.readDataToEndOfFile()
                }
                process.waitUntilExit()
                continuation.resume(returning: ScriptResult(status: process.terminationStatus, output: output))
            }
        }
        await consumerTask?.value
        return result
    }

    private var stackEnvironment: [String: String] {
        [
            "APEX_DATA_DIR": dataDir.path,
            "APEX_STACK_OWNER": stackOwner,
            "APEX_PROXY_PORT": String(proxyPort),
            "APEX_ENGINE": selectedEngine.rawValue,
            "APEX_ECO_MODE": ecoModeEnabled ? "1" : "0",
            "APEX_DEEP_LANES": String(deepLanesSetting),
            "APEX_TOOL_LANES": String(toolLanesSetting),
        ]
    }

    func startStack() {
        runStackCommand([], success: L("Motor \(selectedEngine.shortTitle) activo", "Engine \(selectedEngine.shortTitle) running"), failure: L("Error al iniciar motor", "Failed to start engine"))
    }

    func stopStack() {
        runStackCommand(["--stop"], success: L("Motor detenido", "Engine stopped"), failure: L("No se pudo detener el motor", "Failed to stop engine"))
    }

    func restartStack() {
        runStackCommand(["--restart"], success: L("Motor \(selectedEngine.shortTitle) reiniciado", "Engine \(selectedEngine.shortTitle) restarted"), failure: L("Error al reiniciar motor", "Failed to restart engine"))
    }

    private func runStackCommand(_ arguments: [String], success: String, failure: String) {
        guard !stackBusy, !isQuitting else { return }
        stackBusy = true
        telemetryTask?.cancel()
        if !arguments.isEmpty && isGenerating { cancelGeneration() }
        let environment = stackEnvironment
        stackTask = Task {
            defer {
                stackBusy = false
                stackTask = nil
                if !isQuitting { startTelemetryLoop() }
            }
            do {
                let result = try await Self.runScript(
                    "start_apexswarm_stack.sh", arguments: arguments, root: repoRoot, environment: environment
                )
                if arguments != ["--stop"] {
                    hasStartedStack = true
                    if result.status == 0 {
                        appliedEcoMode = ecoModeEnabled
                        appliedDeepLanes = deepLanesSetting
                        appliedToolLanes = toolLanesSetting
                    }
                }
                stackLogPreview = String(decoding: result.output, as: UTF8.self)
                showToast(result.status == 0 ? success : failure)
            } catch {
                stackLogPreview = error.localizedDescription
                showToast(failure)
            }
        }
    }

    func stopOwnedStackBeforeQuitting() async -> Bool {
        isQuitting = true
        telemetryTask?.cancel()
        if isGenerating { cancelGeneration() }
        await shutdownAllHarnessSessions()
        await swarmCoordinator.stopAllSwarms()
        await stackTask?.value
        if !hasStartedStack {
            return true
        }
        do {
            let result = try await Self.runScript(
                "start_apexswarm_stack.sh", arguments: ["--stop-owned"], root: repoRoot, environment: stackEnvironment
            )
            if result.status == 0 { return true }
            stackLogPreview = String(decoding: result.output, as: UTF8.self)
        } catch {
            stackLogPreview = error.localizedDescription
        }
        isQuitting = false
        startTelemetryLoop()
        showToast(L("No se pudieron detener los procesos de ApexSwarm", "Could not stop ApexSwarm processes"))
        return false
    }

    func refreshLogs() {
        let fm = FileManager.default
        let eng = activeEngineKind
        let logNames = [eng.logFilename] + eng.fallbackLogFilenames
        let candidateLogDirs = [logsDir, dataDir.appendingPathComponent("logs"), repoRoot.appendingPathComponent("output/apex_swarm")]
        let activeLogDir = candidateLogDirs.first(where: { dir in
            logNames.contains(where: { fm.fileExists(atPath: dir.appendingPathComponent($0).path) })
                || fm.fileExists(atPath: dir.appendingPathComponent("apex-proxy.log").path)
        }) ?? logsDir
        let existingBackendLogs = logNames
            .map { activeLogDir.appendingPathComponent($0) }
            .filter { fm.fileExists(atPath: $0.path) }
        let bLog = existingBackendLogs.max(by: { lhs, rhs in
            let ld = (try? lhs.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
            let rd = (try? rhs.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
            return ld < rd
        }) ?? activeLogDir.appendingPathComponent(eng.logFilename)
        let pLog = activeLogDir.appendingPathComponent("apex-proxy.log")
        let bTxt = (try? String(contentsOf: bLog, encoding: .utf8)) ?? ""
        let pTxt = (try? String(contentsOf: pLog, encoding: .utf8)) ?? ""
        let bTail = bTxt.split(separator: "\n").suffix(18).joined(separator: "\n")
        let pTail = pTxt.split(separator: "\n").suffix(18).joined(separator: "\n")
        stackLogPreview = "=== \(eng.shortTitle) (:\(eng.port) · \(bLog.lastPathComponent)) ===\n\(bTail)\n\n=== Proxy (:\(proxyPort)) ===\n\(pTail)"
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

    private static let thumbnailCache: NSCache<NSString, NSImage> = {
        let cache = NSCache<NSString, NSImage>()
        cache.countLimit = 48
        cache.totalCostLimit = 32 * 1024 * 1024
        return cache
    }()

    static func extractInlineDataImages(from markdown: String) -> (String, [String]) {
        guard markdown.contains("data:image/") else { return (markdown, []) }
        let pattern = #"!\[[^\]]*\]\((data:image\/[^)]+)\)"#
        guard let regex = try? NSRegularExpression(pattern: pattern, options: []) else {
            return (markdown, [])
        }
        let ns = markdown as NSString
        let matches = regex.matches(in: markdown, options: [], range: NSRange(location: 0, length: ns.length))
        if matches.isEmpty { return (markdown, []) }
        var urls: [String] = []
        for m in matches where m.numberOfRanges >= 2 {
            urls.append(ns.substring(with: m.range(at: 1)))
        }
        let cleaned = regex.stringByReplacingMatches(
            in: markdown,
            options: [],
            range: NSRange(location: 0, length: ns.length),
            withTemplate: ""
        ).trimmingCharacters(in: .whitespacesAndNewlines)
        return (cleaned, urls)
    }

    static func decodeDataURLToNSImage(_ dataURL: String) -> NSImage? {
        let key = dataURL as NSString
        if let cached = thumbnailCache.object(forKey: key) { return cached }
        guard let comma = dataURL.firstIndex(of: ",") else { return nil }
        let b64 = String(dataURL[dataURL.index(after: comma)...])
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: 512,
        ]
        guard let data = Data(base64Encoded: b64),
              let source = CGImageSourceCreateWithData(data as CFData, nil),
              let thumbnail = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else { return nil }
        let image = NSImage(cgImage: thumbnail, size: .zero)
        thumbnailCache.setObject(image, forKey: key, cost: thumbnail.bytesPerRow * thumbnail.height + key.length * 2)
        return image
    }

    func pickImagesFromPanel() {
        pickAttachmentsFromPanel()
    }

    func addImage(from url: URL) {
        guard let img = NSImage(contentsOf: url) else { return }
        addImage(nsImage: img)
    }

    func addImage(nsImage: NSImage) {
        guard let urlStr = Self.encodeImageToJPEGDataURL(nsImage) else { return }
        if pendingImages.count >= 4 {
            showToast(L("Máximo 4 imágenes por mensaje", "Maximum 4 images per message"))
            return
        }
        pendingImages.append(urlStr)
    }

    func removePendingImage(at index: Int) {
        guard pendingImages.indices.contains(index) else { return }
        pendingImages.remove(at: index)
    }

    var isPiBinaryInstalled: Bool {
        let fm = FileManager.default
        let home = fm.homeDirectoryForCurrentUser.path
        let candidates = [
            "\(home)/.local/pi_runtime/bin/pi",
            "\(home)/lmig-pi/bin/pi",
            "\(home)/.local/bin/pi",
            "/opt/homebrew/bin/pi",
            "/usr/local/bin/pi",
        ]
        return candidates.contains { fm.isExecutableFile(atPath: $0) }
    }

    // MARK: - Chat Streaming + Auto Artifact Extraction

    func cancelGeneration() {
        cancelActiveHarnessTurn()
        chatTask?.cancel()
        chatTask = nil
        if let sessionId = generationSessionId {
            saveUpdatedSession(sessionId)
        }
        generationMessageId = nil
        generationSessionId = nil
        isGenerating = false
        streamStartTime = nil
        showToast(L("Generación cancelada", "Generation cancelled"))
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
        if !isAutoRepair && isExtractingDocument {
            showToast(L("Espera un momento mientras se procesan los documentos adjuntos...", "Please wait while attached documents are being extracted..."))
            return
        }
        let attachedImages = (isAutoRepair ? [] : pendingImages) + extraImages
        let attachedDocuments = isAutoRepair ? [] : pendingDocuments
        var trimmed = rawPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty && !attachedDocuments.isEmpty {
            trimmed = attachedDocuments.count == 1
                ? L("Analiza y resume este documento.", "Analyze and summarize this document.")
                : L("Analiza y resume estos documentos.", "Analyze and summarize these documents.")
        } else if trimmed.isEmpty && !attachedImages.isEmpty {
            trimmed = L("Analiza esta imagen en detalle.", "Analyze this image in detail.")
        }
        guard !trimmed.isEmpty, !isGenerating else { return }
        guard let sIdx = currentSessionIndex else { return }

        let lowerQuick = trimmed.lowercased()
        if !isAutoRepair && (swarmModeEnabled || lowerQuick.hasPrefix("/swarm ") || lowerQuick == "/swarm") {
            let goalText: String
            if lowerQuick.hasPrefix("/swarm ") {
                goalText = String(trimmed.dropFirst(7)).trimmingCharacters(in: .whitespacesAndNewlines)
            } else if lowerQuick == "/swarm" {
                goalText = ""
            } else {
                goalText = trimmed
            }
            swarmModeEnabled = false
            selectedTab = .swarm
            if !goalText.isEmpty {
                let userMsg = ChatMessage(role: "user", content: trimmed, imageDataURLs: attachedImages)
                sessions[sIdx].messages.append(userMsg)
                let confirmMsg = ChatMessage(
                    role: "assistant",
                    content: "Swarm multi-agente lanzado en la pestaña **Swarm** con motor **\(swarmCoordinator.effectiveSwarmBackend().shortBadge)** para el objetivo:\n\n> \(goalText)",
                    tierBadge: "Swarm · \(swarmCoordinator.effectiveSwarmBackend().shortBadge)"
                )
                sessions[sIdx].messages.append(confirmMsg)
                saveSession(sessions[sIdx])
                swarmCoordinator.launchSwarm(goal: goalText)
            }
            return
        }
        var forceFastMode = false
        if lowerQuick.hasPrefix("/fast ") {
            trimmed = String(trimmed.dropFirst(6)).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { return }
            forceFastMode = true
        }
        if !isAutoRepair {
            pendingImages = []
            pendingDocuments = []
            visualQABadge = nil
        }
        let sessionId = sessions[sIdx].id

        if sessions[sIdx].messages.isEmpty {
            sessions[sIdx].title = String(trimmed.prefix(46))
        }
        let userMsg = ChatMessage(role: "user", content: trimmed, imageDataURLs: attachedImages, documents: attachedDocuments)
        sessions[sIdx].messages.append(userMsg)

        let assistantMsg = ChatMessage(role: "assistant", content: "")
        sessions[sIdx].messages.append(assistantMsg)
        let msgId = assistantMsg.id
        generationSessionId = sessionId
        generationMessageId = msgId
        sessions[sIdx].updatedAt = Date()
        saveSession(sessions[sIdx])

        isGenerating = true
        streamStartTime = Date()
        let lowerTrimmed = trimmed.lowercased()
        let isResearchRequest = researchModeEnabled || lowerTrimmed.hasPrefix("/research ") || lowerTrimmed.hasPrefix("/investiga ")
        let looksLikeArtifactFix: Bool = {
            guard activeArtifact != nil, !isResearchRequest else { return false }
            let fixSignals = [
                "arregla", "corrige", "repara", "fallo", "error", "bug", "no funciona", "no se mueve",
                "no responde", "cambia", "modifica", "ajusta", "mejora", "añade", "agrega", "quita",
                "mueve", "gira", "voltea", "orienta", "color", "tamaño", "velocidad", "botón", "hud",
                "fix", "repair", "broken", "doesn't work", "change", "update", "adjust", "improve", "tweak"
            ]
            return trimmed.count < 450 && fixSignals.contains { lowerTrimmed.contains($0) }
        }()
        let shouldAttach = !isResearchRequest && (forceAttachArtifact || attachActiveArtifact || looksLikeArtifactFix)
        let activeArt = shouldAttach ? activeArtifact : nil
        let mode: ApexModelMode = forceFastMode ? .fast : ((isResearchRequest && selectedMode == .fast) ? .auto : selectedMode)
        let harnessBackend = effectiveHarnessBackend
        if harnessBackend != .directApex {
            chatTask?.cancel()
            sendPromptViaHarness(
                backend: harnessBackend,
                prompt: trimmed,
                attachedImages: attachedImages,
                attachedDocuments: attachedDocuments,
                sessionId: sessionId,
                msgId: msgId,
                mode: mode,
                activeArtifact: activeArt,
                isResearchRequest: isResearchRequest
            )
            return
        }
        let computeDepth = selectedComputeDepth
        let ecoFlag = ecoModeEnabled

        // Build OpenAI message history (multimodal image_url + compact prior code; full artifact goes via active_artifact_code!)
        var apiMessages: [[String: Any]] = []
        let prior = Array(sessions[sIdx].messages.dropLast().suffix(6))
        for (idx, m) in prior.enumerated() {
            let isCurrent = (idx == prior.count - 1)
            var textContent = isCurrent ? m.content : Self.compactHistoryMessage(m.content, role: m.role)
            if m.role == "user" && !m.documents.isEmpty {
                let docLimit = isCurrent ? 120_000 : 12_000
                let docBlock = Self.formatAttachedDocumentsBlock(m.documents, perDocLimit: docLimit)
                if !docBlock.isEmpty {
                    textContent = textContent.isEmpty ? docBlock : "\(textContent)\n\n\(docBlock)"
                }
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
            var extractedArtifact: ArtifactVersion?
            do {
                guard let url = URL(string: "\(self.proxyBaseURL)/v1/chat/completions") else { return }
                var req = URLRequest(url: url)
                req.httpMethod = "POST"
                req.setValue("application/json", forHTTPHeaderField: "Content-Type")
                req.setValue(sessionId.uuidString, forHTTPHeaderField: "X-Apex-Session-Id")
                if let pid = self.activeProjectId, !pid.isEmpty {
                    req.setValue(pid, forHTTPHeaderField: "X-Apex-Project-Id")
                }
                req.timeoutInterval = 900
                var payload: [String: Any] = [
                    "model": mode.rawValue,
                    "stream": true,
                    "messages": apiMessages,
                    "max_tokens": isResearchRequest ? 16384 : (computeDepth == .balanced ? 16384 : 32768),
                ]
                if let art = activeArt, art.isWebPreviewable {
                    payload["active_artifact_code"] = art.code
                    payload["active_artifact_prompt"] = art.sourcePrompt.isEmpty ? art.title : art.sourcePrompt
                    let liveErrs = self.consoleEntries
                        .filter { $0.level == "error" }
                        .suffix(15)
                        .map { $0.message }
                    if !liveErrs.isEmpty {
                        payload["client_errors"] = liveErrs
                    }
                }
                if isResearchRequest {
                    payload["apex_mode"] = "research"
                }
                if mode != .fast {
                    payload["reasoning_effort"] = computeDepth.rawValue
                    payload["apex_compute"] = computeDepth.apexComputeLevel
                }
                if ecoFlag {
                    payload["apex_eco"] = true
                }
                req.httpBody = try JSONSerialization.data(withJSONObject: payload)

                let (bytes, resp) = try await URLSession.shared.bytes(for: req)
                if let http = resp as? HTTPURLResponse {
                    if http.statusCode != 200 {
                        throw NSError(domain: "ApexSwarm", code: http.statusCode, userInfo: [NSLocalizedDescriptionKey: "HTTP \(http.statusCode)"])
                    }
                    self.handleCapturedMemoryHeader(http.value(forHTTPHeaderField: "X-Apex-Memory-Captured"))
                }

                var accContent = ""
                var accReasoning = ""
                var totalTok: Int? = nil
                var tierBadge: String? = nil
                var finishReason: String?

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
                                sessionId: sessionId,
                                msgId: msgId,
                                step: DeliberationStep(timestamp: elapsed, label: "Enrutado: \(tier) (\(lanes) carriles · \(kind)\(piv))", kind: "route")
                            )
                        } else if evType == "progress", let msg = ev["message"] as? String, !msg.isEmpty {
                            let clean = msg.replacingOccurrences(of: "[ApexSwarm · ", with: "").replacingOccurrences(of: "]", with: "")
                            self.appendDeliberation(
                                sessionId: sessionId,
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

                    if let choices = obj["choices"] as? [[String: Any]], let c0 = choices.first {
                        if let reason = c0["finish_reason"] as? String {
                            finishReason = reason
                        }
                        guard let delta = c0["delta"] as? [String: Any] else { continue }
                        if let r = delta["reasoning_content"] as? String {
                            accReasoning += r
                        }
                        if let c = delta["content"] as? String {
                            accContent += c
                        }
                        self.updateAssistantMessage(sessionId: sessionId, msgId: msgId, content: accContent, reasoning: accReasoning, wallSec: elapsed, tokens: totalTok, badge: tierBadge)
                    }
                }

                try Task.checkCancellation()
                let finalElapsed = Date().timeIntervalSince(t0)
                self.updateAssistantMessage(
                    sessionId: sessionId, msgId: msgId, content: accContent, reasoning: accReasoning,
                    wallSec: finalElapsed, tokens: totalTok, badge: tierBadge, finishReason: finishReason
                )

                let (cleanedText, generatedImgs) = Self.extractInlineDataImages(from: accContent)
                if !generatedImgs.isEmpty {
                    self.updateAssistantMessage(
                        sessionId: sessionId, msgId: msgId, content: cleanedText, reasoning: accReasoning,
                        wallSec: finalElapsed, tokens: totalTok, badge: tierBadge, finishReason: finishReason,
                        images: generatedImgs
                    )
                }
                if let extracted = Self.extractArtifact(from: accContent, prompt: trimmed) {
                    extractedArtifact = self.registerArtifact(extracted, sessionId: sessionId, forMessage: msgId)
                }
            } catch {
                if !Task.isCancelled {
                    self.updateAssistantMessage(
                        sessionId: sessionId,
                        msgId: msgId,
                        content: "Error al conectar con ApexSwarm (`\(self.proxyBaseURL)`): \(error.localizedDescription)\n\nAsegúrate de que el stack esté iniciado en *Motor y Ajustes*.",
                        reasoning: "",
                        wallSec: Date().timeIntervalSince(t0),
                        tokens: nil,
                        badge: "error"
                    )
                }
            }
            guard self.generationMessageId == msgId else { return }
            self.saveUpdatedSession(sessionId)
            self.generationSessionId = nil
            self.generationMessageId = nil
            self.chatTask = nil
            self.isGenerating = false
            self.streamStartTime = nil

            // Post-delivery visual & runtime verification is now unified in LiveArtifactPane via /v1/apex/review_session
            // (eliminating the legacy competing dual-loop auto-repair race).
            _ = extractedArtifact
        }
    }

    private func invalidatePreview() {
        previewRevision = UUID()
        captureWebSnapshot = nil
        isCapturingSnapshot = false
        liveFPS = 0
        visualQABadge = nil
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
        showToast(L("Abierto: \(url.lastPathComponent)", "Opened: \(url.lastPathComponent)"))
    }

    func saveActiveArtifactToWorkspace() {
        guard let art = activeArtifact else { return }
        let outDir = dataDir.appendingPathComponent("studio_exports", isDirectory: true)
        try? FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        let slug = art.title.lowercased().replacingOccurrences(of: "[^a-z0-9]+", with: "_", options: .regularExpression).prefix(32)
        let url = outDir.appendingPathComponent("\(slug)_v\(art.version).\(art.kind.fileExtension)")
        try? art.code.write(to: url, atomically: true, encoding: .utf8)
        showToast(L("Guardado en ApexSwarm/studio_exports/\(url.lastPathComponent)", "Saved to ApexSwarm/studio_exports/\(url.lastPathComponent)"))
    }

    private static func shellSingleQuoted(_ s: String) -> String {
        "'" + s.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    private static func appleScriptStringEscaped(_ s: String) -> String {
        s.replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
    }

    func launchHarnessInTerminal(scriptName: String) {
        let scriptPath = repoRoot.appendingPathComponent("scripts/\(scriptName)").path
        let fm = FileManager.default
        let devWorkspace = repoRoot.path
        let workDir = fm.fileExists(atPath: devWorkspace) ? devWorkspace : fm.homeDirectoryForCurrentUser.path
        let shellCmd = "cd \(Self.shellSingleQuoted(workDir)) && \(Self.shellSingleQuoted(scriptPath))"
        let escapedCmd = Self.appleScriptStringEscaped(shellCmd)
        let appleScript = """
        tell application "Terminal"
            activate
            do script "\(escapedCmd)"
        end tell
        """
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
        p.arguments = ["-e", appleScript]
        try? p.run()
        showToast(L("Lanzando \(scriptName) en Terminal", "Launching \(scriptName) in Terminal"))
    }

    func showToast(_ text: String) {
        statusToast = text
        Task { [weak self] in
            try? await Task.sleep(nanoseconds: 3_000_000_000)
            if self?.statusToast == text { self?.statusToast = nil }
        }
    }

    // MARK: - Helpers

    func saveUpdatedSession(_ sessionId: UUID) {
        guard let sIdx = sessions.firstIndex(where: { $0.id == sessionId }) else { return }
        sessions[sIdx].updatedAt = Date()
        saveSession(sessions[sIdx])
    }

    func appendDeliberation(sessionId: UUID, msgId: UUID, step: DeliberationStep) {
        guard let sIdx = sessions.firstIndex(where: { $0.id == sessionId }),
              let mIdx = sessions[sIdx].messages.firstIndex(where: { $0.id == msgId }) else { return }
        if sessions[sIdx].messages[mIdx].deliberation.last?.label != step.label {
            sessions[sIdx].messages[mIdx].deliberation.append(step)
        }
    }

    func updateAssistantMessage(
        sessionId: UUID, msgId: UUID, content: String, reasoning: String,
        wallSec: Double, tokens: Int?, badge: String?, finishReason: String? = nil,
        images: [String]? = nil
    ) {
        guard let sIdx = sessions.firstIndex(where: { $0.id == sessionId }),
              let mIdx = sessions[sIdx].messages.firstIndex(where: { $0.id == msgId }) else { return }
        sessions[sIdx].messages[mIdx].content = content
        sessions[sIdx].messages[mIdx].reasoning = reasoning
        sessions[sIdx].messages[mIdx].wallSeconds = wallSec
        if let tokens { sessions[sIdx].messages[mIdx].totalTokens = tokens }
        if let badge { sessions[sIdx].messages[mIdx].tierBadge = badge }
        if let finishReason { sessions[sIdx].messages[mIdx].finishReason = finishReason }
        if let images, !images.isEmpty { sessions[sIdx].messages[mIdx].imageDataURLs = images }
    }

    func registerArtifact(_ proto: (ArtifactKind, String), sessionId: UUID, forMessage msgId: UUID) -> ArtifactVersion? {
        guard let sIdx = sessions.firstIndex(where: { $0.id == sessionId }),
              let mIdx = sessions[sIdx].messages.firstIndex(where: { $0.id == msgId }) else { return nil }
        let nextVer = sessions[sIdx].artifacts.count + 1
        let prompt = sessions[sIdx].messages.last(where: { $0.role == "user" })?.content ?? "Artefacto"
        let title = String(prompt.prefix(36))
        let art = ArtifactVersion(version: nextVer, title: title, kind: proto.0, code: proto.1, sourcePrompt: prompt)
        sessions[sIdx].artifacts.append(art)
        sessions[sIdx].messages[mIdx].artifactId = art.id
        persistArtifactToDisk(art)
        if currentSessionId == sessionId {
            selectedArtifactId = art.id
            showStudioPane = true
            consoleEntries = []
            sandboxResult = nil
        }
        return art
    }

    var defaultArtifactsDirURL: URL {
        dataDir.appendingPathComponent("artifacts", isDirectory: true)
    }

    var artifactsOutputDirURL: URL {
        let trimmed = artifactsOutputDirPath.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty {
            return URL(fileURLWithPath: (trimmed as NSString).expandingTildeInPath, isDirectory: true)
        }
        return defaultArtifactsDirURL
    }

    func chooseArtifactsFolder() {
        let panel = NSOpenPanel()
        panel.title = "Seleccionar carpeta para guardar artefactos"
        panel.prompt = "Seleccionar"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.canCreateDirectories = true
        panel.directoryURL = artifactsOutputDirURL
        if panel.runModal() == .OK, let url = panel.url {
            artifactsOutputDirPath = url.path
            try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
            showToast(L("Carpeta de artefactos: \(url.lastPathComponent)", "Artifacts folder: \(url.lastPathComponent)"))
        }
    }

    func resetArtifactsFolder() {
        artifactsOutputDirPath = ""
        try? FileManager.default.createDirectory(at: defaultArtifactsDirURL, withIntermediateDirectories: true)
        showToast(L("Carpeta de artefactos restaurada por defecto", "Artifacts folder reset to default"))
    }

    func openArtifactsFolderInFinder() {
        let url = artifactsOutputDirURL
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        NSWorkspace.shared.open(url)
    }

    private func persistArtifactToDisk(_ art: ArtifactVersion) {
        let dir = artifactsOutputDirURL
        do {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "-_"))
            let rawSlug = art.title
                .components(separatedBy: allowed.inverted)
                .filter { !$0.isEmpty }
                .joined(separator: "_")
                .prefix(40)
            let slug = rawSlug.isEmpty ? "artifact" : String(rawSlug)
            let df = DateFormatter()
            df.dateFormat = "yyyyMMdd_HHmmss"
            let stamp = df.string(from: Date())
            let fileURL = dir.appendingPathComponent("\(stamp)_\(slug)_v\(art.version).\(art.kind.fileExtension)")
            try art.code.write(to: fileURL, atomically: true, encoding: .utf8)
        } catch {
            // Non-fatal: artifact remains safely stored inside session JSON.
        }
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
                let lowCode = code.lowercased()
                let hasHTMLMarkup = lowCode.contains("<!doctype html") || lowCode.contains("<html") || (lowCode.contains("<body") && lowCode.contains("</body>")) || (lowCode.contains("<canvas") && lowCode.contains("<script"))
                let hasSVGMarkup = lowCode.contains("<svg") && lowCode.contains("</svg>")
                let kind: ArtifactKind
                if (lang == "html" || lang == "htm") && hasHTMLMarkup {
                    kind = .html
                } else if hasHTMLMarkup {
                    kind = .html
                } else if (lang == "svg" || lowCode.hasPrefix("<svg")) && hasSVGMarkup {
                    kind = .svg
                } else if lang == "html" || lang == "htm" || lang == "svg" {
                    // Reject prose-only fenced blocks masquerading as HTML/SVG
                    continue
                } else if lang == "python" || lang == "py" {
                    kind = .python
                } else if lang == "js" || lang == "javascript" || lang == "node" {
                    kind = .javascript
                } else if lang == "json" {
                    kind = .json
                } else {
                    kind = .code
                }
                if let (bestKind, bestCode) = best {
                    if (kind == .html && bestKind != .html)
                        || ((bestKind != .html || kind == .html) && code.count > bestCode.count) {
                        best = (kind, code)
                    }
                } else {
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

@MainActor
final class ApexTelemetryFeed: ObservableObject {
    @Published private(set) var snapshot: TelemetrySnapshot?
    private(set) var tpsHistory: [Double] = []

    func update(_ snapshot: TelemetrySnapshot) {
        tpsHistory.append(snapshot.unified.aggregate_tps)
        if tpsHistory.count > 90 { tpsHistory.removeFirst(tpsHistory.count - 90) }
        self.snapshot = snapshot
    }

    func disconnect() {
        guard var offline = snapshot, offline.backend_ok || offline.unified.stage != "offline" else { return }
        offline.backend_ok = false
        offline.unified.status = "Stack detenido"
        offline.unified.stage = "offline"
        offline.unified.active_lanes = 0
        offline.unified.aggregate_tps = 0
        snapshot = offline
    }
}

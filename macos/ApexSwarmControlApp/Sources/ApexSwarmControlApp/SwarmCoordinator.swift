import AppKit
import Foundation
import SwiftUI

@MainActor
final class SwarmCoordinator: ObservableObject {
    @Published var swarms: [SwarmListRow] = []
    @Published var activeSwarm: SwarmSessionModel? = nil
    @Published var selectedMemberName: String = "coordinator"
    @Published var agentLogs: [String: [SwarmAgentLogEntry]] = [:]
    @Published var preferredBackend: HarnessBackendKind = .omp
    @Published var maxWorkersSetting: Int = 6
    @Published var isStarting: Bool = false
    @Published var lastError: String? = nil
    @Published var previewArtifacts: [ArtifactVersion] = []
    @Published var activePreviewArtifact: ArtifactVersion? = nil

    weak var stackController: StackController?

    private var sessions: [String: ACPHarnessSession] = [:]       // key: "\(swarmId):\(memberName)"
    private var memberTasks: [String: Task<Void, Never>] = [:]
    private var pendingInbox: [String: [String]] = [:]
    private var startedMembers: Set<String> = []
    private var sseTask: Task<Void, Never>? = nil
    private var watchdogTask: Task<Void, Never>? = nil
    private var idleSinceBySwarm: [String: Date] = [:]
    private var monitorNudgesBySwarm: [String: Int] = [:]
    private var truncationRetries: [String: Int] = [:]
    private var completedSwarms: Set<String> = []
    private var workspaceWatcher: WorkspaceFileWatcher? = nil

    private var proxyBaseURL: String {
        stackController?.proxyBaseURL ?? "http://127.0.0.1:18940"
    }

    private var repoRoot: URL {
        stackController?.repoRoot ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("next-lm_v1.0/ApexSwarm")
    }

    private var dataDir: URL {
        stackController?.dataDir ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support/ApexSwarm")
    }

    var activeWorkingAgentCount: Int {
        activeSwarm?.workingCount ?? 0
    }

    func effectiveSwarmBackend() -> HarnessBackendKind {
        if preferredBackend == .omp,
           HarnessRuntimeLocator.locateBinary(for: .omp, repoRoot: repoRoot, dataDir: dataDir) != nil {
            return .omp
        }
        if HarnessRuntimeLocator.locateBinary(for: .opencode, repoRoot: repoRoot, dataDir: dataDir) != nil {
            return .opencode
        }
        if HarnessRuntimeLocator.locateBinary(for: .omp, repoRoot: repoRoot, dataDir: dataDir) != nil {
            return .omp
        }
        return .omp
    }

    // MARK: - List & Load Swarms

    func refreshSwarmList() {
        Task {
            guard let url = URL(string: "\(proxyBaseURL)/v1/swarm") else { return }
            do {
                let (data, _) = try await URLSession.shared.data(from: url)
                struct Resp: Codable { let ok: Bool; let swarms: [SwarmListRow] }
                if let parsed = try? JSONDecoder().decode(Resp.self, from: data), parsed.ok {
                    self.swarms = parsed.swarms
                    if self.activeSwarm == nil, let first = parsed.swarms.first {
                        await self.selectSwarm(id: first.id)
                    }
                }
            } catch {
                // Proxy may still be booting
            }
        }
    }

    func selectSwarm(id: String) async {
        guard let url = URL(string: "\(proxyBaseURL)/v1/swarm/\(id)") else { return }
        do {
            let (data, _) = try await URLSession.shared.data(from: url)
            if let s = try? JSONDecoder().decode(SwarmSessionModel.self, from: data) {
                self.activeSwarm = s
                if !s.members.contains(where: { $0.name == self.selectedMemberName }) {
                    self.selectedMemberName = "coordinator"
                }
                self.attachWorkspaceWatcher(for: s)
                self.connectEventStream(swarmId: s.id)
                if s.status == "running" {
                    self.reconcileUnstartedMembers(for: s)
                    self.startSwarmWatchdog(swarmId: s.id)
                } else {
                    self.watchdogTask?.cancel()
                    self.watchdogTask = nil
                }
            }
        } catch {
            self.lastError = "No se pudo cargar el swarm: \(error.localizedDescription)"
        }
    }

    // MARK: - Launch New Swarm (/swarm <goal>)

    func launchSwarm(goal rawGoal: String) {
        let goal = rawGoal.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !goal.isEmpty else { return }
        isStarting = true
        lastError = nil

        let chosenBackend = effectiveSwarmBackend()
        let backendTag = (chosenBackend == .omp) ? "omp" : "opencode"

        Task {
            defer { self.isStarting = false }
            guard let url = URL(string: "\(self.proxyBaseURL)/v1/swarm") else { return }
            var req = URLRequest(url: url)
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            let body: [String: Any] = [
                "goal": goal,
                "backend": backendTag,
                "coordinator_model": "apex-swarm-auto",
                "default_worker_model": "apex-swarm-auto",
                "max_workers": self.maxWorkersSetting,
            ]
            req.httpBody = try? JSONSerialization.data(withJSONObject: body)

            do {
                let (data, resp) = try await URLSession.shared.data(for: req)
                if let http = resp as? HTTPURLResponse, http.statusCode >= 400 {
                    let msg = String(data: data, encoding: .utf8) ?? "HTTP \(http.statusCode)"
                    self.lastError = "Error creando swarm: \(msg)"
                    return
                }
                struct CreateResp: Codable { let ok: Bool; let swarm: SwarmSessionModel }
                let parsed = try JSONDecoder().decode(CreateResp.self, from: data)
                let swarm = parsed.swarm
                self.activeSwarm = swarm
                self.selectedMemberName = "coordinator"
                self.agentLogs = [:]
                self.previewArtifacts = []
                self.activePreviewArtifact = nil
                self.attachWorkspaceWatcher(for: swarm)
                self.connectEventStream(swarmId: swarm.id)
                self.startSwarmWatchdog(swarmId: swarm.id)
                self.refreshSwarmList()

                if let coord = swarm.members.first(where: { $0.name == "coordinator" }) {
                    self.startMemberTurn(
                        swarm: swarm,
                        member: coord,
                        turnPrompt: self.buildCoordinatorInitialPrompt(swarm: swarm)
                    )
                }
            } catch {
                self.lastError = "Error lanzando swarm: \(error.localizedDescription)"
            }
        }
    }

    // MARK: - SSE Event Stream (/v1/swarm/{id}/events)

    private func connectEventStream(swarmId: String) {
        sseTask?.cancel()
        sseTask = Task { [weak self] in
            guard let self else { return }
            guard let url = URL(string: "\(self.proxyBaseURL)/v1/swarm/\(swarmId)/events") else { return }
            var req = URLRequest(url: url)
            req.setValue("text/event-stream", forHTTPHeaderField: "Accept")
            req.timeoutInterval = 3600

            do {
                let (bytes, _) = try await URLSession.shared.bytes(for: req)
                for try await line in bytes.lines {
                    if Task.isCancelled { break }
                    guard line.hasPrefix("data: ") else { continue }
                    let jsonStr = String(line.dropFirst(6))
                    guard let d = jsonStr.data(using: .utf8) else { continue }
                    self.handleSSEEvent(data: d, swarmId: swarmId)
                }
            } catch {
                if !Task.isCancelled {
                    // Silent reconnect on drop while swarm is running
                    try? await Task.sleep(nanoseconds: 1_500_000_000)
                    if !Task.isCancelled, self.activeSwarm?.id == swarmId, self.activeSwarm?.status == "running" {
                        self.connectEventStream(swarmId: swarmId)
                    }
                }
            }
        }
    }

    private func handleSSEEvent(data: Data, swarmId: String) {
        guard let raw = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let evType = raw["type"] as? String,
              let payloadObj = raw["payload"],
              JSONSerialization.isValidJSONObject(payloadObj),
              let payloadData = try? JSONSerialization.data(withJSONObject: payloadObj) else { return }

        let dec = JSONDecoder()
        switch evType {
        case "snapshot":
            if let snap = try? dec.decode(SwarmSessionModel.self, from: payloadData) {
                self.activeSwarm = snap
                if snap.status == "running" {
                    self.reconcileUnstartedMembers(for: snap)
                }
            }

        case "overview_updated":
            if let dict = payloadObj as? [String: Any], var s = self.activeSwarm, s.id == swarmId {
                if let t = dict["title"] as? String { s.title = t }
                if let g = dict["goal"] as? String { s.goal = g }
                self.activeSwarm = s
                self.refreshSwarmList()
            }

        case "group_updated":
            if let grp = try? dec.decode(SwarmWorkGroup.self, from: payloadData),
               var s = self.activeSwarm, s.id == swarmId {
                if let idx = s.groups.firstIndex(where: { $0.id == grp.id }) {
                    s.groups[idx] = grp
                } else {
                    s.groups.append(grp)
                }
                self.activeSwarm = s
            }

        case "member_added":
            struct AddedPayload: Codable { let member: SwarmMember; let post: SwarmBoardPost }
            if let ap = try? dec.decode(AddedPayload.self, from: payloadData),
               var s = self.activeSwarm, s.id == swarmId {
                if !s.members.contains(where: { $0.name == ap.member.name }) {
                    s.members.append(ap.member)
                }
                if !s.posts.contains(where: { $0.id == ap.post.id }) {
                    s.posts.append(ap.post)
                }
                self.activeSwarm = s
                self.refreshSwarmList()
                // Spawn real ACP worker immediately!
                let key = "\(swarmId):\(ap.member.name)"
                if !self.startedMembers.contains(key), s.status == "running" {
                    self.startMemberTurn(
                        swarm: s,
                        member: ap.member,
                        turnPrompt: self.buildWorkerInitialPrompt(swarm: s, member: ap.member)
                    )
                }
            }

        case "member_updated":
            if let m = try? dec.decode(SwarmMember.self, from: payloadData),
               var s = self.activeSwarm, s.id == swarmId,
               let idx = s.members.firstIndex(where: { $0.name == m.name }) {
                s.members[idx] = m
                self.activeSwarm = s
            }

        case "member_model_changed":
            struct ModelPayload: Codable { let member: SwarmMember; let post: SwarmBoardPost }
            if let mp = try? dec.decode(ModelPayload.self, from: payloadData),
               var s = self.activeSwarm, s.id == swarmId {
                if let idx = s.members.firstIndex(where: { $0.name == mp.member.name }) {
                    s.members[idx] = mp.member
                }
                if !s.posts.contains(where: { $0.id == mp.post.id }) {
                    s.posts.append(mp.post)
                }
                self.activeSwarm = s
            }

        case "member_killed":
            if let m = try? dec.decode(SwarmMember.self, from: payloadData),
               var s = self.activeSwarm, s.id == swarmId {
                if let idx = s.members.firstIndex(where: { $0.name == m.name }) {
                    s.members[idx] = m
                }
                self.activeSwarm = s
                self.terminateMemberProcess(swarmId: swarmId, memberName: m.name)
            }

        case "worktree_merged":
            struct MergePayload: Codable { let member: SwarmMember; let post: SwarmBoardPost }
            if let mp = try? dec.decode(MergePayload.self, from: payloadData),
               var s = self.activeSwarm, s.id == swarmId {
                if let idx = s.members.firstIndex(where: { $0.name == mp.member.name }) {
                    s.members[idx] = mp.member
                }
                if !s.posts.contains(where: { $0.id == mp.post.id }) {
                    s.posts.append(mp.post)
                }
                self.activeSwarm = s
                self.workspaceWatcher?.scanNow()
            }

        case "board_post":
            if let post = try? dec.decode(SwarmBoardPost.self, from: payloadData),
               var s = self.activeSwarm, s.id == swarmId {
                if !s.posts.contains(where: { $0.id == post.id }) {
                    s.posts.append(post)
                }
                if post.author == "coordinator" && post.content.contains("[SWARM_COMPLETE]") {
                    self.completedSwarms.insert(swarmId)
                }
                self.activeSwarm = s
                if s.status == "running" {
                    self.routeBoardMentions(swarm: s, post: post)
                }
            }

        case "timeline_added":
            if let snap = try? dec.decode(SwarmTimelineSnapshot.self, from: payloadData),
               var s = self.activeSwarm, s.id == swarmId {
                if !s.timeline.contains(where: { $0.id == snap.id }) {
                    s.timeline.append(snap)
                }
                self.activeSwarm = s
            }

        case "swarm_stopped":
            if let dict = payloadObj as? [String: Any],
               var s = self.activeSwarm, s.id == swarmId {
                s.status = (dict["status"] as? String) ?? "stopped"
                self.activeSwarm = s
                self.watchdogTask?.cancel()
                self.watchdogTask = nil
                self.terminateAllProcesses(for: swarmId)
                self.refreshSwarmList()
            }

        default:
            break
        }
    }

    // MARK: - Reconciliation, Watchdog & Mention Routing

    private func reconcileUnstartedMembers(for swarm: SwarmSessionModel) {
        guard swarm.status == "running" else { return }
        for m in swarm.members {
            let key = "\(swarm.id):\(m.name)"
            if m.memberState == .killed {
                if memberTasks[key] != nil || sessions[key] != nil {
                    terminateMemberProcess(swarmId: swarm.id, memberName: m.name)
                }
                continue
            }
            if m.name == "coordinator" || m.memberState == .done { continue }
            if !startedMembers.contains(key) {
                startMemberTurn(
                    swarm: swarm,
                    member: m,
                    turnPrompt: buildWorkerInitialPrompt(swarm: swarm, member: m)
                )
            }
        }
    }

    private func startSwarmWatchdog(swarmId: String) {
        watchdogTask?.cancel()
        watchdogTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 4_000_000_000)
                guard !Task.isCancelled, let self else { break }
                guard let current = self.activeSwarm, current.id == swarmId, current.status == "running" else {
                    break
                }
                // 1. Poll authoritative state so no worker added via swarm_add / helper / Web UI is ever missed on SSE hiccups
                if let url = URL(string: "\(self.proxyBaseURL)/v1/swarm/\(swarmId)"),
                   let (data, _) = try? await URLSession.shared.data(from: url),
                   let latest = try? JSONDecoder().decode(SwarmSessionModel.self, from: data) {
                    if self.activeSwarm?.id == swarmId {
                        self.activeSwarm = latest
                    }
                    if latest.status != "running" {
                        break
                    }
                    if latest.posts.contains(where: { $0.author == "coordinator" && $0.content.contains("[SWARM_COMPLETE]") }) {
                        self.completedSwarms.insert(swarmId)
                    }
                    self.reconcileUnstartedMembers(for: latest)

                    // 2. Anti-stall & dynamic parallelism monitor nudge when all agents are idle with pending work
                    let prefix = "\(swarmId):"
                    let anyBusy = self.memberTasks.keys.contains(where: { $0.hasPrefix(prefix) })
                        || self.pendingInbox.contains(where: { $0.key.hasPrefix(prefix) && !$0.value.isEmpty })
                    if anyBusy || self.completedSwarms.contains(swarmId) {
                        self.idleSinceBySwarm[swarmId] = nil
                        continue
                    }

                    let now = Date()
                    if self.idleSinceBySwarm[swarmId] == nil {
                        self.idleSinceBySwarm[swarmId] = now
                        continue
                    }
                    guard let idleStart = self.idleSinceBySwarm[swarmId],
                          now.timeIntervalSince(idleStart) >= 10.0 else {
                        continue
                    }

                    let liveNames = Set(latest.members.filter { $0.memberState != .killed }.map { $0.name })
                    let unfinishedGroups = latest.groups.filter { $0.status != "verified" && $0.status != "done" }
                    let unspawnedOwners = unfinishedGroups.compactMap { g -> String? in
                        let owner = g.owner.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                        guard !owner.isEmpty, owner != "coordinator", !liveNames.contains(owner) else { return nil }
                        return "\(g.id)→@\(owner)"
                    }
                    let coordOwnedPending = unfinishedGroups.filter { $0.owner == "coordinator" }.map { $0.id }
                    let unmerged = latest.members.filter {
                        $0.workspace_mode == "share" && !$0.merged && $0.memberState != .killed
                    }.map { $0.name }
                    let noWorkersYet = !latest.members.contains(where: { $0.name != "coordinator" })
                    let nudges = self.monitorNudgesBySwarm[swarmId] ?? 0

                    if (!unspawnedOwners.isEmpty || !unmerged.isEmpty || !unfinishedGroups.isEmpty || noWorkersYet),
                       nudges < 6,
                       let coord = latest.members.first(where: { $0.name == "coordinator" }) {
                        self.monitorNudgesBySwarm[swarmId] = nudges + 1
                        self.idleSinceBySwarm[swarmId] = nil
                        var lines: [String] = [
                            "[Monitor del Swarm] Todos los agentes están en reposo con trabajo pendiente.",
                            "- Capacidad paralela: \(latest.activeWorkerCount)/\(latest.max_workers) workers activos (\(latest.freeWorkerSlots) slots libres).",
                        ]
                        if !unspawnedOwners.isEmpty {
                            lines.append("- Grupos con owner SIN agente lanzado (debes abrirlos con `swarm_add`): \(unspawnedOwners.joined(separator: ", ")).")
                        }
                        if !coordOwnedPending.isEmpty && latest.freeWorkerSlots > 0 {
                            lines.append("- Grupos pendientes asignados a coordinator habiendo slots libres: \(coordOwnedPending.joined(separator: ", ")). Delega su implementación abriendo workers en paralelo con `swarm_add`.")
                        }
                        if !unmerged.isEmpty {
                            lines.append("- Worktrees pendientes de integrar (`swarm_merge_worker`): \(unmerged.joined(separator: ", ")).")
                        }
                        if !unfinishedGroups.isEmpty {
                            lines.append("- Grupos aún no verificados: \(unfinishedGroups.map { "\($0.id)[\($0.status)]" }.joined(separator: ", ")).")
                        }
                        lines.append("Actúa ahora: (1) integra worktrees listos con `swarm_merge_worker` y libera slots con `swarm_kill`; (2) abre inmediatamente con `swarm_add` los workers paralelos que falten para los grupos pendientes (archivos disjuntos en `workspace: share`) y termina tu turno al despacharlos; (3) si todo está integrado y verificado, marca los grupos en `verified` y publica el resumen final con `[SWARM_COMPLETE]`.")
                        self.startMemberTurn(swarm: latest, member: coord, turnPrompt: lines.joined(separator: "\n"))
                    }
                }
            }
        }
    }

    private func routeBoardMentions(swarm: SwarmSessionModel, post: SwarmBoardPost) {
        guard !post.mentions.isEmpty else { return }
        let targets: [SwarmMember]
        if post.mentions.contains("all") {
            targets = swarm.members.filter { $0.name != post.author && $0.memberState != .killed }
        } else {
            targets = swarm.members.filter {
                $0.name != post.author && $0.memberState != .killed && post.mentions.contains($0.name)
            }
        }
        let isOpenCode = (swarm.backend == "opencode")
        let postRule = isOpenCode
            ? "publica tu actualización con `tools.apexswarm_swarm.swarm_post(...)`"
            : "publica tu actualización con `mcp__apexswarm_swarm_swarm_post --to <destino_sin_arroba> --message \"...\"` (NUNCA empieces `--to` ni `--message` con `@`)"
        let unfinished = swarm.groups.filter { $0.status != "verified" && $0.status != "done" }
        let unmerged = swarm.members.filter { $0.workspace_mode == "share" && !$0.merged && $0.memberState != .killed }.map { $0.name }

        for target in targets {
            var msgForAgent = "[Tablón · de @\(post.author)]:\n\(post.content)\n\nResponde o actúa según tu rol y \(postRule)."
            if target.name == "coordinator" {
                var hints: [String] = [
                    "Estado paralelo actual: \(swarm.activeWorkerCount)/\(swarm.max_workers) workers activos (\(swarm.freeWorkerSlots) slots libres)."
                ]
                if !unmerged.isEmpty {
                    hints.append("Worktrees sin integrar: \(unmerged.joined(separator: ", ")).")
                }
                if !unfinished.isEmpty {
                    hints.append("Grupos pendientes: \(unfinished.map { "\($0.id)[\($0.status) · @\($0.owner)]" }.joined(separator: ", ")).")
                    if swarm.freeWorkerSlots > 0 {
                        hints.append("PARALELISMO DINÁMICO: si este reporte desbloquea módulos o fases siguientes, NO los programes solo — integra lo necesario, abre inmediatamente la siguiente ola de workers en paralelo con `swarm_add` (`workspace: share` sobre archivos disjuntos) y TERMINA tu turno para que corran en paralelo.")
                    }
                }
                msgForAgent += "\n\n[Contexto del Coordinador]\n" + hints.joined(separator: "\n")
            }
            let key = "\(swarm.id):\(target.name)"
            if memberTasks[key] != nil {
                pendingInbox[key, default: []].append(msgForAgent)
            } else {
                startMemberTurn(swarm: swarm, member: target, turnPrompt: msgForAgent)
            }
        }
    }

    private func startMemberTurn(swarm: SwarmSessionModel, member: SwarmMember, turnPrompt: String) {
        let key = "\(swarm.id):\(member.name)"
        startedMembers.insert(key)
        let backendKind: HarnessBackendKind = (swarm.backend == "opencode") ? .opencode : effectiveSwarmBackend()

        let task = Task { [weak self] in
            guard let self else { return }
            let t0 = Date()
            let postsBeforeTurn = self.activeSwarm?.posts.count ?? 0
            self.appendLog(member: member.name, kind: .system, title: "Turno iniciado (\(member.model) · \(backendKind.shortBadge))", body: String(turnPrompt.prefix(280)))
            await self.patchMemberRemote(swarmId: swarm.id, name: member.name, state: "working", activeTool: "Iniciando…", tokens: nil, wallSec: nil)

            final class TurnAccumulator: @unchecked Sendable {
                private let lock = NSLock()
                private var text: String = ""
                private var tokens: Int
                private var stopReason: String = "end_turn"
                init(initialTokens: Int) { self.tokens = initialTokens }
                func appendText(_ delta: String) {
                    lock.lock(); defer { lock.unlock() }
                    text += delta
                }
                func recordTokens(_ value: Int) {
                    lock.lock(); defer { lock.unlock() }
                    tokens = max(tokens, value)
                }
                func recordStopReason(_ reason: String) {
                    lock.lock(); defer { lock.unlock() }
                    stopReason = reason
                }
                func snapshot() -> (text: String, tokens: Int, stopReason: String) {
                    lock.lock(); defer { lock.unlock() }
                    return (text, tokens, stopReason)
                }
            }
            let accumulator = TurnAccumulator(initialTokens: member.tokens)
            var hadError = false

            do {
                let session: ACPHarnessSession
                if let existing = self.sessions[key], await existing.isRunning {
                    session = existing
                } else {
                    let wsURL = URL(fileURLWithPath: member.workspace_path, isDirectory: true)
                    var extraMCP: [HarnessMCPServerSpec] = []
                    if let swarmMCP = HarnessRuntimeLocator.buildSwarmMCPServerSpec(
                        repoRoot: self.repoRoot,
                        proxyBaseURL: self.proxyBaseURL,
                        swarmId: swarm.id,
                        memberName: member.name
                    ) {
                        extraMCP.append(swarmMCP)
                    }
                    let cfg = try HarnessRuntimeLocator.prepareLaunchConfiguration(
                        backend: backendKind,
                        repoRoot: self.repoRoot,
                        dataDir: self.dataDir,
                        workspaceURL: wsURL,
                        proxyBaseURL: self.proxyBaseURL,
                        modelId: member.model,
                        disableThinkingForTools: (member.model == "apex-swarm-fast"),
                        contextWindow: 262144,
                        maxOutputTokens: 32768,
                        extraMCPServers: extraMCP,
                        sessionTag: "swarm_\(swarm.id)_\(member.name)",
                        writeAgentsMD: (member.name == "coordinator"),
                        workspaceMode: (member.name == "coordinator") ? .swarmCoordinator : .swarmWorker
                    )
                    let created = ACPHarnessSession(configuration: cfg)
                    self.sessions[key] = created
                    session = created
                }

                // Resolve latest model in case switch_model changed it
                let liveModel = self.activeSwarm?.members.first(where: { $0.name == member.name })?.model ?? member.model

                try await session.runTurn(prompt: turnPrompt, images: [], modelId: liveModel) { [weak self] ev in
                    switch ev {
                    case .messageDelta(let d):
                        accumulator.appendText(d)
                    case .usage(let used, _):
                        accumulator.recordTokens(used)
                    case .completed(let stopR, let tot, _, _, _):
                        accumulator.recordStopReason(stopR)
                        if let tot { accumulator.recordTokens(tot) }
                    default:
                        break
                    }
                    Task { @MainActor [weak self] in
                        guard let self else { return }
                        switch ev {
                        case .sessionReady(_, let agName, let agVer):
                            self.appendLog(member: member.name, kind: .system, title: "Agente conectado", body: "\(agName) \(agVer)")
                        case .thoughtDelta(let d):
                            self.appendDeltaLog(member: member.name, kind: .thought, delta: d)
                        case .messageDelta(let d):
                            self.appendDeltaLog(member: member.name, kind: .message, delta: d)
                        case .toolCall(_, let tname, let ttitle, _, let status, let paths):
                            let shortPath = paths.first.map { URL(fileURLWithPath: $0).lastPathComponent } ?? ""
                            let summary = shortPath.isEmpty ? "\(tname): \(ttitle)" : "\(tname): \(ttitle) → \(shortPath)"
                            if status == "in_progress" || status == "pending" {
                                Task { await self.patchMemberRemote(swarmId: swarm.id, name: member.name, state: "working", activeTool: summary, tokens: nil, wallSec: nil) }
                            } else {
                                self.appendLog(member: member.name, kind: .tool, title: "\(status == "completed" ? "✓" : "✗") \(tname)", body: summary)
                                if status == "completed" {
                                    self.workspaceWatcher?.scanNow()
                                }
                            }
                        case .usage, .completed, .quotaStatus:
                            break
                        case .permissionResolved(let title, let decision, let reason):
                            self.appendLog(member: member.name, kind: .system, title: "Permiso ACP: \(decision)", body: "\(title) (\(reason))")
                        }
                    }
                }
            } catch {
                if !Task.isCancelled {
                    hadError = true
                    self.appendLog(member: member.name, kind: .error, title: "Error en turno", body: error.localizedDescription)
                }
            }

            let snap = accumulator.snapshot()
            let finalText = snap.text
            let finalTokens = snap.tokens
            let stopReason = snap.stopReason.lowercased()
            let elapsed = member.wall_sec + Date().timeIntervalSince(t0)
            self.memberTasks[key] = nil

            let currentState = self.activeSwarm?.members.first(where: { $0.name == member.name })?.memberState
            if currentState != .killed && !Task.isCancelled {
                let nextState = hadError ? "error" : "waiting"
                await self.patchMemberRemote(swarmId: swarm.id, name: member.name, state: nextState, activeTool: "", tokens: finalTokens, wallSec: elapsed)
                self.workspaceWatcher?.scanNow()

                let trimmedFinal = finalText.trimmingCharacters(in: .whitespacesAndNewlines)
                let newPosts = (self.activeSwarm?.posts.dropFirst(postsBeforeTurn) ?? [])
                let postedThisTurn = newPosts.contains(where: { $0.author == member.name })
                let hitRawDSMLOrLength = finalText.contains("<｜DSML｜") || stopReason == "length" || stopReason == "max_tokens"

                // Auto-recover workers whose write tool call truncated mid-DSML / hit max_tokens instead of posting broken XML
                if !hadError && member.name != "coordinator" && !postedThisTurn && hitRawDSMLOrLength {
                    let retries = self.truncationRetries[key] ?? 0
                    if retries < 2,
                       let latestSwarm = self.activeSwarm, latestSwarm.status == "running",
                       let latestMember = latestSwarm.members.first(where: { $0.name == member.name }),
                       latestMember.memberState != .killed {
                        self.truncationRetries[key] = retries + 1
                        self.appendLog(member: member.name, kind: .system, title: "Auto-recuperación de truncamiento (\(retries + 1)/2)", body: "El turno se truncó en salida larga; reintentando escritura modular en partes.")
                        let retryPrompt = "[Sistema · Recuperación automática] Tu respuesta anterior alcanzó el límite de tokens de salida y se truncó en medio de un tool call (`<｜DSML｜>` / `length`). NO intentes emitir un archivo gigante de una sola vez: escribe cada archivo de forma concisa o en 2–3 bloques con `write` + `bash` (`cat >>`), verifica sintaxis (`node --check` / `python3 -m py_compile`) y publica tu reporte en el tablón con `swarm_post` al terminar."
                        self.startMemberTurn(swarm: latestSwarm, member: latestMember, turnPrompt: retryPrompt)
                        return
                    }
                } else if !hadError && postedThisTurn {
                    self.truncationRetries[key] = 0
                }

                // Auto-post concise fallback summary if worker replied text but forgot to call swarm_post during THIS turn
                if !hadError && !trimmedFinal.isEmpty && member.name != "coordinator" && !postedThisTurn {
                    let cleanFallback = trimmedFinal.components(separatedBy: "<｜DSML｜").first?.trimmingCharacters(in: .whitespacesAndNewlines) ?? trimmedFinal
                    if !cleanFallback.isEmpty {
                        let parentTarget = member.added_by.isEmpty ? "coordinator" : member.added_by
                        await self.postBoardRemote(
                            swarmId: swarm.id,
                            author: member.name,
                            content: "@\(parentTarget) \(String(cleanFallback.prefix(900)))",
                            to: parentTarget
                        )
                    }
                }

                // Deliver any queued inbox messages immediately!
                if let queued = self.pendingInbox.removeValue(forKey: key), !queued.isEmpty,
                   let latestSwarm = self.activeSwarm, latestSwarm.status == "running",
                   let latestMember = latestSwarm.members.first(where: { $0.name == member.name }),
                   latestMember.memberState != .killed {
                    let combined = queued.joined(separator: "\n\n---\n\n")
                    self.startMemberTurn(swarm: latestSwarm, member: latestMember, turnPrompt: combined)
                }
            }
        }
        memberTasks[key] = task
    }

    // MARK: - Role Prompts (Antigravity Swarm Protocol)

    private func buildCoordinatorInitialPrompt(swarm: SwarmSessionModel) -> String {
        let isOpenCode = (swarm.backend == "opencode")
        let toolHint = isOpenCode
            ? "Invoca las herramientas MCP con tu herramienta `execute` usando `tools.apexswarm_swarm.swarm_title(...)`, `tools.apexswarm_swarm.swarm_update_group(...)`, `tools.apexswarm_swarm.swarm_add(...)`, `tools.apexswarm_swarm.swarm_post(...)`, `tools.apexswarm_swarm.swarm_status(...)`, `tools.apexswarm_swarm.swarm_merge_worker(...)`, `tools.apexswarm_swarm.swarm_kill(...)`, `tools.apexswarm_swarm.swarm_snapshot(...)`, y `tools.apexswarm.apex_visual_audit(...)`."
            : "En OMP v19.4, las herramientas MCP del Swarm se invocan como comandos CLI en `bash` (`mcp__apexswarm_swarm_swarm_title --title ... --goal ...`, `mcp__apexswarm_swarm_swarm_update_group --group-id ... --title ... --status ... --owner ...`, `mcp__apexswarm_swarm_swarm_add --name ... --role ... --workspace share --brief-file .swarm_briefs/<w>.md`, `mcp__apexswarm_swarm_swarm_post --to <nombre_sin_arroba> --message \"...\"`, `mcp__apexswarm_swarm_swarm_status`, `mcp__apexswarm_swarm_swarm_merge_worker --name ...`, `mcp__apexswarm_swarm_swarm_model --name ... --model ...`, `mcp__apexswarm_swarm_swarm_kill --name ...`, `mcp__apexswarm_swarm_swarm_snapshot --caption ... --path ...`) y de Studio (`mcp__apexswarm_apex_visual_audit`, `mcp__apexswarm_apex_verify_code`, `mcp__apexswarm_apex_generate_image`). **REGLA OMP CLI:** NUNCA empieces los argumentos `--to` o `--message` con `@` (OMP trata `@...` como lectura de archivo y falla con ENOENT); pasa nombres limpios (`--to builder-1 --message \"Avanza con...\"`) o `--message-file`."

        return """
        Eres el **COORDINADOR** de un Swarm multi-agente en `ApexSwarm` (estilo Antigravity).
        Tu workspace principal es: `\(swarm.workspace_path)` (capacidad paralela: hasta **\(swarm.max_workers) workers simultáneos**).
        \(toolHint)

        ## Objetivo del Usuario
        \(swarm.goal)

        ## Protocolo Obligatorio de Orquestación y Paralelismo Dinámico
        1. **Eres ORQUESTADOR, NO programador solitario:** tu misión es descomponer el problema, definir contratos de archivos disjuntos, abrir workers en paralelo con `swarm_add`, fusionar worktrees y coordinar QA. **PROHIBIDO** codificar tú solo módulos grandes o colapsar una app compleja en una única llamada monolítica a `apex_synthesize_artifact` cuando haya slots paralelos libres.
        2. **Inicia el Overview y recuerda que `swarm_update_group` NO abre agentes:** llama a `swarm_title` y crea 2–5 grupos con `swarm_update_group` asignando cada grupo a un worker real (NO dejes los grupos de implementación en `owner: coordinator`). Cada worker debe lanzarse explícitamente con `swarm_add`.
        3. **Paralelismo Multi-Ola Dinámico (EXPRIME LOS \(swarm.max_workers) SLOTS):**
           - **Ola 1:** lanza de inmediato los workers iniciales en paralelo (p. ej. si el objetivo pide análisis previo + arquitectura, lanza `researcher` y/o `architect`, o directamente varios builders en paralelo si los módulos ya son claros).
           - **Ola 2, 3… (apertura dinámica):** en cuanto termine una fase (p. ej. `@researcher` entrega su análisis) O en cuanto descubras subtareas/módulos independientes que puedan correr a la vez, **ABRE inmediatamente una nueva ola de workers en paralelo con `swarm_add`** (2–\(swarm.max_workers) workers simultáneos con `--workspace share` sobre archivos disjuntos). Al fusionar un worker terminado, libéralo con `swarm_kill` para reutilizar su slot.
           - **Cómo paralelizar apps HTML5 / Web grandes (p. ej. CRMs, dashboards, juegos):** NUNCA hagas que un único agente escriba un archivo monolítico de 100 KB. Divide la app en módulos disjuntos con un contrato compartido (`.swarm_briefs/CONTRACT.md`): p. ej. `ui-shell` (`index.html`, `styles.css`, `src/store.js`), `mod-core` (`src/mod-core.js`), `mod-domain` (`src/mod-domain.js`), `mod-analytics` (`src/mod-analytics.js`), y luego un `verifier` (`workspace: inherit`) que ejecute pruebas y `apex_visual_audit`.
           - **Modelos recomendados (CRÍTICO para velocidad y paralelismo):** usa **`--model apex-swarm-auto`** (por defecto) para los workers de código/UI/análisis y **`--model apex-swarm-fast`** para exploraciones rápidas. **NO pongas múltiples workers paralelos en `apex-swarm-max`** (cada tool call en `max` abre 6 carriles internos + juez SPCT y satura la concurrencia).
           - **Despacho rápido en lote:** no gastes turnos en `--help`; escribe `.swarm_briefs/CONTRACT.md` y los briefs en paralelo (o en 1–2 turnos) y lanza todos los `swarm_update_group` + `swarm_add` de la ola en el mismo turno usando `--brief-file .swarm_briefs/<worker>.md`.
        4. **TERMINA TU TURNO INMEDIATAMENTE al despachar cada ola de workers:** **PROHIBIDO** usar `sleep`, `wait`, hacer polling de `swarm_status`/worktrees o ponerte a programar el trabajo que delegaste. El tablón reactivo te despertará automáticamente en cuanto cada worker reporte.
        5. **Integra, verifica y cierra:** al despertar tras reportes, integra cada worktree con `swarm_merge_worker(name)`, libera workers terminados con `swarm_kill`, abre la siguiente ola de workers si quedan grupos pendientes, lanza `verifier` (o `apex_visual_audit` / `apex_verify_code`) sobre la integración real, marca todos los grupos en `verified`, registra hitos con `swarm_snapshot` y publica el resumen final en el tablón incluyendo `[SWARM_COMPLETE]`.
        """
    }

    private func buildWorkerInitialPrompt(swarm: SwarmSessionModel, member: SwarmMember) -> String {
        let isOpenCode = (swarm.backend == "opencode")
        let toolHint = isOpenCode
            ? "Usa `execute` con `tools.apexswarm_swarm.swarm_post(...)`, `tools.apexswarm_swarm.swarm_add(...)`, `tools.apexswarm_swarm.swarm_merge_worker(...)`, `tools.apexswarm_swarm.swarm_kill(...)`, `tools.apexswarm_swarm.swarm_update_group(...)`, `tools.apexswarm_swarm.swarm_status(...)`, `tools.apexswarm.apex_visual_audit(...)`, `tools.apexswarm.apex_verify_code(...)`."
            : "En OMP v19.4, las herramientas MCP se invocan como comandos CLI directos en `bash`: `mcp__apexswarm_swarm_swarm_post --to \(member.added_by) --message \"...\"` (NUNCA empieces `--to` ni `--message` con `@`, porque OMP interpreta `@...` como fichero), `mcp__apexswarm_swarm_swarm_add`, `mcp__apexswarm_swarm_swarm_merge_worker`, `mcp__apexswarm_swarm_swarm_kill`, `mcp__apexswarm_swarm_swarm_update_group`, `mcp__apexswarm_swarm_swarm_status`, `mcp__apexswarm_swarm_swarm_snapshot`, `mcp__apexswarm_apex_visual_audit`, `mcp__apexswarm_apex_verify_code`."
        let wsNote = member.workspace_mode == "share"
            ? "Trabajas en un **git worktree aislado** (`\(member.workspace_path)`, rama `\(member.branch)`). Edita y verifica SOLO los archivos de tu propiedad ahí; el coordinador integrará tu rama al workspace principal cuando reportes."
            : "Trabajas directamente sobre el workspace compartido (`\(member.workspace_path)`). Respeta estrictamente la propiedad de archivos de tu brief."

        return """
        Eres el agente **`@\(member.name)`** (rol: **\(member.role)**) dentro del Swarm *"\(swarm.title)"*.
        \(wsNote)
        \(toolHint)

        ## Tu Asignación (Brief de @\(member.added_by))
        \(member.brief)

        ## Reglas del Worker
        - **Empieza a construir en el Turno 1 (cero exploración innecesaria):** NO leas briefs de otros workers, NO inspecciones `.swarm_worktrees/` ni hagas polling de `swarm_status` (solo consulta `swarm_status` si quieres verificar `free_worker_slots` para abrir sub-agentes). Lee `.swarm_briefs/CONTRACT.md` si existe y escribe TUS archivos asignados inmediatamente.
        - **Paralelismo dinámico (sub-agentes/helpers):** si tu asignación se puede descomponer en subtareas grandes e independientes y hay slots libres (`free_worker_slots > 0` en `swarm_status`), puedes abrir helpers paralelos con `swarm_add` (`--workspace share` sobre archivos disjuntos o `--workspace inherit` para análisis/QA), terminar tu turno para recibir sus reportes, e integrarlos con `swarm_merge_worker` + `swarm_kill`.
        - Ejecuta trabajo real, completo, modular y verificado (archivos reales en tu workspace, nunca placeholders). Escribe **UN archivo por llamada `write`** (nunca intentes emitir varios archivos grandes en una misma respuesta para evitar truncamiento de tokens). NO llames a `apex_synthesize_artifact` salvo que tu brief lo pida explícitamente.
        - Si construyes o modificas `index.html`/apps/juegos, valida con `apex_visual_audit` (`apply_fix: true`) hasta obtener 0 errores.
        - Al completar tu parte (o si encuentras un bloqueo), publica un reporte conciso en el Tablón llamando a `swarm_post` con `to: "\(member.added_by)"` y `message: "Completado: ..."` (SIN `@` al inicio de `--to` ni de `--message` en OMP CLI; el servidor añade `@\(member.added_by)` automáticamente) indicando archivos creados/modificados y resultado de tus verificaciones. Luego termina tu turno inmediatamente.
        """
    }

    // MARK: - User Actions & REST Helpers

    func sendUserBoardMessage(_ text: String, to target: String = "coordinator") {
        guard let sid = activeSwarm?.id else { return }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        Task {
            await self.postBoardRemote(swarmId: sid, author: "user", content: trimmed, to: target)
        }
    }

    func addWorkerManual(name: String, role: String, model: String, workspaceMode: String, brief: String) {
        guard let sid = activeSwarm?.id else { return }
        let cleanName = name.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let cleanRole = role.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanBrief = brief.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanName.isEmpty, !cleanBrief.isEmpty else { return }
        lastError = nil
        Task {
            guard let url = URL(string: "\(self.proxyBaseURL)/v1/swarm/\(sid)/members") else { return }
            var req = URLRequest(url: url)
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = try? JSONSerialization.data(withJSONObject: [
                "name": cleanName,
                "role": cleanRole.isEmpty ? "Worker" : cleanRole,
                "model": model,
                "workspace_mode": workspaceMode,
                "brief": cleanBrief,
                "added_by": "coordinator",
                "n": 1,
            ])
            do {
                let (data, resp) = try await URLSession.shared.data(for: req)
                if let http = resp as? HTTPURLResponse, http.statusCode >= 400 {
                    let body = String(data: data, encoding: .utf8) ?? "HTTP \(http.statusCode)"
                    self.lastError = "Error abriendo agente @\(cleanName): \(body)"
                } else {
                    await self.selectSwarm(id: sid)
                }
            } catch {
                self.lastError = "Error abriendo agente @\(cleanName): \(error.localizedDescription)"
            }
        }
    }

    func switchMemberModel(name: String, model: String) {
        guard let sid = activeSwarm?.id else { return }
        Task {
            guard let url = URL(string: "\(self.proxyBaseURL)/v1/swarm/\(sid)/members/\(name)/model") else { return }
            var req = URLRequest(url: url)
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = try? JSONSerialization.data(withJSONObject: ["model": model, "reason": "Solicitado por usuario"])
            do {
                let (data, resp) = try await URLSession.shared.data(for: req)
                if let http = resp as? HTTPURLResponse, http.statusCode >= 400 {
                    let body = String(data: data, encoding: .utf8) ?? "HTTP \(http.statusCode)"
                    self.lastError = "Error cambiando modelo de @\(name): \(body)"
                }
            } catch {
                self.lastError = "Error cambiando modelo de @\(name): \(error.localizedDescription)"
            }
        }
    }

    func mergeWorker(name: String) {
        guard let sid = activeSwarm?.id else { return }
        Task {
            guard let url = URL(string: "\(self.proxyBaseURL)/v1/swarm/\(sid)/members/\(name)/merge") else { return }
            var req = URLRequest(url: url)
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = Data("{}".utf8)
            do {
                let (data, resp) = try await URLSession.shared.data(for: req)
                if let http = resp as? HTTPURLResponse, http.statusCode >= 400 {
                    let body = String(data: data, encoding: .utf8) ?? "HTTP \(http.statusCode)"
                    self.lastError = "Error integrando @\(name): \(body)"
                }
            } catch {
                self.lastError = "Error integrando @\(name): \(error.localizedDescription)"
            }
        }
    }

    func killWorker(name: String) {
        guard let sid = activeSwarm?.id else { return }
        Task {
            guard let url = URL(string: "\(self.proxyBaseURL)/v1/swarm/\(sid)/members/\(name)/kill") else { return }
            var req = URLRequest(url: url)
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = try? JSONSerialization.data(withJSONObject: ["caller": "user"])
            do {
                let (data, resp) = try await URLSession.shared.data(for: req)
                if let http = resp as? HTTPURLResponse, http.statusCode >= 400 {
                    let body = String(data: data, encoding: .utf8) ?? "HTTP \(http.statusCode)"
                    self.lastError = "Error terminando @\(name): \(body)"
                }
            } catch {
                self.lastError = "Error terminando @\(name): \(error.localizedDescription)"
            }
        }
    }

    func recordSnapshotFromPNG(data: Data, caption: String) {
        guard let swarm = activeSwarm else { return }
        let snapDir = URL(fileURLWithPath: swarm.workspace_path, isDirectory: true).appendingPathComponent(".swarm_snaps", isDirectory: true)
        try? FileManager.default.createDirectory(at: snapDir, withIntermediateDirectories: true)
        let tmpFile = snapDir.appendingPathComponent("snap_\(Int(Date().timeIntervalSince1970)).png")
        try? data.write(to: tmpFile)
        Task {
            guard let url = URL(string: "\(self.proxyBaseURL)/v1/swarm/\(swarm.id)/snapshots") else { return }
            var req = URLRequest(url: url)
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = try? JSONSerialization.data(withJSONObject: [
                "caption": caption,
                "author": "studio-preview",
                "image_path": tmpFile.path,
            ])
            _ = try? await URLSession.shared.data(for: req)
        }
    }

    func stopActiveSwarm() {
        guard let sid = activeSwarm?.id else { return }
        watchdogTask?.cancel()
        watchdogTask = nil
        terminateAllProcesses(for: sid)
        Task {
            guard let url = URL(string: "\(self.proxyBaseURL)/v1/swarm/\(sid)/stop") else { return }
            var req = URLRequest(url: url)
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = try? JSONSerialization.data(withJSONObject: ["status": "stopped"])
            do {
                let (data, resp) = try await URLSession.shared.data(for: req)
                if let http = resp as? HTTPURLResponse, http.statusCode >= 400 {
                    let body = String(data: data, encoding: .utf8) ?? "HTTP \(http.statusCode)"
                    self.lastError = "Error deteniendo swarm: \(body)"
                }
            } catch {
                self.lastError = "Error deteniendo swarm: \(error.localizedDescription)"
            }
        }
    }

    func stopAllSwarms() async {
        sseTask?.cancel()
        sseTask = nil
        watchdogTask?.cancel()
        watchdogTask = nil
        workspaceWatcher?.stop()
        workspaceWatcher = nil
        for (_, t) in memberTasks { t.cancel() }
        memberTasks.removeAll()
        let activeSessions = Array(sessions.values)
        sessions.removeAll()
        for sess in activeSessions {
            await sess.shutdown()
        }
    }

    private func terminateMemberProcess(swarmId: String, memberName: String) {
        let key = "\(swarmId):\(memberName)"
        memberTasks.removeValue(forKey: key)?.cancel()
        pendingInbox.removeValue(forKey: key)
        if let sess = sessions.removeValue(forKey: key) {
            Task { await sess.shutdown() }
        }
    }

    private func terminateAllProcesses(for swarmId: String) {
        let prefix = "\(swarmId):"
        for k in memberTasks.keys where k.hasPrefix(prefix) {
            memberTasks.removeValue(forKey: k)?.cancel()
            pendingInbox.removeValue(forKey: k)
        }
        for k in sessions.keys where k.hasPrefix(prefix) {
            if let sess = sessions.removeValue(forKey: k) {
                Task { await sess.shutdown() }
            }
        }
    }

    private func patchMemberRemote(
        swarmId: String,
        name: String,
        state: String?,
        activeTool: String?,
        tokens: Int?,
        wallSec: Double?
    ) async {
        guard let url = URL(string: "\(proxyBaseURL)/v1/swarm/\(swarmId)/members/\(name)") else { return }
        var body: [String: Any] = [:]
        if let state { body["state"] = state }
        if let activeTool { body["active_tool"] = activeTool }
        if let tokens { body["tokens"] = tokens }
        if let wallSec { body["wall_sec"] = wallSec }
        var req = URLRequest(url: url)
        req.httpMethod = "PATCH"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try? JSONSerialization.data(withJSONObject: body)
        _ = try? await URLSession.shared.data(for: req)
    }

    private func postBoardRemote(swarmId: String, author: String, content: String, to: String) async {
        guard let url = URL(string: "\(proxyBaseURL)/v1/swarm/\(swarmId)/posts") else { return }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try? JSONSerialization.data(withJSONObject: [
            "author": author,
            "content": content,
            "to": to,
            "kind": "message",
        ])
        _ = try? await URLSession.shared.data(for: req)
    }

    // MARK: - Live Preview Watcher & Inspector Logs

    private func attachWorkspaceWatcher(for swarm: SwarmSessionModel) {
        workspaceWatcher?.stop()
        let wsURL = URL(fileURLWithPath: swarm.workspace_path, isDirectory: true)
        let watcher = WorkspaceFileWatcher(workspaceURL: wsURL, seedExistingFiles: false) { [weak self] change in
            Task { @MainActor [weak self] in
                guard let self else { return }
                let rel = change.relativePath
                if rel.hasPrefix(".swarm_worktrees/") || rel.hasPrefix(".swarm_snaps/") || rel == "AGENTS.md" { return }
                let ext = change.fileExtension.lowercased()
                guard ext == "html" || ext == "htm" || ext == "svg" else { return }
                let code = change.content
                guard !code.isEmpty else { return }
                let kind: ArtifactKind = (ext == "svg") ? .svg : .html
                let nextVer = (self.previewArtifacts.last?.version ?? 0) + 1
                let art = ArtifactVersion(
                    version: nextVer,
                    title: change.fileURL.lastPathComponent,
                    kind: kind,
                    code: code,
                    sourcePrompt: swarm.goal,
                    harnessAction: "Swarm Live",
                    workspacePath: change.fileURL.path
                )
                self.previewArtifacts.append(art)
                self.activePreviewArtifact = art
            }
        }
        watcher.start()
        workspaceWatcher = watcher
        watcher.scanNow()
    }

    private func appendLog(member: String, kind: SwarmAgentLogEntry.Kind, title: String, body: String) {
        var list = agentLogs[member] ?? []
        list.append(SwarmAgentLogEntry(kind: kind, title: title, body: body))
        if list.count > 250 { list.removeFirst(list.count - 250) }
        agentLogs[member] = list
    }

    private func appendDeltaLog(member: String, kind: SwarmAgentLogEntry.Kind, delta: String) {
        guard !delta.isEmpty else { return }
        var list = agentLogs[member] ?? []
        if let lastIdx = list.indices.last, list[lastIdx].kind == kind {
            list[lastIdx].body += delta
        } else {
            list.append(SwarmAgentLogEntry(kind: kind, title: kind == .thought ? "Razonamiento" : "Respuesta", body: delta))
        }
        agentLogs[member] = list
    }
}

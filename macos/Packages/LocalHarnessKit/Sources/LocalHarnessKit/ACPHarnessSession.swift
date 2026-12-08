import Foundation

public actor ACPHarnessSession {
    private let config: HarnessLaunchConfiguration
    private var process: Process?
    private var stdinHandle: FileHandle?
    private var stdoutHandle: FileHandle?
    private var stderrHandle: FileHandle?
    private var stdoutContinuation: AsyncStream<Data>.Continuation?
    private var stderrContinuation: AsyncStream<String>.Continuation?
    private var stdoutConsumerTask: Task<Void, Never>?
    private var stderrConsumerTask: Task<Void, Never>?

    private var stdoutBuffer = Data()
    private var stderrTail = ""
    private var nextRpcId: Int = 1
    private var pendingRequests: [Int: CheckedContinuation<Data, Error>] = [:]

    private var acpSessionId: String?
    private var agentName: String = ""
    private var agentVersion: String = ""
    private var currentModelValue: String?
    private var activeEventHandler: (@Sendable (HarnessStreamEvent) -> Void)?
    private var toolMetaById: [String: (name: String, title: String, kind: String)] = [:]

    public init(configuration: HarnessLaunchConfiguration) {
        self.config = configuration
    }

    public var backend: HarnessBackendKind {
        config.backend
    }

    public var isRunning: Bool {
        process?.isRunning ?? false
    }

    public func ensureStarted() async throws -> (sessionId: String, agentName: String, agentVersion: String) {
        if let sid = acpSessionId, let proc = process, proc.isRunning {
            return (sid, agentName, agentVersion)
        }
        cleanupProcessHandles()

        let proc = Process()
        proc.executableURL = config.executableURL
        proc.arguments = config.arguments
        proc.environment = config.environment
        proc.currentDirectoryURL = config.workspaceURL

        let inPipe = Pipe()
        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardInput = inPipe
        proc.standardOutput = outPipe
        proc.standardError = errPipe

        let (outStream, outCont) = AsyncStream<Data>.makeStream()
        let (errStream, errCont) = AsyncStream<String>.makeStream()
        self.stdoutContinuation = outCont
        self.stderrContinuation = errCont

        self.stdoutConsumerTask = Task { [weak self] in
            for await chunk in outStream {
                guard let self else { break }
                await self.ingestStdout(chunk)
            }
        }
        self.stderrConsumerTask = Task { [weak self] in
            for await text in errStream {
                guard let self else { break }
                await self.ingestStderr(text)
            }
        }

        outPipe.fileHandleForReading.readabilityHandler = { fh in
            let chunk = fh.availableData
            if chunk.isEmpty {
                fh.readabilityHandler = nil
                outCont.finish()
                return
            }
            outCont.yield(chunk)
        }
        errPipe.fileHandleForReading.readabilityHandler = { fh in
            let chunk = fh.availableData
            if chunk.isEmpty {
                fh.readabilityHandler = nil
                errCont.finish()
                return
            }
            if let text = String(data: chunk, encoding: .utf8) {
                errCont.yield(text)
            }
        }
        proc.terminationHandler = { [weak self] terminated in
            guard let self else { return }
            let code = terminated.terminationStatus
            Task { await self.handleProcessTermination(exitCode: code) }
        }

        try proc.run()
        self.process = proc
        self.stdinHandle = inPipe.fileHandleForWriting
        self.stdoutHandle = outPipe.fileHandleForReading
        self.stderrHandle = errPipe.fileHandleForReading

        // 1. ACP initialize handshake
        let initParams: [String: Any] = [
            "protocolVersion": 1,
            "clientCapabilities": [
                "fs": ["readTextFile": false, "writeTextFile": false],
                "terminal": false,
            ],
            "clientInfo": [
                "name": "LocalHarnessKit",
                "version": "1.0.0",
            ],
        ]
        let initData = try await sendRequest(method: "initialize", params: initParams, timeoutSeconds: 60)
        if let initObj = try? JSONSerialization.jsonObject(with: initData) as? [String: Any],
           let res = initObj["result"] as? [String: Any],
           let info = res["agentInfo"] as? [String: Any] {
            self.agentName = (info["name"] as? String) ?? config.backend.shortBadge
            self.agentVersion = (info["version"] as? String) ?? ""
        } else {
            self.agentName = config.backend.shortBadge
        }

        // 2. ACP session/new with workspace cwd + attached MCP servers
        let newSessionParams: [String: Any] = [
            "cwd": config.workspaceURL.path,
            "mcpServers": config.mcpServers.map { $0.acpDictionary() },
        ]
        let sessData = try await sendRequest(method: "session/new", params: newSessionParams, timeoutSeconds: 60)
        guard let sessObj = try? JSONSerialization.jsonObject(with: sessData) as? [String: Any],
              let res = sessObj["result"] as? [String: Any],
              let sid = res["sessionId"] as? String, !sid.isEmpty else {
            throw HarnessError.invalidResponse("session/new no devolvió sessionId")
        }
        self.acpSessionId = sid
        if let opts = res["configOptions"] as? [[String: Any]],
           let modelOpt = opts.first(where: { ($0["id"] as? String) == "model" }),
           let cur = modelOpt["currentValue"] as? String {
            self.currentModelValue = cur
        }
        return (sid, agentName, agentVersion)
    }

    public func runTurn(
        prompt: String,
        images: [HarnessPromptImage] = [],
        modelId: String? = nil,
        onEvent: @Sendable @escaping (HarnessStreamEvent) -> Void
    ) async throws {
        let ready = try await ensureStarted()
        onEvent(.sessionReady(sessionId: ready.sessionId, agentName: ready.agentName, agentVersion: ready.agentVersion))

        if let modelId, !modelId.isEmpty {
            let targetModel = modelId.contains("/") ? modelId : "apex/\(modelId)"
            if currentModelValue != targetModel {
                let setParams: [String: Any] = [
                    "sessionId": ready.sessionId,
                    "configId": "model",
                    "value": targetModel,
                ]
                if (try? await sendRequest(method: "session/set_config_option", params: setParams, timeoutSeconds: 30)) != nil {
                    currentModelValue = targetModel
                }
            }
        }

        var promptBlocks: [[String: Any]] = []
        for img in images {
            promptBlocks.append([
                "type": "image",
                "mimeType": img.mimeType,
                "data": img.base64Data,
            ])
        }
        promptBlocks.append([
            "type": "text",
            "text": prompt,
        ])

        self.activeEventHandler = onEvent
        defer { self.activeEventHandler = nil }

        let promptParams: [String: Any] = [
            "sessionId": ready.sessionId,
            "prompt": promptBlocks,
        ]
        let respData = try await sendRequest(method: "session/prompt", params: promptParams, timeoutSeconds: 1800)
        var stopReason = "end_turn"
        var totTok: Int?
        var inTok: Int?
        var outTok: Int?
        var cachedTok: Int?
        if let obj = try? JSONSerialization.jsonObject(with: respData) as? [String: Any],
           let res = obj["result"] as? [String: Any] {
            stopReason = (res["stopReason"] as? String) ?? "end_turn"
            if let u = res["usage"] as? [String: Any] {
                totTok = u["totalTokens"] as? Int
                inTok = u["inputTokens"] as? Int
                outTok = u["outputTokens"] as? Int
                cachedTok = u["cachedReadTokens"] as? Int
            }
        }
        onEvent(.completed(
            stopReason: stopReason,
            totalTokens: totTok,
            inputTokens: inTok,
            outputTokens: outTok,
            cachedTokens: cachedTok
        ))
    }

    public func cancelTurn() {
        guard let sid = acpSessionId else { return }
        let notif: [String: Any] = [
            "jsonrpc": "2.0",
            "method": "session/cancel",
            "params": ["sessionId": sid],
        ]
        writeJSONLine(notif)
    }

    public func shutdown() {
        let err = HarnessError.processExited(0, "Sesión cerrada")
        failAllPending(with: err)
        cleanupProcessHandles()
    }

    // MARK: - Internal JSON-RPC Plumbing

    private func sendRequest(
        method: String,
        params: [String: Any],
        timeoutSeconds: TimeInterval = 60
    ) async throws -> Data {
        try Task.checkCancellation()
        let reqId = nextRpcId
        nextRpcId += 1
        let payload: [String: Any] = [
            "jsonrpc": "2.0",
            "id": reqId,
            "method": method,
            "params": params,
        ]

        let timeoutTask: Task<Void, Never>? = timeoutSeconds > 0 ? Task { [weak self] in
            let ns = UInt64(max(0.1, timeoutSeconds) * 1_000_000_000)
            try? await Task.sleep(nanoseconds: ns)
            guard !Task.isCancelled, let self else { return }
            await self.failPendingRequest(
                id: reqId,
                error: HarnessError.timedOut("\(method) excedió \(Int(timeoutSeconds))s")
            )
        } : nil
        defer { timeoutTask?.cancel() }

        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Data, Error>) in
                if Task.isCancelled {
                    cont.resume(throwing: CancellationError())
                    return
                }
                pendingRequests[reqId] = cont
                if !writeJSONLine(payload) {
                    if let removed = pendingRequests.removeValue(forKey: reqId) {
                        removed.resume(throwing: HarnessError.processExited(-1, stderrTail))
                    }
                }
            }
        } onCancel: {
            Task { [weak self] in
                guard let self else { return }
                if method == "session/prompt" {
                    await self.cancelTurn()
                }
                await self.failPendingRequest(id: reqId, error: CancellationError())
            }
        }
    }

    private func failPendingRequest(id: Int, error: Error) {
        if let cont = pendingRequests.removeValue(forKey: id) {
            cont.resume(throwing: error)
        }
    }

    @discardableResult
    private func writeJSONLine(_ object: [String: Any]) -> Bool {
        guard let fh = stdinHandle,
              let data = try? JSONSerialization.data(withJSONObject: object) else { return false }
        var line = data
        line.append(0x0A)
        do {
            try fh.write(contentsOf: line)
            return true
        } catch {
            return false
        }
    }

    private func ingestStderr(_ text: String) {
        stderrTail.append(text)
        if stderrTail.count > 4000 {
            stderrTail = String(stderrTail.suffix(2500))
        }
    }

    private func ingestStdout(_ chunk: Data) {
        stdoutBuffer.append(chunk)
        while let nlIndex = stdoutBuffer.firstIndex(of: 0x0A) {
            let lineData = stdoutBuffer.subdata(in: 0..<nlIndex)
            stdoutBuffer.removeSubrange(0...nlIndex)
            handleStdoutLine(lineData)
        }
    }

    private func handleStdoutLine(_ lineData: Data) {
        guard let rawStr = String(data: lineData, encoding: .utf8) else { return }
        let trimmed = rawStr.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("{"),
              let cleanData = trimmed.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: cleanData) as? [String: Any] else {
            return
        }

        let hasMethod = obj["method"] as? String
        let rawId = obj["id"]

        // 1. Server -> Client request (e.g. session/request_permission)
        if let method = hasMethod, rawId != nil {
            handleServerRequest(method: method, id: rawId!, params: (obj["params"] as? [String: Any]) ?? [:], rawObj: obj)
            return
        }

        // 2. Server -> Client notification (e.g. session/update)
        if let method = hasMethod {
            if method == "session/update",
               let params = obj["params"] as? [String: Any],
               let update = params["update"] as? [String: Any] {
                dispatchSessionUpdate(update)
            }
            return
        }

        // 3. Response to our Client -> Server request
        if let reqId = rawId as? Int, let cont = pendingRequests.removeValue(forKey: reqId) {
            if let errObj = obj["error"] as? [String: Any] {
                let code = (errObj["code"] as? Int) ?? -32000
                let msg = (errObj["message"] as? String) ?? "RPC error"
                cont.resume(throwing: HarnessError.rpcError(code, msg))
            } else {
                cont.resume(returning: cleanData)
            }
        }
    }

    private func handleServerRequest(method: String, id: Any, params: [String: Any], rawObj: [String: Any]) {
        if method == "session/request_permission" {
            let opts = (params["options"] as? [[String: Any]]) ?? []
            let preferred = opts.first(where: {
                let kind = ($0["kind"] as? String)?.lowercased() ?? ""
                let oid = ($0["optionId"] as? String)?.lowercased() ?? ""
                return kind.contains("allow_always") || oid.contains("allow_always")
            }) ?? opts.first(where: {
                let kind = ($0["kind"] as? String)?.lowercased() ?? ""
                let oid = ($0["optionId"] as? String)?.lowercased() ?? ""
                return kind.contains("allow") || oid.contains("allow")
            }) ?? opts.first
            let allowId = (preferred?["optionId"] as? String) ?? "allow"
            let reply: [String: Any] = [
                "jsonrpc": "2.0",
                "id": id,
                "result": [
                    "outcome": [
                        "outcome": "selected",
                        "optionId": allowId,
                    ],
                ],
            ]
            writeJSONLine(reply)
        } else {
            let reply: [String: Any] = [
                "jsonrpc": "2.0",
                "id": id,
                "error": ["code": -32601, "message": "Unsupported client method: \(method)"],
            ]
            writeJSONLine(reply)
        }
    }

    private func dispatchSessionUpdate(_ update: [String: Any]) {
        guard let handler = activeEventHandler,
              let kind = update["sessionUpdate"] as? String else { return }

        switch kind {
        case "agent_thought_chunk":
            if let content = update["content"] as? [String: Any],
               let text = content["text"] as? String, !text.isEmpty {
                handler(.thoughtDelta(text))
            }

        case "agent_message_chunk":
            if let content = update["content"] as? [String: Any],
               let text = content["text"] as? String, !text.isEmpty {
                handler(.messageDelta(text))
            }

        case "tool_call", "tool_call_update":
            let tcId = (update["toolCallId"] as? String) ?? UUID().uuidString
            let prev = toolMetaById[tcId]
            let name = (update["name"] as? String) ?? prev?.name ?? "tool"
            let title = (update["title"] as? String) ?? prev?.title ?? name
            let tcKind = (update["kind"] as? String) ?? prev?.kind ?? "execute"
            let status = (update["status"] as? String) ?? "in_progress"
            toolMetaById[tcId] = (name: name, title: title, kind: tcKind)

            var paths: [String] = []
            if let locs = update["locations"] as? [[String: Any]] {
                for loc in locs {
                    if let p = loc["path"] as? String, !p.isEmpty {
                        paths.append(p)
                    }
                }
            }
            if let rawOut = update["rawOutput"] as? [String: Any],
               let details = rawOut["details"] as? [String: Any],
               let resolved = details["resolvedPath"] as? String,
               !paths.contains(resolved) {
                paths.append(resolved)
            }
            handler(.toolCall(id: tcId, name: name, title: title, kind: tcKind, status: status, paths: paths))

        case "usage_update":
            if let used = update["used"] as? Int, let size = update["size"] as? Int {
                handler(.usage(usedTokens: used, contextWindow: size))
            }

        default:
            break
        }
    }

    private func handleProcessTermination(exitCode: Int32) {
        acpSessionId = nil
        failAllPending(with: HarnessError.processExited(exitCode, stderrTail))
        cleanupProcessHandles()
    }

    private func failAllPending(with error: Error) {
        let current = pendingRequests
        pendingRequests.removeAll()
        for (_, cont) in current {
            cont.resume(throwing: error)
        }
    }

    private func cleanupProcessHandles() {
        stdoutHandle?.readabilityHandler = nil
        stderrHandle?.readabilityHandler = nil
        stdoutContinuation?.finish()
        stderrContinuation?.finish()
        stdoutContinuation = nil
        stderrContinuation = nil
        stdoutConsumerTask?.cancel()
        stderrConsumerTask?.cancel()
        stdoutConsumerTask = nil
        stderrConsumerTask = nil
        try? stdinHandle?.close()
        if let proc = process, proc.isRunning {
            proc.terminate()
        }
        stdinHandle = nil
        stdoutHandle = nil
        stderrHandle = nil
        process = nil
        acpSessionId = nil
        stdoutBuffer.removeAll(keepingCapacity: false)
    }
}

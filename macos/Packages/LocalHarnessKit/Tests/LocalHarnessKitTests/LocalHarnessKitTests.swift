import Foundation
import XCTest
@testable import LocalHarnessKit

final class LocalHarnessKitTests: XCTestCase {
    private var repoRoot: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // LocalHarnessKitTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // LocalHarnessKit
            .deletingLastPathComponent() // Packages
            .deletingLastPathComponent() // macos
            .deletingLastPathComponent() // ApexSwarm
            .standardizedFileURL
    }

    private var scratchRoot: URL {
        repoRoot.appendingPathComponent(".tmp/swift_harness_tests_\(ProcessInfo.processInfo.processIdentifier)", isDirectory: true)
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: scratchRoot)
        super.tearDown()
    }

    func testStableHexHashIsDeterministic() {
        let h1 = HarnessRuntimeLocator.stableHexHash("/Users/demo/workspace/project-a")
        let h2 = HarnessRuntimeLocator.stableHexHash("/Users/demo/workspace/project-a")
        let h3 = HarnessRuntimeLocator.stableHexHash("/Users/demo/workspace/project-b")
        XCTAssertEqual(h1, h2)
        XCTAssertNotEqual(h1, h3)
        XCTAssertEqual(h1.count, 16)
        XCTAssertTrue(h1.allSatisfy { $0.isHexDigit })
    }

    func testRuntimeLocatorWithMockClientRuntimeAndMCP() throws {
        let dataDir = scratchRoot.appendingPathComponent("data", isDirectory: true)
        let mockBinDir = dataDir.appendingPathComponent("clients/bin", isDirectory: true)
        let wsDir = scratchRoot.appendingPathComponent("ws", isDirectory: true)
        try FileManager.default.createDirectory(at: mockBinDir, withIntermediateDirectories: true)

        for name in ["opencode", "omp"] {
            let bin = mockBinDir.appendingPathComponent(name)
            try "#!/bin/sh\nexit 0\n".write(to: bin, atomically: true, encoding: .utf8)
            try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: bin.path)
        }

        let ocBin = HarnessRuntimeLocator.locateBinary(for: .opencode, repoRoot: repoRoot, dataDir: dataDir)
        let ompBin = HarnessRuntimeLocator.locateBinary(for: .omp, repoRoot: repoRoot, dataDir: dataDir)
        XCTAssertNotNil(ocBin, "opencode binary should be discovered in mock clients/bin")
        XCTAssertNotNil(ompBin, "omp binary should be discovered in mock clients/bin")

        let cfg1 = try HarnessRuntimeLocator.prepareLaunchConfiguration(
            backend: .opencode,
            repoRoot: repoRoot,
            dataDir: dataDir,
            workspaceURL: wsDir,
            proxyBaseURL: "http://127.0.0.1:18940",
            modelId: "apex-swarm-auto"
        )
        let cfg2 = try HarnessRuntimeLocator.prepareLaunchConfiguration(
            backend: .opencode,
            repoRoot: repoRoot,
            dataDir: dataDir,
            workspaceURL: wsDir,
            proxyBaseURL: "http://127.0.0.1:18940",
            modelId: "apex-swarm-auto"
        )
        XCTAssertTrue(FileManager.default.fileExists(atPath: wsDir.appendingPathComponent(".git").path))
        XCTAssertEqual(cfg1.mcpServers.first?.name, "apexswarm")
        XCTAssertEqual(
            cfg1.environment["OPENCODE_CONFIG"],
            cfg2.environment["OPENCODE_CONFIG"],
            "OpenCode session config path must be deterministic across restarts"
        )
    }

    func testWorkspaceFileWatcherDetectsCreateSurgicalEditAndSubdirectoryChanges() throws {
        let wsDir = scratchRoot.appendingPathComponent("watcher_ws", isDirectory: true)
        let subDir = wsDir.appendingPathComponent("src", isDirectory: true)
        try FileManager.default.createDirectory(at: subDir, withIntermediateDirectories: true)

        let exp1 = expectation(description: "Initial HTML created")
        let exp2 = expectation(description: "Surgical HTML edit detected")
        let exp3 = expectation(description: "Subdirectory JS edit detected automatically")
        final class Box: @unchecked Sendable {
            let lock = NSLock()
            var items: [WorkspaceFileChange] = []
            func append(_ c: WorkspaceFileChange) -> Int {
                lock.lock()
                defer { lock.unlock() }
                items.append(c)
                return items.count
            }
            func snapshot() -> [WorkspaceFileChange] {
                lock.lock()
                defer { lock.unlock() }
                return items
            }
        }
        let box = Box()

        let watcher = WorkspaceFileWatcher(workspaceURL: wsDir) { change in
            let count = box.append(change)
            if count == 1 { exp1.fulfill() }
            if count == 2 { exp2.fulfill() }
            if change.relativePath == "src/app.js" && change.content.contains("sub-edit-v2") {
                exp3.fulfill()
            }
        }
        watcher.start()
        defer { watcher.stop() }

        let indexURL = wsDir.appendingPathComponent("index.html")
        try "<!DOCTYPE html><html><body><h1>v1</h1></body></html>".write(to: indexURL, atomically: true, encoding: .utf8)
        wait(for: [exp1], timeout: 3.0)

        try "<!DOCTYPE html><html><body><h1>v2-surgical</h1></body></html>".write(to: indexURL, atomically: true, encoding: .utf8)
        watcher.scanNow()
        wait(for: [exp2], timeout: 3.0)

        let subFile = subDir.appendingPathComponent("app.js")
        try "console.log('sub-edit-v2');".write(to: subFile, atomically: true, encoding: .utf8)
        wait(for: [exp3], timeout: 3.0)

        let captured = box.snapshot()
        XCTAssertGreaterThanOrEqual(captured.count, 3)
        XCTAssertTrue(captured.contains(where: { $0.relativePath == "index.html" && $0.content.contains("v2-surgical") }))
        XCTAssertTrue(captured.contains(where: { $0.relativePath == "src/app.js" && $0.content.contains("sub-edit-v2") }))
    }

    func testACPHarnessSessionOrderedChunkStreamingModelFallbackAndCancellation() async throws {
        let wsDir = scratchRoot.appendingPathComponent("mock_acp_ws", isDirectory: true)
        try FileManager.default.createDirectory(at: wsDir, withIntermediateDirectories: true)
        let mockScript = wsDir.appendingPathComponent("mock_acp.py")
        let pySource = """
        import json, sys, time

        def send_chunked(obj):
            raw = (json.dumps(obj) + "\\n").encode("utf-8")
            # Split JSON line across small chunks to verify ordered buffering
            for i in range(0, len(raw), 11):
                sys.stdout.buffer.write(raw[i:i+11])
                sys.stdout.buffer.flush()

        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            req = json.loads(line)
            method = req.get("method")
            rid = req.get("id")
            params = req.get("params") or {}
            if method == "initialize":
                send_chunked({"jsonrpc": "2.0", "id": rid, "result": {"agentInfo": {"name": "MockACP", "version": "1.0"}}})
            elif method == "session/new":
                send_chunked({"jsonrpc": "2.0", "id": rid, "result": {"sessionId": "mock-sess-1", "configOptions": [{"id": "model", "currentValue": "apex/apex-swarm-auto"}]}})
            elif method == "session/set_config_option":
                if params.get("value") == "apex/fail-model":
                    send_chunked({"jsonrpc": "2.0", "id": rid, "error": {"code": -32001, "message": "unsupported model"}})
                else:
                    send_chunked({"jsonrpc": "2.0", "id": rid, "result": {"ok": True}})
            elif method == "session/prompt":
                blocks = params.get("prompt") or []
                txt = blocks[-1].get("text", "") if blocks else ""
                if "STALL_FOREVER" in txt:
                    time.sleep(30)
                    continue
                for idx in range(20):
                    send_chunked({
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {"update": {"sessionUpdate": "agent_message_chunk", "content": {"text": f"{idx},"}}}
                    })
                send_chunked({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn", "usage": {"totalTokens": 42}}})
            elif method == "session/cancel":
                pass
        """
        try pySource.write(to: mockScript, atomically: true, encoding: .utf8)

        let cfg = HarnessLaunchConfiguration(
            backend: .omp,
            executableURL: URL(fileURLWithPath: "/usr/bin/python3"),
            arguments: ["-u", mockScript.path],
            environment: ProcessInfo.processInfo.environment,
            workspaceURL: wsDir,
            mcpServers: []
        )
        let session = ACPHarnessSession(configuration: cfg)

        final class Collector: @unchecked Sendable {
            let lock = NSLock()
            var text = ""
            func append(_ s: String) {
                lock.lock(); defer { lock.unlock() }
                text += s
            }
        }
        let collector = Collector()

        try await session.runTurn(prompt: "ORDERED_TEST", modelId: "fail-model") { ev in
            if case .messageDelta(let d) = ev {
                collector.append(d)
            }
        }
        let expected = (0..<20).map { "\($0)," }.joined()
        XCTAssertEqual(collector.text, expected, "Chunked ACP stdout events must arrive in exact FIFO order")

        // Verify Task cancellation unwinds a stalled prompt cleanly without hanging
        let cancelTask = Task {
            try await session.runTurn(prompt: "STALL_FOREVER", modelId: "apex-swarm-auto") { _ in }
        }
        try await Task.sleep(nanoseconds: 250_000_000)
        cancelTask.cancel()
        do {
            try await cancelTask.value
            XCTFail("Cancelled turn should throw CancellationError")
        } catch is CancellationError {
            // Expected
        } catch {
            // Also acceptable if process terminated during cancel
        }

        await session.shutdown()
    }

    func testACPHarnessSessionStartsBothOpenCodeAndOMP() async throws {
        let dataDir = scratchRoot.appendingPathComponent("acp_data", isDirectory: true)
        guard HarnessRuntimeLocator.locateBinary(for: .opencode, repoRoot: repoRoot, dataDir: dataDir) != nil,
              HarnessRuntimeLocator.locateBinary(for: .omp, repoRoot: repoRoot, dataDir: dataDir) != nil else {
            throw XCTSkip("External opencode/omp binaries not installed on this host")
        }
        for backend in [HarnessBackendKind.opencode, HarnessBackendKind.omp] {
            let wsDir = scratchRoot.appendingPathComponent("acp_ws_\(backend.rawValue)", isDirectory: true)
            let cfg = try HarnessRuntimeLocator.prepareLaunchConfiguration(
                backend: backend,
                repoRoot: repoRoot,
                dataDir: dataDir,
                workspaceURL: wsDir,
                proxyBaseURL: "http://127.0.0.1:18940"
            )
            let session = ACPHarnessSession(configuration: cfg)
            let started = try await session.ensureStarted()
            XCTAssertFalse(started.sessionId.isEmpty, "\(backend.rawValue) should return non-empty ACP sessionId")
            await session.shutdown()
        }
    }

    func testLiveMultiTurnSurgicalEditAndWatcher() async throws {
        let dataDir = scratchRoot.appendingPathComponent("live_data", isDirectory: true)
        guard HarnessRuntimeLocator.locateBinary(for: .omp, repoRoot: repoRoot, dataDir: dataDir) != nil else {
            throw XCTSkip("External omp binary not installed on this host")
        }
        guard let url = URL(string: "http://127.0.0.1:18940/health"),
              let (_, resp) = try? await URLSession.shared.data(from: url),
              (resp as? HTTPURLResponse)?.statusCode == 200 else {
            throw XCTSkip("ApexSwarm proxy on 18940 is offline")
        }

        let wsDir = scratchRoot.appendingPathComponent("live_ws", isDirectory: true)

        final class EventCollector: @unchecked Sendable {
            let lock = NSLock()
            var changes: [WorkspaceFileChange] = []
            var toolNames: [String] = []
            var replyText: String = ""
            func addChange(_ c: WorkspaceFileChange) {
                lock.lock(); defer { lock.unlock() }
                changes.append(c)
            }
            func addTool(_ name: String) {
                lock.lock(); defer { lock.unlock() }
                toolNames.append(name)
            }
            func addText(_ t: String) {
                lock.lock(); defer { lock.unlock() }
                replyText += t
            }
        }
        let collector = EventCollector()

        let cfg = try HarnessRuntimeLocator.prepareLaunchConfiguration(
            backend: .omp,
            repoRoot: repoRoot,
            dataDir: dataDir,
            workspaceURL: wsDir,
            proxyBaseURL: "http://127.0.0.1:18940",
            modelId: "apex-swarm-fast",
            disableThinkingForTools: true
        )
        let watcher = WorkspaceFileWatcher(workspaceURL: wsDir) { change in
            collector.addChange(change)
        }
        watcher.start()
        defer { watcher.stop() }

        let session = ACPHarnessSession(configuration: cfg)

        try await session.runTurn(
            prompt: "Usa tu herramienta write para crear exactamente el archivo index.html en este directorio con `<!DOCTYPE html><html><body><h1>TITULO_V1</h1></body></html>` y responde HECHO_1.",
            modelId: "apex-swarm-fast"
        ) { ev in
            switch ev {
            case .toolCall(_, let name, _, _, _, _): collector.addTool(name)
            case .messageDelta(let d): collector.addText(d)
            default: break
            }
        }
        watcher.scanNow()
        try await Task.sleep(nanoseconds: 300_000_000)

        let indexURL = wsDir.appendingPathComponent("index.html")
        XCTAssertTrue(FileManager.default.fileExists(atPath: indexURL.path), "Turn 1 must create index.html in workspace")
        let v1 = try String(contentsOf: indexURL, encoding: .utf8)
        XCTAssertTrue(v1.contains("TITULO_V1"))

        try await session.runTurn(
            prompt: "Usa tu herramienta edit quirúrgica sobre index.html para cambiar TITULO_V1 por TITULO_V2_QUIRURGICO sin reescribir el resto y responde HECHO_2.",
            modelId: "apex-swarm-fast"
        ) { ev in
            if case .toolCall(_, let name, _, _, _, _) = ev {
                collector.addTool(name)
            }
        }
        watcher.scanNow()
        try await Task.sleep(nanoseconds: 300_000_000)

        let v2 = try String(contentsOf: indexURL, encoding: .utf8)
        XCTAssertTrue(v2.contains("TITULO_V2_QUIRURGICO"), "Turn 2 must surgically edit index.html to TITULO_V2_QUIRURGICO")
        XCTAssertGreaterThanOrEqual(collector.changes.count, 2, "WorkspaceFileWatcher must emit both v1 and v2 updates")

        await session.shutdown()
    }

    func testACPPermissionPoliciesAndPathEscapeGuards() {
        let ws = scratchRoot.appendingPathComponent("perm_ws", isDirectory: true)

        // 1. readOnly allows safe workspace read, blocks write & bash
        let rRead = ACPHarnessSession.evaluatePermissionPolicy(
            policy: .readOnly, toolName: "read_file", toolKind: "read",
            commandOrPath: ws.appendingPathComponent("app.js").path, workspaceURL: ws
        )
        XCTAssertEqual(rRead.outcome, .allow(reason: "read_only_safe_read"))

        let rWrite = ACPHarnessSession.evaluatePermissionPolicy(
            policy: .readOnly, toolName: "write_file", toolKind: "write",
            commandOrPath: ws.appendingPathComponent("app.js").path, workspaceURL: ws
        )
        XCTAssertEqual(rWrite.outcome, .deny(reason: "blocked_by_read_only_policy"))

        // 2. workspaceSafe allows in-workspace write, asks on bash, flags traversal escape & destructive commands
        let wsWrite = ACPHarnessSession.evaluatePermissionPolicy(
            policy: .workspaceSafe, toolName: "edit_file", toolKind: "edit",
            commandOrPath: ws.appendingPathComponent("index.html").path, workspaceURL: ws
        )
        XCTAssertEqual(wsWrite.outcome, .allow(reason: "in_workspace_write"))
        XCTAssertFalse(wsWrite.isOutsideWorkspace)

        let wsEscape = ACPHarnessSession.evaluatePermissionPolicy(
            policy: .workspaceSafe, toolName: "write_file", toolKind: "write",
            commandOrPath: ws.appendingPathComponent("../../.ssh/authorized_keys").path, workspaceURL: ws
        )
        XCTAssertTrue(wsEscape.isOutsideWorkspace)
        if case .ask = wsEscape.outcome {} else { XCTFail("Path escape must require user approval") }

        let wsDestructive = ACPHarnessSession.evaluatePermissionPolicy(
            policy: .workspaceSafe, toolName: "bash", toolKind: "execute",
            commandOrPath: "rm -rf /tmp/foo && cat ~/.ssh/id_rsa", workspaceURL: ws,
            sessionAllowedKeys: ["execute:bash"]
        )
        XCTAssertTrue(wsDestructive.isDestructive)
        if case .ask = wsDestructive.outcome {} else { XCTFail("Destructive bash must NEVER bypass approval even with session allowlist") }

        // 3. askWriteAndBash prompts for in-workspace writes too
        let askWrite = ACPHarnessSession.evaluatePermissionPolicy(
            policy: .askWriteAndBash, toolName: "write_file", toolKind: "write",
            commandOrPath: ws.appendingPathComponent("index.html").path, workspaceURL: ws
        )
        if case .ask = askWrite.outcome {} else { XCTFail("askWriteAndBash must prompt on writes") }
    }

    func testACPMockAgentPermissionSheetSpeedAndQuotaV1361() async throws {
        // Spawn a lightweight Python mock ACP server over stdio to verify schema-v1.36.1 end-to-end
        let ws = scratchRoot.appendingPathComponent("mock_acp_ws", isDirectory: true)
        try FileManager.default.createDirectory(at: ws, withIntermediateDirectories: true)
        let mockScript = scratchRoot.appendingPathComponent("mock_acp_agent.py")
        let pyCode = """
import json, sys

def send(obj):
    print(json.dumps(obj), flush=True)

speed_seen = None
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    msg = json.loads(line)
    mid = msg.get("id")
    m = msg.get("method")
    if m == "initialize":
        send({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1, "agentInfo": {"name": "mock-acp", "version": "1.36.1"}}})
    elif m == "session/new":
        send({"jsonrpc": "2.0", "id": mid, "result": {
            "sessionId": "sess-1361",
            "configOptions": [
                {"id": "model", "currentValue": "apex/auto"},
                {"id": "speed", "category": "speed", "currentValue": "standard"},
            ]
        }})
    elif m == "session/set_config_option":
        if msg["params"].get("configId") == "speed":
            speed_seen = msg["params"].get("value")
        send({"jsonrpc": "2.0", "id": mid, "result": {"ok": True}})
    elif m == "session/prompt":
        # Push quota/status_update notification (schema-v1.36.1 #3069)
        send({"jsonrpc": "2.0", "method": "quota/status_update", "params": {"used": 18.5, "limit": 128.0, "unit": "GB_VRAM", "label": "M5-Max"}})
        # Request permission for a destructive bash command -> must NOT auto-allow!
        send({"jsonrpc": "2.0", "id": "perm-1", "method": "session/request_permission", "params": {
            "sessionId": "sess-1361",
            "toolCall": {"name": "bash", "kind": "execute", "title": "Delete keys", "rawInput": {"command": "rm -rf ~/.ssh"}},
            "options": [
                {"optionId": "allow_once", "name": "Allow once", "kind": "allow_once"},
                {"optionId": "reject_once", "name": "Reject once", "kind": "reject_once"}
            ]
        }})
        # Wait for permission reply from LocalHarnessKit
        rep = json.loads(sys.stdin.readline())
        outcome = rep.get("result", {}).get("outcome", {})
        send({"jsonrpc": "2.0", "method": "session/update", "params": {
            "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": f"speed={speed_seen}|perm={outcome.get('optionId')}"}}
        }})
        send({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}})
"""
        try pyCode.write(to: mockScript, atomically: true, encoding: .utf8)

        let cfg = HarnessLaunchConfiguration(
            backend: .opencode,
            executableURL: URL(fileURLWithPath: "/usr/bin/python3"),
            arguments: ["-u", mockScript.path],
            environment: ProcessInfo.processInfo.environment,
            workspaceURL: ws,
            mcpServers: []
        )

        final class Collector: @unchecked Sendable {
            let lock = NSLock()
            var askedRequests: [HarnessPermissionRequest] = []
            var quotas: [HarnessQuotaStatus] = []
            var text = ""
            func addReq(_ r: HarnessPermissionRequest) { lock.lock(); defer { lock.unlock() }; askedRequests.append(r) }
            func addQuota(_ q: HarnessQuotaStatus) { lock.lock(); defer { lock.unlock() }; quotas.append(q) }
            func addText(_ t: String) { lock.lock(); defer { lock.unlock() }; text += t }
        }
        let col = Collector()

        let session = ACPHarnessSession(
            configuration: cfg,
            permissionPolicy: .workspaceSafe,
            permissionHandler: { req in
                col.addReq(req)
                return .deny()
            }
        )

        try await session.runTurn(prompt: "test", speedMode: .fast) { ev in
            switch ev {
            case .quotaStatus(let q): col.addQuota(q)
            case .messageDelta(let t): col.addText(t)
            default: break
            }
        }
        await session.shutdown()

        XCTAssertEqual(col.askedRequests.count, 1, "Destructive bash must invoke permissionHandler")
        XCTAssertTrue(col.askedRequests[0].isDestructive)
        XCTAssertEqual(col.quotas.count, 1)
        XCTAssertEqual(col.quotas[0].label, "M5-Max")
        XCTAssertEqual(col.text, "speed=fast|perm=reject_once")
    }
}

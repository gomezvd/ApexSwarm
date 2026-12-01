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
        repoRoot.appendingPathComponent(".tmp/swift_harness_tests", isDirectory: true)
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: scratchRoot)
        super.tearDown()
    }

    func testRuntimeLocatorFindsBinariesAndBuildsMCP() throws {
        let dataDir = scratchRoot.appendingPathComponent("data", isDirectory: true)
        let wsDir = scratchRoot.appendingPathComponent("ws", isDirectory: true)

        let ocBin = HarnessRuntimeLocator.locateBinary(for: .opencode, repoRoot: repoRoot, dataDir: dataDir)
        let ompBin = HarnessRuntimeLocator.locateBinary(for: .omp, repoRoot: repoRoot, dataDir: dataDir)
        XCTAssertNotNil(ocBin, "opencode binary should be discovered in .runtime/ialocal-clients")
        XCTAssertNotNil(ompBin, "omp binary should be discovered in .runtime/ialocal-clients")

        let cfg = try HarnessRuntimeLocator.prepareLaunchConfiguration(
            backend: .opencode,
            repoRoot: repoRoot,
            dataDir: dataDir,
            workspaceURL: wsDir,
            proxyBaseURL: "http://127.0.0.1:18940",
            modelId: "apex-swarm-auto"
        )
        XCTAssertTrue(FileManager.default.fileExists(atPath: wsDir.appendingPathComponent(".git").path))
        XCTAssertEqual(cfg.mcpServers.first?.name, "apexswarm")
    }

    func testWorkspaceFileWatcherDetectsCreateAndSurgicalEdit() throws {
        let wsDir = scratchRoot.appendingPathComponent("watcher_ws", isDirectory: true)
        try FileManager.default.createDirectory(at: wsDir, withIntermediateDirectories: true)

        let exp1 = expectation(description: "Initial HTML created")
        let exp2 = expectation(description: "Surgical HTML edit detected")
        final class Box: @unchecked Sendable {
            let lock = NSLock()
            var items: [WorkspaceFileChange] = []
            func append(_ c: WorkspaceFileChange) -> Int {
                lock.lock()
                defer { lock.unlock() }
                items.append(c)
                return items.count
            }
        }
        let box = Box()

        let watcher = WorkspaceFileWatcher(workspaceURL: wsDir) { change in
            let count = box.append(change)
            if count == 1 { exp1.fulfill() }
            if count == 2 { exp2.fulfill() }
        }
        watcher.start()
        defer { watcher.stop() }

        let indexURL = wsDir.appendingPathComponent("index.html")
        try "<!DOCTYPE html><html><body><h1>v1</h1></body></html>".write(to: indexURL, atomically: true, encoding: .utf8)
        wait(for: [exp1], timeout: 3.0)

        try "<!DOCTYPE html><html><body><h1>v2-surgical</h1></body></html>".write(to: indexURL, atomically: true, encoding: .utf8)
        watcher.scanNow()
        wait(for: [exp2], timeout: 3.0)

        XCTAssertEqual(box.items.count, 2)
        XCTAssertEqual(box.items.last?.relativePath, "index.html")
        XCTAssertTrue(box.items.last?.content.contains("v2-surgical") ?? false)
    }

    func testACPHarnessSessionStartsBothOpenCodeAndOMP() async throws {
        let dataDir = scratchRoot.appendingPathComponent("acp_data", isDirectory: true)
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
        // Verify live ApexSwarm proxy is reachable on 18940; skip cleanly if offline
        guard let url = URL(string: "http://127.0.0.1:18940/health"),
              let (_, resp) = try? await URLSession.shared.data(from: url),
              (resp as? HTTPURLResponse)?.statusCode == 200 else {
            throw XCTSkip("ApexSwarm proxy on 18940 is offline")
        }

        let dataDir = scratchRoot.appendingPathComponent("live_data", isDirectory: true)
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

        // Turn 1: create index.html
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

        // Turn 2: surgical edit on existing index.html in the SAME warm ACP session!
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
}

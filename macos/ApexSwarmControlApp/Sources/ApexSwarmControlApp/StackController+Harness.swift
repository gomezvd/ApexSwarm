import AppKit
import Foundation
#if canImport(LocalHarnessKit)
import LocalHarnessKit
#endif

extension StackController {
    func sessionWorkspaceURL(for sessionId: UUID) -> URL {
        artifactsOutputDirURL
            .appendingPathComponent("workspaces", isDirectory: true)
            .appendingPathComponent(sessionId.uuidString, isDirectory: true)
    }

    func isHarnessBackendAvailable(_ backend: HarnessBackendKind) -> Bool {
        if backend == .directApex { return true }
        return HarnessRuntimeLocator.locateBinary(for: backend, repoRoot: repoRoot, dataDir: dataDir) != nil
    }

    var effectiveHarnessBackend: HarnessBackendKind {
        if selectedHarnessBackend == .directApex {
            return .directApex
        }
        if isHarnessBackendAvailable(selectedHarnessBackend) {
            return selectedHarnessBackend
        }
        if isHarnessBackendAvailable(.opencode) {
            return .opencode
        }
        if isHarnessBackendAvailable(.omp) {
            return .omp
        }
        return .directApex
    }

    var isApexMCPServerPresent: Bool {
        HarnessRuntimeLocator.buildApexMCPServerSpec(
            repoRoot: repoRoot,
            proxyBaseURL: proxyBaseURL,
            workspaceURL: sessionWorkspaceURL(for: currentSessionId)
        ) != nil
    }

    func openActiveSessionWorkspaceInFinder() {
        let ws = sessionWorkspaceURL(for: currentSessionId)
        try? FileManager.default.createDirectory(at: ws, withIntermediateDirectories: true)
        NSWorkspace.shared.open(ws)
    }

    func activateWorkspaceWatcher(for sessionId: UUID) {
        workspaceWatcher?.stop()
        let ws = sessionWorkspaceURL(for: sessionId)
        try? FileManager.default.createDirectory(at: ws, withIntermediateDirectories: true)
        let watcher = WorkspaceFileWatcher(workspaceURL: ws, seedExistingFiles: true) { [weak self] change in
            Task { @MainActor [weak self] in
                self?.handleWorkspaceFileChange(change, sessionId: sessionId)
            }
        }
        watcher.start()
        workspaceWatcher = watcher
    }

    func cleanupHarnessSession(for sessionId: UUID) {
        let prefix = sessionId.uuidString + ":"
        let matchingKeys = harnessSessions.keys.filter { $0.hasPrefix(prefix) }
        for key in matchingKeys {
            if let sess = harnessSessions.removeValue(forKey: key) {
                Task { await sess.shutdown() }
            }
        }
    }

    func shutdownAllHarnessSessions() async {
        workspaceWatcher?.stop()
        workspaceWatcher = nil
        let all = Array(harnessSessions.values)
        harnessSessions.removeAll()
        for sess in all {
            await sess.shutdown()
        }
    }

    func cancelActiveHarnessTurn() {
        guard let sid = generationSessionId else { return }
        let prefix = sid.uuidString + ":"
        for (key, sess) in harnessSessions where key.hasPrefix(prefix) {
            Task { await sess.cancelTurn() }
        }
    }

    // MARK: - Reactive Workspace -> LiveArtifactPane Sync

    func handleWorkspaceFileChange(_ change: WorkspaceFileChange, sessionId: UUID) {
        guard let sIdx = sessions.firstIndex(where: { $0.id == sessionId }) else { return }
        let wsURL = sessionWorkspaceURL(for: sessionId)
        let ext = change.fileExtension.lowercased()

        // Generated raster images (PNG/JPG/WEBP via apex_generate_image): attach directly to assistant message!
        if change.isImage, let rawData = change.binaryData, !rawData.isEmpty {
            let mime: String
            switch ext {
            case "jpg", "jpeg": mime = "image/jpeg"
            case "webp": mime = "image/webp"
            default: mime = "image/png"
            }
            let dataURL = "data:\(mime);base64,\(rawData.base64EncodedString())"
            if let targetMsgId = (generationSessionId == sessionId ? generationMessageId : nil)
                ?? sessions[sIdx].messages.last(where: { $0.role == "assistant" })?.id,
               let mIdx = sessions[sIdx].messages.firstIndex(where: { $0.id == targetMsgId }) {
                if !sessions[sIdx].messages[mIdx].imageDataURLs.contains(dataURL) {
                    sessions[sIdx].messages[mIdx].imageDataURLs.append(dataURL)
                    saveUpdatedSession(sessionId)
                }
            }
            // If index.html exists and references local images, refresh LiveArtifactPane with inlined data URLs
            let indexCandidate = wsURL.appendingPathComponent("index.html")
            if FileManager.default.fileExists(atPath: indexCandidate.path),
               let rawHTML = try? String(contentsOf: indexCandidate, encoding: .utf8),
               rawHTML.contains(change.relativePath) || rawHTML.contains(change.fileURL.lastPathComponent) {
                let bundled = Self.inlineWorkspaceAssetsIfNeeded(html: rawHTML, workspaceURL: wsURL)
                promoteWorkspaceArtifact(
                    kind: .html,
                    code: bundled,
                    fileURL: indexCandidate,
                    relativeName: "index.html",
                    sessionIndex: sIdx
                )
            }
            return
        }

        // If a companion CSS/JS file changed and index.html exists in workspace, re-inline index.html!
        if ext == "css" || ext == "js" || ext == "mjs" {
            let indexCandidate = wsURL.appendingPathComponent("index.html")
            if FileManager.default.fileExists(atPath: indexCandidate.path),
               let rawHTML = try? String(contentsOf: indexCandidate, encoding: .utf8) {
                let bundled = Self.inlineWorkspaceAssetsIfNeeded(html: rawHTML, workspaceURL: wsURL)
                promoteWorkspaceArtifact(
                    kind: .html,
                    code: bundled,
                    fileURL: indexCandidate,
                    relativeName: "index.html",
                    sessionIndex: sIdx
                )
                return
            }
            if ext == "css" { return }
        }

        let kind: ArtifactKind
        let finalCode: String
        switch ext {
        case "html", "htm":
            kind = .html
            finalCode = Self.inlineWorkspaceAssetsIfNeeded(html: change.content, workspaceURL: wsURL)
        case "svg":
            kind = .svg
            finalCode = change.content
        case "py":
            kind = .python
            finalCode = change.content
        case "js", "mjs":
            kind = .javascript
            finalCode = change.content
        case "json":
            if change.relativePath.hasPrefix(".") || change.relativePath == "package-lock.json" { return }
            kind = .json
            finalCode = change.content
        default:
            return
        }

        promoteWorkspaceArtifact(
            kind: kind,
            code: finalCode,
            fileURL: change.fileURL,
            relativeName: change.relativePath,
            sessionIndex: sIdx
        )
    }

    private func promoteWorkspaceArtifact(
        kind: ArtifactKind,
        code: String,
        fileURL: URL,
        relativeName: String,
        sessionIndex sIdx: Int
    ) {
        let sessionId = sessions[sIdx].id
        if let existing = sessions[sIdx].artifacts.last(where: { $0.workspacePath == fileURL.path }),
           existing.code == code {
            return
        }

        let nextVer = sessions[sIdx].artifacts.count + 1
        let userPrompt = sessions[sIdx].messages.last(where: { $0.role == "user" })?.content ?? relativeName
        let title = relativeName.isEmpty ? String(userPrompt.prefix(36)) : relativeName
        let art = ArtifactVersion(
            version: nextVer,
            title: title,
            kind: kind,
            code: code,
            sourcePrompt: userPrompt,
            harnessAction: "workspace_sync",
            harnessSummary: "Sincronizado en vivo desde \(relativeName) (\(effectiveHarnessBackend.shortBadge))",
            workspacePath: fileURL.path
        )
        sessions[sIdx].artifacts.append(art)

        if let targetMsgId = (generationSessionId == sessionId ? generationMessageId : nil)
            ?? sessions[sIdx].messages.last(where: { $0.role == "assistant" })?.id,
           let mIdx = sessions[sIdx].messages.firstIndex(where: { $0.id == targetMsgId }) {
            sessions[sIdx].messages[mIdx].artifactId = art.id
        }
        saveUpdatedSession(sessionId)

        if currentSessionId == sessionId {
            selectedArtifactId = art.id
            showStudioPane = true
            consoleEntries = []
            sandboxResult = nil
        }
    }

    static func inlineWorkspaceAssetsIfNeeded(html: String, workspaceURL: URL) -> String {
        var result = html
        if let linkRe = try? NSRegularExpression(
            pattern: #"<link\b[^>]*rel=["']stylesheet["'][^>]*href=["']([^"':]+)["'][^>]*/?>"#,
            options: [.caseInsensitive]
        ) {
            let ns = result as NSString
            let matches = linkRe.matches(in: result, range: NSRange(location: 0, length: ns.length))
            for m in matches.reversed() {
                let relHref = ns.substring(with: m.range(at: 1))
                guard !relHref.hasPrefix("//"), !relHref.hasPrefix("data:") else { continue }
                let cssURL = workspaceURL.appendingPathComponent(relHref).standardizedFileURL
                if cssURL.path.hasPrefix(workspaceURL.standardizedFileURL.path),
                   let css = try? String(contentsOf: cssURL, encoding: .utf8) {
                    result = (result as NSString).replacingCharacters(in: m.range, with: "<style>\n\(css)\n</style>")
                }
            }
        }
        if let scriptRe = try? NSRegularExpression(
            pattern: #"<script\b[^>]*src=["']([^"':]+)["'][^>]*>\s*</script>"#,
            options: [.caseInsensitive]
        ) {
            let ns = result as NSString
            let matches = scriptRe.matches(in: result, range: NSRange(location: 0, length: ns.length))
            for m in matches.reversed() {
                let relSrc = ns.substring(with: m.range(at: 1))
                guard !relSrc.hasPrefix("//"), !relSrc.hasPrefix("data:"), !relSrc.hasPrefix("blob:") else { continue }
                let jsURL = workspaceURL.appendingPathComponent(relSrc).standardizedFileURL
                if jsURL.path.hasPrefix(workspaceURL.standardizedFileURL.path),
                   let js = try? String(contentsOf: jsURL, encoding: .utf8) {
                    result = (result as NSString).replacingCharacters(in: m.range, with: "<script>\n\(js)\n</script>")
                }
            }
        }
        // Inline local <img src="asset.png"> as data URLs for ApexWebView strict CSP (img-src data: blob:)
        if let imgRe = try? NSRegularExpression(
            pattern: #"(<img\b[^>]*\bsrc=["'])([^"':]+\.(?:png|jpg|jpeg|webp))(["'])"#,
            options: [.caseInsensitive]
        ) {
            let ns = result as NSString
            let matches = imgRe.matches(in: result, range: NSRange(location: 0, length: ns.length))
            for m in matches.reversed() {
                let relImg = ns.substring(with: m.range(at: 2))
                guard !relImg.hasPrefix("//"), !relImg.hasPrefix("data:") else { continue }
                let imgURL = workspaceURL.appendingPathComponent(relImg).standardizedFileURL
                if imgURL.path.hasPrefix(workspaceURL.standardizedFileURL.path),
                   let raw = try? Data(contentsOf: imgURL), !raw.isEmpty {
                    let ext = imgURL.pathExtension.lowercased()
                    let mime = (ext == "jpg" || ext == "jpeg") ? "image/jpeg" : (ext == "webp" ? "image/webp" : "image/png")
                    let repl = "\(ns.substring(with: m.range(at: 1)))data:\(mime);base64,\(raw.base64EncodedString())\(ns.substring(with: m.range(at: 3)))"
                    result = (result as NSString).replacingCharacters(in: m.range, with: repl)
                }
            }
        }
        return result
    }

    private func ensureActiveArtifactOnWorkspaceDisk(sessionId: UUID, artifact: ArtifactVersion?) -> URL? {
        guard let art = artifact else { return nil }
        let wsURL = sessionWorkspaceURL(for: sessionId)
        try? FileManager.default.createDirectory(at: wsURL, withIntermediateDirectories: true)
        if let existingPath = art.workspacePath, FileManager.default.fileExists(atPath: existingPath) {
            return URL(fileURLWithPath: existingPath)
        }
        let defaultName: String
        switch art.kind {
        case .html: defaultName = "index.html"
        case .svg: defaultName = "scene.svg"
        case .python: defaultName = "main.py"
        case .javascript: defaultName = "app.js"
        case .json: defaultName = "data.json"
        case .code: defaultName = "snippet.txt"
        }
        let dst = wsURL.appendingPathComponent(defaultName)
        try? art.code.write(to: dst, atomically: true, encoding: .utf8)
        return dst
    }

    // MARK: - ACP Harness Execution (OpenCode v2 & OMP v18)

    func sendPromptViaHarness(
        backend: HarnessBackendKind,
        prompt: String,
        attachedImages: [String],
        sessionId: UUID,
        msgId: UUID,
        mode: ApexModelMode,
        activeArtifact: ArtifactVersion?,
        isResearchRequest: Bool
    ) {
        let wsURL = sessionWorkspaceURL(for: sessionId)
        let activeFileURL = ensureActiveArtifactOnWorkspaceDisk(sessionId: sessionId, artifact: activeArtifact)
        activateWorkspaceWatcher(for: sessionId)

        let liveErrors = consoleEntries
            .filter { $0.level == "error" }
            .suffix(12)
            .map { $0.message }

        // Keep user prompt pure so ApexSwarm's Jev Router & routing.py classify accurately!
        // Persistent studio & MCP instructions live in the workspace's AGENTS.md.
        var contextualizedPrompt = prompt
        if let fileURL = activeFileURL, !liveErrors.isEmpty {
            contextualizedPrompt = "\(prompt)\n\n[Archivo activo: \(fileURL.lastPathComponent) | Errores JS en vivo: \(liveErrors.joined(separator: " | "))]"
        } else if isResearchRequest {
            contextualizedPrompt = "/research \(prompt)"
        }

        let promptImages = attachedImages.compactMap { HarnessPromptImage.fromDataURL($0) }
        let sessionKey = "\(sessionId.uuidString):\(backend.rawValue)"

        chatTask = Task { [weak self] in
            guard let self else { return }
            let t0 = Date()
            var accContent = ""
            var accReasoning = ""
            var totalTok: Int? = nil
            var badge = "\(backend.shortBadge) · ACP"
            var stopReason: String? = nil

            do {
                let sessionActor: ACPHarnessSession
                if let cached = self.harnessSessions[sessionKey], await cached.isRunning {
                    sessionActor = cached
                } else {
                    let cfg = try HarnessRuntimeLocator.prepareLaunchConfiguration(
                        backend: backend,
                        repoRoot: self.repoRoot,
                        dataDir: self.dataDir,
                        workspaceURL: wsURL,
                        proxyBaseURL: self.proxyBaseURL,
                        modelId: mode.rawValue,
                        disableThinkingForTools: (mode == .fast)
                    )
                    let created = ACPHarnessSession(configuration: cfg)
                    self.harnessSessions[sessionKey] = created
                    sessionActor = created
                }

                try await sessionActor.runTurn(
                    prompt: contextualizedPrompt,
                    images: promptImages,
                    modelId: mode.rawValue
                ) { [weak self] event in
                    Task { @MainActor [weak self] in
                        guard let self, self.generationMessageId == msgId else { return }
                        let elapsed = Date().timeIntervalSince(t0)
                        switch event {
                        case .sessionReady(_, let agentName, let ver):
                            badge = ver.isEmpty ? "\(agentName) · ACP" : "\(agentName) \(ver)"
                            self.appendDeliberation(
                                sessionId: sessionId,
                                msgId: msgId,
                                step: DeliberationStep(timestamp: elapsed, label: "Harness \(badge) conectado (+ MCP apexswarm)", kind: "route")
                            )

                        case .thoughtDelta(let delta):
                            accReasoning += delta
                            self.updateAssistantMessage(
                                sessionId: sessionId, msgId: msgId, content: accContent, reasoning: accReasoning,
                                wallSec: elapsed, tokens: totalTok, badge: badge
                            )

                        case .messageDelta(let delta):
                            accContent += delta
                            self.updateAssistantMessage(
                                sessionId: sessionId, msgId: msgId, content: accContent, reasoning: accReasoning,
                                wallSec: elapsed, tokens: totalTok, badge: badge
                            )

                        case .toolCall(_, let name, let title, _, let status, let paths):
                            let shortPath = paths.first.map { URL(fileURLWithPath: $0).lastPathComponent }
                            let targetSuffix = shortPath.map { " → \($0)" } ?? ""
                            let label: String
                            if status == "completed" {
                                label = "✓ \(name): \(title)\(targetSuffix)"
                                self.workspaceWatcher?.scanNow()
                            } else if status == "failed" {
                                label = "✗ \(name): \(title)\(targetSuffix)"
                            } else {
                                label = "⚙︎ \(name): \(title)\(targetSuffix)"
                            }
                            self.appendDeliberation(
                                sessionId: sessionId,
                                msgId: msgId,
                                step: DeliberationStep(timestamp: elapsed, label: label, kind: "progress")
                            )

                        case .usage(let used, _):
                            totalTok = used

                        case .completed(let reason, let tot, _, _, let cached):
                            stopReason = reason
                            if let tot { totalTok = tot }
                            if let cached, cached > 0 {
                                badge = "\(backend.shortBadge) · KV \(cached / 1000)k"
                            }
                        }
                    }
                }

                try Task.checkCancellation()
                self.workspaceWatcher?.scanNow()
                try? await Task.sleep(nanoseconds: 250_000_000)

                let finalElapsed = Date().timeIntervalSince(t0)
                let (cleanedText, generatedImgs) = Self.extractInlineDataImages(from: accContent)
                self.updateAssistantMessage(
                    sessionId: sessionId,
                    msgId: msgId,
                    content: generatedImgs.isEmpty ? accContent : cleanedText,
                    reasoning: accReasoning,
                    wallSec: finalElapsed,
                    tokens: totalTok,
                    badge: badge,
                    finishReason: stopReason,
                    images: generatedImgs.isEmpty ? nil : generatedImgs
                )

                if let sIdx = self.sessions.firstIndex(where: { $0.id == sessionId }),
                   let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == msgId }),
                   self.sessions[sIdx].messages[mIdx].artifactId == nil,
                   let extracted = Self.extractArtifact(from: accContent, prompt: prompt) {
                    if let reg = self.registerArtifact(extracted, sessionId: sessionId, forMessage: msgId),
                       let aIdx = self.sessions[sIdx].artifacts.firstIndex(where: { $0.id == reg.id }) {
                        let dst = self.ensureActiveArtifactOnWorkspaceDisk(sessionId: sessionId, artifact: reg)
                        self.sessions[sIdx].artifacts[aIdx].workspacePath = dst?.path
                        self.saveUpdatedSession(sessionId)
                    }
                }
            } catch {
                if !Task.isCancelled {
                    self.updateAssistantMessage(
                        sessionId: sessionId,
                        msgId: msgId,
                        content: "Error en el harness \(backend.title): \(error.localizedDescription)\n\nVerifica que el motor ApexSwarm (`\(self.proxyBaseURL)`) esté activo.",
                        reasoning: accReasoning,
                        wallSec: Date().timeIntervalSince(t0),
                        tokens: totalTok,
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
        }
    }
}

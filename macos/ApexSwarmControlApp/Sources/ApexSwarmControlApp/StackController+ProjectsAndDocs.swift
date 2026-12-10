import AppKit
import Foundation
import PDFKit
import UniformTypeIdentifiers

extension StackController {

    // MARK: - First-Class Projects & Zero-Config Memory API

    var activeProject: ApexProject? {
        guard let pid = activeProjectId, !pid.isEmpty else { return nil }
        return projects.first(where: { $0.id == pid })
    }

    var filteredSessions: [ControlSession] {
        guard let pid = activeProjectId, !pid.isEmpty else { return sessions }
        return sessions.filter { $0.projectId == pid }
    }

    func localMemoryToken() -> String? {
        let tokenURL = dataDir
            .appendingPathComponent("runtime", isDirectory: true)
            .appendingPathComponent("memory.token")
        guard let raw = try? String(contentsOf: tokenURL, encoding: .utf8) else { return nil }
        let tok = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        return tok.isEmpty ? nil : tok
    }

    func makeMemoryAPIRequest(path: String, method: String = "GET", body: [String: Any]? = nil) -> URLRequest? {
        guard let token = localMemoryToken(),
              let url = URL(string: "\(proxyBaseURL)\(path)") else { return nil }
        var req = URLRequest(url: url)
        req.httpMethod = method
        req.timeoutInterval = 8.0
        req.setValue(token, forHTTPHeaderField: "X-Apex-Local-Token")
        if let body {
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = try? JSONSerialization.data(withJSONObject: body)
        }
        return req
    }

    func refreshProjects() {
        guard let req = makeMemoryAPIRequest(path: "/v1/projects", method: "GET") else { return }
        Task { [weak self] in
            guard let self else { return }
            do {
                let (data, resp) = try await URLSession.shared.data(for: req)
                guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else { return }
                struct ProjectsListResp: Decodable { let projects: [ApexProject] }
                let decoded = try JSONDecoder().decode(ProjectsListResp.self, from: data)
                self.projects = decoded.projects
                self.projectsError = nil
                if let aid = self.activeProjectId, !decoded.projects.contains(where: { $0.id == aid }) {
                    self.activeProjectId = nil
                }
                if let aid = self.activeProjectId {
                    self.loadProjectMemories(projectId: aid)
                }
            } catch {
                self.projectsError = error.localizedDescription
            }
        }
    }

    func selectProject(_ projectId: String?) {
        let clean = (projectId ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        activeProjectId = clean.isEmpty ? nil : clean
        if let pid = activeProjectId {
            loadProjectMemories(projectId: pid)
            if let existing = sessions.first(where: { $0.projectId == pid }) {
                currentSessionId = existing.id
            } else {
                newSession()
            }
        } else {
            activeProjectMemories = []
        }
    }

    func createProject(name: String, clientName: String, instructions: String, color: String = "#6366f1") {
        let payload: [String: Any] = [
            "name": name.trimmingCharacters(in: .whitespacesAndNewlines),
            "client_name": clientName.trimmingCharacters(in: .whitespacesAndNewlines),
            "instructions": instructions.trimmingCharacters(in: .whitespacesAndNewlines),
            "color": color,
        ]
        guard let req = makeMemoryAPIRequest(path: "/v1/projects", method: "POST", body: payload) else { return }
        Task { [weak self] in
            guard let self else { return }
            do {
                let (data, resp) = try await URLSession.shared.data(for: req)
                guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else { return }
                struct CreateResp: Decodable { let project: ApexProject }
                let decoded = try JSONDecoder().decode(CreateResp.self, from: data)
                self.projects.insert(decoded.project, at: 0)
                self.activeProjectId = decoded.project.id
                self.projectsError = nil
                self.loadProjectMemories(projectId: decoded.project.id)
            } catch {
                self.projectsError = error.localizedDescription
            }
        }
    }

    func updateProjectInstructions(projectId: String, instructions: String) {
        let payload: [String: Any] = ["instructions": instructions.trimmingCharacters(in: .whitespacesAndNewlines)]
        guard let req = makeMemoryAPIRequest(path: "/v1/projects/\(projectId)", method: "PATCH", body: payload) else { return }
        Task { [weak self] in
            guard let self else { return }
            do {
                let (data, resp) = try await URLSession.shared.data(for: req)
                guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else { return }
                struct PatchResp: Decodable { let project: ApexProject }
                let decoded = try JSONDecoder().decode(PatchResp.self, from: data)
                if let idx = self.projects.firstIndex(where: { $0.id == projectId }) {
                    self.projects[idx] = decoded.project
                }
                self.loadProjectMemories(projectId: projectId)
            } catch {
                self.projectsError = error.localizedDescription
            }
        }
    }

    func deleteProject(projectId: String) {
        guard let req = makeMemoryAPIRequest(
            path: "/v1/projects/\(projectId)",
            method: "DELETE",
            body: ["confirm_project_id": projectId]
        ) else { return }
        Task { [weak self] in
            guard let self else { return }
            do {
                let (_, resp) = try await URLSession.shared.data(for: req)
                guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else { return }
                self.projects.removeAll(where: { $0.id == projectId })
                if self.activeProjectId == projectId {
                    self.activeProjectId = nil
                    self.activeProjectMemories = []
                }
                self.sessions.removeAll(where: { $0.projectId == projectId })
                if self.sessions.isEmpty {
                    self.newSession()
                }
            } catch {
                self.projectsError = error.localizedDescription
            }
        }
    }

    func loadProjectMemories(projectId: String) {
        guard let req = makeMemoryAPIRequest(path: "/v1/projects/\(projectId)/memories", method: "GET") else { return }
        Task { [weak self] in
            guard let self else { return }
            do {
                let (data, resp) = try await URLSession.shared.data(for: req)
                guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else { return }
                struct MemResp: Decodable { let memories: [ProjectMemoryCard] }
                let decoded = try JSONDecoder().decode(MemResp.self, from: data)
                if self.activeProjectId == projectId || self.projects.contains(where: { $0.id == projectId }) {
                    self.activeProjectMemories = decoded.memories
                }
            } catch {}
        }
    }

    func addProjectMemoryNote(projectId: String, text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        guard let req = makeMemoryAPIRequest(
            path: "/v1/projects/\(projectId)/memories",
            method: "POST",
            body: ["text": trimmed]
        ) else { return }
        Task { [weak self] in
            guard let self else { return }
            do {
                let (_, resp) = try await URLSession.shared.data(for: req)
                guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else { return }
                self.loadProjectMemories(projectId: projectId)
            } catch {
                self.projectsError = error.localizedDescription
            }
        }
    }

    func forgetProjectMemory(projectId: String, itemId: String) {
        guard let req = makeMemoryAPIRequest(
            path: "/v1/projects/\(projectId)/memories/\(itemId)",
            method: "DELETE"
        ) else { return }
        Task { [weak self] in
            guard let self else { return }
            do {
                let (_, resp) = try await URLSession.shared.data(for: req)
                guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else { return }
                self.activeProjectMemories.removeAll(where: { $0.id == itemId })
                self.lastCapturedMemories.removeAll(where: { $0.id == itemId })
            } catch {}
        }
    }

    func undoCapturedMemory(_ item: CapturedMemoryToast) {
        if !item.projectId.isEmpty {
            forgetProjectMemory(projectId: item.projectId, itemId: item.id)
        } else {
            lastCapturedMemories.removeAll(where: { $0.id == item.id })
        }
    }

    func handleCapturedMemoryHeader(_ headerValue: String?) {
        guard let raw = headerValue, !raw.isEmpty,
              let data = Data(base64Encoded: raw) ?? raw.data(using: .utf8),
              let items = try? JSONDecoder().decode([CapturedMemoryToast].self, from: data),
              !items.isEmpty else { return }
        lastCapturedMemories = items
        if let pid = activeProjectId {
            loadProjectMemories(projectId: pid)
        }
    }

    // MARK: - Document Attachments (PDF, Word, Excel, PowerPoint, Code & Text)

    private static let imageFileExts: Set<String> = ["png", "jpg", "jpeg", "webp", "gif", "heic", "heif", "bmp", "tif", "tiff"]
    private static let backendOfficeExts: Set<String> = ["docx", "doc", "xlsx", "xlsm", "xls", "pptx", "ppt", "odt", "ods", "odp", "rtf", "epub", "ipynb"]
    private static let rejectedBinaryExts: Set<String> = [
        "exe", "dll", "so", "dylib", "bin", "dmg", "pkg", "iso", "img", "msi",
        "zip", "tar", "gz", "tgz", "bz2", "xz", "7z", "rar",
        "mp3", "wav", "flac", "aac", "ogg", "m4a", "mp4", "mov", "avi", "mkv", "webm",
        "sqlite", "db", "pyc", "class", "o", "wasm", "pdb",
    ]
    private static let codeExts: Set<String> = [
        "py", "js", "ts", "jsx", "tsx", "swift", "go", "rs", "java", "kt", "c", "cpp", "h", "cs",
        "rb", "php", "sh", "bash", "zsh", "ps1", "sql", "html", "css", "json", "yaml", "yml", "xml", "toml",
    ]

    static func classifyDocumentKind(ext: String) -> String {
        switch ext.lowercased() {
        case "pdf": return "pdf"
        case "docx", "doc", "odt", "rtf", "epub": return "word"
        case "xlsx", "xlsm", "xls", "ods", "csv", "tsv": return "spreadsheet"
        case "pptx", "ppt", "odp": return "presentation"
        case "md", "markdown", "rst", "tex": return "markdown"
        case let e where codeExts.contains(e): return "code"
        default: return "text"
        }
    }

    static func capExtractedText(_ text: String, maxChars: Int = 120_000) -> (String, Bool, String?) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.count > maxChars else { return (trimmed, false, nil) }
        let headLen = Int(Double(maxChars) * 0.85)
        let tailLen = maxChars - headLen
        let omitted = trimmed.count - maxChars
        let head = String(trimmed.prefix(headLen))
        let tail = String(trimmed.suffix(tailLen))
        let out = "\(head)\n\n[... \(omitted) caracteres intermedios omitidos ...]\n\n\(tail)"
        let warn = L("Documento extenso: recortado a \(maxChars) caracteres.", "Large document: truncated to \(maxChars) chars.")
        return (out, true, warn)
    }

    static func formatAttachedDocumentsBlock(
        _ docs: [ChatDocumentAttachment],
        perDocLimit: Int = 120_000,
        workspaceRelPaths: [UUID: String] = [:]
    ) -> String {
        guard !docs.isEmpty else { return "" }
        var blocks: [String] = []
        for doc in docs {
            let safeName = doc.filename.replacingOccurrences(of: "\"", with: "'")
            var attrs = ["name=\"\(safeName)\"", "type=\"\(doc.kind)\""]
            if doc.pageCount > 0 { attrs.append("pages=\"\(doc.pageCount)\"") }
            if doc.sheetCount > 0 { attrs.append("sheets=\"\(doc.sheetCount)\"") }
            if doc.slideCount > 0 { attrs.append("slides=\"\(doc.slideCount)\"") }
            if let rel = workspaceRelPaths[doc.id], !rel.isEmpty {
                attrs.append("workspace_path=\"\(rel)\"")
            }
            var body = doc.extractedText.trimmingCharacters(in: .whitespacesAndNewlines)
            if perDocLimit > 0 && body.count > perDocLimit {
                body = String(body.prefix(perDocLimit)) + "\n\n[... contenido recortado a \(perDocLimit) caracteres ...]"
            }
            if body.isEmpty, let warn = doc.warning, !warn.isEmpty {
                body = "[\(warn)]"
            }
            blocks.append("<attached_document \(attrs.joined(separator: " "))>\n\(body)\n</attached_document>")
        }
        return "<attached_documents>\n\(blocks.joined(separator: "\n\n"))\n</attached_documents>"
    }

    func pickAttachmentsFromPanel() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = true
        panel.prompt = L("Adjuntar", "Attach")
        panel.message = L(
            "Selecciona documentos (PDF, Word, Excel, PowerPoint, código, texto) o imágenes",
            "Select documents (PDF, Word, Excel, PowerPoint, code, text) or images"
        )
        if panel.runModal() == .OK {
            for url in panel.urls {
                addAttachment(from: url)
            }
        }
    }

    func addAttachment(from url: URL) {
        let ext = url.pathExtension.lowercased()
        if Self.imageFileExts.contains(ext) {
            addImage(from: url)
        } else {
            addDocument(from: url)
        }
    }

    func removePendingDocument(at index: Int) {
        guard pendingDocuments.indices.contains(index) else { return }
        pendingDocuments.remove(at: index)
    }

    func addDocument(from url: URL) {
        let filename = url.lastPathComponent
        let ext = url.pathExtension.lowercased()
        if pendingDocuments.count >= 8 {
            showToast(L("Máximo 8 documentos por mensaje", "Maximum 8 documents per message"))
            return
        }
        if Self.rejectedBinaryExts.contains(ext) {
            showToast(L("Formato binario no soportado (.\(ext)).", "Unsupported binary format (.\(ext))."))
            return
        }
        let attrs = try? FileManager.default.attributesOfItem(atPath: url.path)
        let fileSize = (attrs?[.size] as? Int) ?? 0
        if fileSize > 25 * 1024 * 1024 {
            showToast(L("El documento supera 25 MB: \(filename)", "Document exceeds 25 MB: \(filename)"))
            return
        }

        if ext == "pdf" {
            extractPDFDocumentLocally(url: url, filename: filename, fileSize: fileSize)
            return
        }
        if Self.backendOfficeExts.contains(ext) {
            extractDocumentViaBackend(url: url, filename: filename, ext: ext, fileSize: fileSize)
            return
        }

        guard let rawData = try? Data(contentsOf: url) else {
            showToast(L("No se pudo leer: \(filename)", "Could not read: \(filename)"))
            return
        }
        let text = String(data: rawData, encoding: .utf8) ?? String(data: rawData, encoding: .isoLatin1) ?? ""
        let (finalText, truncated, warn) = Self.capExtractedText(text)
        pendingDocuments.append(ChatDocumentAttachment(
            filename: filename,
            fileExtension: ext.isEmpty ? "txt" : ext,
            kind: Self.classifyDocumentKind(ext: ext),
            sizeBytes: fileSize,
            extractedText: finalText,
            charCount: finalText.count,
            truncated: truncated,
            warning: warn,
            sourcePath: url.path
        ))
        if let warn, !warn.isEmpty { showToast("\(filename): \(warn)") }
    }

    private func extractPDFDocumentLocally(url: URL, filename: String, fileSize: Int) {
        guard let pdf = PDFDocument(url: url) else {
            extractDocumentViaBackend(url: url, filename: filename, ext: "pdf", fileSize: fileSize)
            return
        }
        let pageCount = pdf.pageCount
        var parts: [String] = []
        for idx in 0..<pageCount {
            if let page = pdf.page(at: idx),
               let s = page.string?.trimmingCharacters(in: .whitespacesAndNewlines),
               !s.isEmpty {
                parts.append("--- Página \(idx + 1) ---\n\(s)")
            }
        }
        let fullText = parts.joined(separator: "\n\n")
        if fullText.isEmpty {
            let warn = L("PDF sin texto seleccionable (escaneado).", "PDF has no selectable text layer (scanned).")
            pendingDocuments.append(ChatDocumentAttachment(
                filename: filename,
                fileExtension: "pdf",
                kind: "pdf",
                sizeBytes: fileSize,
                extractedText: "",
                charCount: 0,
                pageCount: pageCount,
                truncated: false,
                warning: warn,
                sourcePath: url.path
            ))
            showToast("\(filename): \(warn)")
            return
        }
        let (finalText, truncated, warn) = Self.capExtractedText(fullText)
        pendingDocuments.append(ChatDocumentAttachment(
            filename: filename,
            fileExtension: "pdf",
            kind: "pdf",
            sizeBytes: fileSize,
            extractedText: finalText,
            charCount: finalText.count,
            pageCount: pageCount,
            truncated: truncated,
            warning: warn,
            sourcePath: url.path
        ))
        if let warn, !warn.isEmpty { showToast("\(filename): \(warn)") }
    }

    private func extractDocumentViaBackend(url: URL, filename: String, ext: String, fileSize: Int) {
        extractingDocumentsCount += 1
        let baseURL = proxyBaseURL
        Task { [weak self] in
            guard let self else { return }
            defer { self.extractingDocumentsCount = max(0, self.extractingDocumentsCount - 1) }
            guard let rawData = try? Data(contentsOf: url) else {
                self.showToast(L("No se pudo leer: \(filename)", "Could not read: \(filename)"))
                return
            }
            let b64 = rawData.base64EncodedString()
            if let endpoint = URL(string: "\(baseURL)/v1/documents/extract") {
                var req = URLRequest(url: endpoint)
                req.httpMethod = "POST"
                req.timeoutInterval = 30
                req.setValue("application/json", forHTTPHeaderField: "Content-Type")
                let bodyObj: [String: Any] = ["filename": filename, "mime_type": "", "data_base64": b64]
                req.httpBody = try? JSONSerialization.data(withJSONObject: bodyObj)
                if let (data, resp) = try? await URLSession.shared.data(for: req),
                   let http = resp as? HTTPURLResponse,
                   let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                    if http.statusCode == 200, (obj["ok"] as? Bool) == true {
                        let txt = (obj["text"] as? String) ?? ""
                        let warn = (obj["warning"] as? String).flatMap { $0.isEmpty ? nil : $0 }
                        let doc = ChatDocumentAttachment(
                            filename: (obj["filename"] as? String) ?? filename,
                            fileExtension: (obj["ext"] as? String) ?? ext,
                            kind: (obj["kind"] as? String) ?? Self.classifyDocumentKind(ext: ext),
                            sizeBytes: (obj["size_bytes"] as? Int) ?? fileSize,
                            extractedText: txt,
                            charCount: (obj["char_count"] as? Int) ?? txt.count,
                            pageCount: (obj["page_count"] as? Int) ?? 0,
                            sheetCount: (obj["sheet_count"] as? Int) ?? 0,
                            slideCount: (obj["slide_count"] as? Int) ?? 0,
                            truncated: (obj["truncated"] as? Bool) ?? false,
                            warning: warn,
                            sourcePath: url.path
                        )
                        self.pendingDocuments.append(doc)
                        if let warn { self.showToast("\(filename): \(warn)") }
                        return
                    } else if let err = obj["error"] as? String, !err.isEmpty {
                        self.showToast("\(filename): \(err)")
                        return
                    }
                }
            }

            if ["docx", "doc", "rtf", "odt"].contains(ext),
               let fallbackTxt = await Self.extractViaTextutil(url: url),
               !fallbackTxt.isEmpty {
                let (finalText, truncated, warn) = Self.capExtractedText(fallbackTxt)
                self.pendingDocuments.append(ChatDocumentAttachment(
                    filename: filename,
                    fileExtension: ext,
                    kind: Self.classifyDocumentKind(ext: ext),
                    sizeBytes: fileSize,
                    extractedText: finalText,
                    charCount: finalText.count,
                    truncated: truncated,
                    warning: warn,
                    sourcePath: url.path
                ))
                return
            }

            self.showToast(L(
                "No se pudo extraer \(filename). Inicia ApexSwarm para procesar Office (.\(ext)).",
                "Could not extract \(filename). Start ApexSwarm to parse Office files (.\(ext))."
            ))
        }
    }

    private static func extractViaTextutil(url: URL) async -> String? {
        await Task.detached(priority: .userInitiated) {
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: "/usr/bin/textutil")
            proc.arguments = ["-convert", "txt", "-stdout", url.path]
            let pipe = Pipe()
            proc.standardOutput = pipe
            proc.standardError = FileHandle.nullDevice
            do {
                try proc.run()
                let data = pipe.fileHandleForReading.readDataToEndOfFile()
                proc.waitUntilExit()
                guard proc.terminationStatus == 0 else { return nil }
                return String(data: data, encoding: .utf8)
            } catch {
                return nil
            }
        }.value
    }
}

import Foundation

public struct WorkspaceFileChange: Sendable, Equatable {
    public var fileURL: URL
    public var relativePath: String
    public var fileExtension: String
    public var content: String
    public var binaryData: Data?
    public var modifiedAt: Date

    public var isImage: Bool {
        WorkspaceFileWatcher.imageExtensions.contains(fileExtension.lowercased())
    }

    public init(
        fileURL: URL,
        relativePath: String,
        fileExtension: String,
        content: String,
        binaryData: Data? = nil,
        modifiedAt: Date
    ) {
        self.fileURL = fileURL
        self.relativePath = relativePath
        self.fileExtension = fileExtension
        self.content = content
        self.binaryData = binaryData
        self.modifiedAt = modifiedAt
    }
}

public final class WorkspaceFileWatcher: @unchecked Sendable {
    public static let imageExtensions: Set<String> = [
        "png", "jpg", "jpeg", "webp",
    ]
    public static let watchedExtensions: Set<String> = [
        "html", "htm", "svg", "py", "js", "mjs", "ts", "json", "css",
        "png", "jpg", "jpeg", "webp",
    ]

    private let workspaceURL: URL
    private let onChange: @Sendable (WorkspaceFileChange) -> Void
    private let queue = DispatchQueue(label: "ai.apexswarm.workspacewatcher", qos: .utility)

    private var dirFD: Int32 = -1
    private var source: DispatchSourceFileSystemObject?
    private var debounceWorkItem: DispatchWorkItem?
    private var knownDigests: [String: Int] = [:]

    public init(
        workspaceURL: URL,
        seedExistingFiles: Bool = true,
        onChange: @Sendable @escaping (WorkspaceFileChange) -> Void
    ) {
        self.workspaceURL = workspaceURL.standardizedFileURL
        self.onChange = onChange
        if seedExistingFiles {
            queue.sync {
                self.scanDirectory(emitChanges: false)
            }
        }
    }

    deinit {
        stop()
    }

    public func start() {
        queue.async { [weak self] in
            guard let self, self.source == nil else { return }
            try? FileManager.default.createDirectory(at: self.workspaceURL, withIntermediateDirectories: true)
            let fd = open(self.workspaceURL.path, O_EVTONLY)
            guard fd >= 0 else { return }
            self.dirFD = fd
            let src = DispatchSource.makeFileSystemObjectSource(
                fileDescriptor: fd,
                eventMask: [.write, .extend, .rename, .attrib],
                queue: self.queue
            )
            src.setEventHandler { [weak self] in
                self?.scheduleDebouncedScan()
            }
            src.setCancelHandler {
                close(fd)
            }
            self.source = src
            src.resume()
        }
    }

    public func stop() {
        queue.sync {
            debounceWorkItem?.cancel()
            debounceWorkItem = nil
            if let src = source {
                src.cancel()
                source = nil
                dirFD = -1
            }
        }
    }

    public func scanNow() {
        queue.async { [weak self] in
            self?.scanDirectory(emitChanges: true)
        }
    }

    private func scheduleDebouncedScan() {
        debounceWorkItem?.cancel()
        let item = DispatchWorkItem { [weak self] in
            self?.scanDirectory(emitChanges: true)
        }
        debounceWorkItem = item
        queue.asyncAfter(deadline: .now() + 0.20, execute: item)
    }

    private func scanDirectory(emitChanges: Bool) {
        let fm = FileManager.default
        guard let enumerator = fm.enumerator(
            at: workspaceURL,
            includingPropertiesForKeys: [.isRegularFileKey, .contentModificationDateKey, .fileSizeKey],
            options: [.skipsHiddenFiles, .skipsPackageDescendants]
        ) else { return }

        var candidates: [(URL, Date)] = []
        for case let fileURL as URL in enumerator {
            let ext = fileURL.pathExtension.lowercased()
            guard Self.watchedExtensions.contains(ext) else { continue }
            let maxBytes = Self.imageExtensions.contains(ext) ? 16_000_000 : 4_000_000
            guard let vals = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .contentModificationDateKey, .fileSizeKey]),
                  vals.isRegularFile == true,
                  let size = vals.fileSize, size > 0, size <= maxBytes else { continue }
            candidates.append((fileURL.standardizedFileURL, vals.contentModificationDate ?? Date()))
        }

        // Process oldest-to-newest so latest deliverable wins active focus
        candidates.sort { $0.1 < $1.1 }

        let prefix = workspaceURL.path.hasSuffix("/") ? workspaceURL.path : (workspaceURL.path + "/")
        for (url, mtime) in candidates {
            let ext = url.pathExtension.lowercased()
            let key = url.path
            if Self.imageExtensions.contains(ext) {
                guard let raw = try? Data(contentsOf: url), !raw.isEmpty else { continue }
                let digest = raw.count ^ (Int(mtime.timeIntervalSince1970 * 1000) & 0x7fffffff) ^ Int(raw.first ?? 0) ^ (Int(raw.last ?? 0) << 8)
                if knownDigests[key] == digest { continue }
                knownDigests[key] = digest
                if emitChanges {
                    let rel = key.hasPrefix(prefix) ? String(key.dropFirst(prefix.count)) : url.lastPathComponent
                    onChange(WorkspaceFileChange(
                        fileURL: url,
                        relativePath: rel,
                        fileExtension: ext,
                        content: "",
                        binaryData: raw,
                        modifiedAt: mtime
                    ))
                }
                continue
            }
            guard let text = try? String(contentsOf: url, encoding: .utf8),
                  !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { continue }
            let digest = text.hashValue
            if knownDigests[key] == digest {
                continue
            }
            knownDigests[key] = digest
            if emitChanges {
                let rel = key.hasPrefix(prefix) ? String(key.dropFirst(prefix.count)) : url.lastPathComponent
                let change = WorkspaceFileChange(
                    fileURL: url,
                    relativePath: rel,
                    fileExtension: ext,
                    content: text,
                    binaryData: nil,
                    modifiedAt: mtime
                )
                onChange(change)
            }
        }
    }
}

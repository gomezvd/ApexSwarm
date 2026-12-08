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
    private let queueKey = DispatchSpecificKey<UInt8>()
    private static let ignoredDirectories: Set<String> = [
        ".git", "node_modules", ".venv", "__pycache__", ".build", "dist",
    ]
    private static let maxWatchedSubdirectories = 64

    private var directorySources: [String: DispatchSourceFileSystemObject] = [:]
    private var periodicTimer: DispatchSourceTimer?
    private var isStarted: Bool = false
    private var debounceWorkItem: DispatchWorkItem?
    private var knownDigests: [String: Int] = [:]

    public init(
        workspaceURL: URL,
        seedExistingFiles: Bool = true,
        onChange: @Sendable @escaping (WorkspaceFileChange) -> Void
    ) {
        self.workspaceURL = workspaceURL.standardizedFileURL
        self.onChange = onChange
        self.queue.setSpecific(key: queueKey, value: 1)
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
            guard let self, !self.isStarted else { return }
            self.isStarted = true
            try? FileManager.default.createDirectory(at: self.workspaceURL, withIntermediateDirectories: true)
            self.syncDirectoryWatches()

            let timer = DispatchSource.makeTimerSource(queue: self.queue)
            timer.schedule(deadline: .now() + 1.0, repeating: 1.0, leeway: .milliseconds(250))
            timer.setEventHandler { [weak self] in
                self?.scanDirectory(emitChanges: true)
            }
            self.periodicTimer = timer
            timer.resume()
        }
    }

    public func stop() {
        if DispatchQueue.getSpecific(key: queueKey) != nil {
            stopOnQueue()
        } else {
            queue.sync {
                self.stopOnQueue()
            }
        }
    }

    private func stopOnQueue() {
        isStarted = false
        debounceWorkItem?.cancel()
        debounceWorkItem = nil
        periodicTimer?.cancel()
        periodicTimer = nil
        for (_, src) in directorySources {
            src.cancel()
        }
        directorySources.removeAll()
    }

    private func syncDirectoryWatches() {
        guard isStarted else { return }
        let fm = FileManager.default
        var desiredDirs: Set<String> = [workspaceURL.path]

        if let enumerator = fm.enumerator(
            at: workspaceURL,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles, .skipsPackageDescendants]
        ) {
            for case let url as URL in enumerator {
                guard let vals = try? url.resourceValues(forKeys: [.isDirectoryKey]),
                      vals.isDirectory == true else { continue }
                let name = url.lastPathComponent
                if Self.ignoredDirectories.contains(name) {
                    enumerator.skipDescendants()
                    continue
                }
                if desiredDirs.count < Self.maxWatchedSubdirectories {
                    desiredDirs.insert(url.standardizedFileURL.path)
                }
            }
        }

        for existingPath in Array(directorySources.keys) where !desiredDirs.contains(existingPath) {
            directorySources.removeValue(forKey: existingPath)?.cancel()
        }

        for dirPath in desiredDirs where directorySources[dirPath] == nil {
            let fd = open(dirPath, O_EVTONLY)
            guard fd >= 0 else { continue }
            let src = DispatchSource.makeFileSystemObjectSource(
                fileDescriptor: fd,
                eventMask: [.write, .extend, .rename, .attrib],
                queue: queue
            )
            src.setEventHandler { [weak self] in
                self?.scheduleDebouncedScan()
            }
            src.setCancelHandler {
                close(fd)
            }
            directorySources[dirPath] = src
            src.resume()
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
        if isStarted {
            syncDirectoryWatches()
        }
        let fm = FileManager.default
        guard let enumerator = fm.enumerator(
            at: workspaceURL,
            includingPropertiesForKeys: [.isDirectoryKey, .isRegularFileKey, .contentModificationDateKey, .fileSizeKey],
            options: [.skipsHiddenFiles, .skipsPackageDescendants]
        ) else { return }

        var candidates: [(URL, Date)] = []
        for case let fileURL as URL in enumerator {
            if let vals = try? fileURL.resourceValues(forKeys: [.isDirectoryKey]), vals.isDirectory == true {
                if Self.ignoredDirectories.contains(fileURL.lastPathComponent) {
                    enumerator.skipDescendants()
                }
                continue
            }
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

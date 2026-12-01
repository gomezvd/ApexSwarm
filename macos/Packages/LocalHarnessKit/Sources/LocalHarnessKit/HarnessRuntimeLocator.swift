import Foundation

public struct HarnessLaunchConfiguration: Sendable {
    public var backend: HarnessBackendKind
    public var executableURL: URL
    public var arguments: [String]
    public var environment: [String: String]
    public var workspaceURL: URL
    public var mcpServers: [HarnessMCPServerSpec]

    public init(
        backend: HarnessBackendKind,
        executableURL: URL,
        arguments: [String],
        environment: [String: String],
        workspaceURL: URL,
        mcpServers: [HarnessMCPServerSpec]
    ) {
        self.backend = backend
        self.executableURL = executableURL
        self.arguments = arguments
        self.environment = environment
        self.workspaceURL = workspaceURL
        self.mcpServers = mcpServers
    }
}

public enum HarnessRuntimeLocator {
    public static func clientRuntimeCandidates(repoRoot: URL, dataDir: URL) -> [URL] {
        var dirs: [URL] = []
        let env = ProcessInfo.processInfo.environment
        if let custom = env["NEXTLM_CLIENT_RUNTIME"], !custom.isEmpty {
            dirs.append(URL(fileURLWithPath: (custom as NSString).expandingTildeInPath, isDirectory: true))
        }
        dirs.append(repoRoot.appendingPathComponent(".runtime/ialocal-clients", isDirectory: true))
        dirs.append(repoRoot.deletingLastPathComponent().appendingPathComponent(".runtime/ialocal-clients", isDirectory: true))
        let home = FileManager.default.homeDirectoryForCurrentUser
        dirs.append(home.appendingPathComponent("next-lm_v1.0/.runtime/ialocal-clients", isDirectory: true))
        dirs.append(home.appendingPathComponent("Documents/next-lm_v1.0/.runtime/ialocal-clients", isDirectory: true))
        dirs.append(dataDir.appendingPathComponent("clients", isDirectory: true))
        return dirs
    }

    public static func locateBinary(
        for backend: HarnessBackendKind,
        repoRoot: URL,
        dataDir: URL
    ) -> URL? {
        guard backend != .directApex else { return nil }
        let fm = FileManager.default
        let env = ProcessInfo.processInfo.environment
        let overrideKey = (backend == .opencode) ? "NEXTLM_OPENCODE_BIN" : "NEXTLM_OMP_BIN"
        if let ov = env[overrideKey], !ov.isEmpty, fm.isExecutableFile(atPath: ov) {
            return URL(fileURLWithPath: ov)
        }

        let name = (backend == .opencode) ? "opencode" : "omp"
        var candidates: [URL] = []
        for rt in clientRuntimeCandidates(repoRoot: repoRoot, dataDir: dataDir) {
            if backend == .opencode {
                candidates.append(rt.appendingPathComponent("opencode2/bin/opencode"))
            }
            candidates.append(rt.appendingPathComponent("bin/\(name)"))
        }
        let home = fm.homeDirectoryForCurrentUser
        candidates.append(home.appendingPathComponent(".opencode/bin/\(name)"))
        candidates.append(home.appendingPathComponent(".local/bin/\(name)"))
        candidates.append(URL(fileURLWithPath: "/opt/homebrew/bin/\(name)"))
        candidates.append(URL(fileURLWithPath: "/usr/local/bin/\(name)"))

        if let pathEnv = env["PATH"] {
            for dir in pathEnv.split(separator: ":") {
                candidates.append(URL(fileURLWithPath: String(dir)).appendingPathComponent(name))
            }
        }

        for url in candidates where fm.isExecutableFile(atPath: url.path) {
            return url
        }
        return nil
    }

    public static func locatePython(repoRoot: URL) -> URL {
        let fm = FileManager.default
        let candidates: [URL] = [
            repoRoot.appendingPathComponent(".venv/bin/python"),
            repoRoot.deletingLastPathComponent().appendingPathComponent(".venv/bin/python"),
            fm.homeDirectoryForCurrentUser.appendingPathComponent("next-lm_v1.0/.venv/bin/python"),
            fm.homeDirectoryForCurrentUser.appendingPathComponent("Documents/next-lm_v1.0/.venv/bin/python"),
            URL(fileURLWithPath: "/opt/homebrew/bin/python3"),
            URL(fileURLWithPath: "/usr/local/bin/python3"),
            URL(fileURLWithPath: "/usr/bin/python3"),
        ]
        for c in candidates where fm.isExecutableFile(atPath: c.path) {
            return c
        }
        return URL(fileURLWithPath: "/usr/bin/python3")
    }

    public static func ensureIsolatedGitWorkspace(at workspaceURL: URL, backend: HarnessBackendKind = .omp) throws {
        let fm = FileManager.default
        try fm.createDirectory(at: workspaceURL, withIntermediateDirectories: true)
        let gitDir = workspaceURL.appendingPathComponent(".git")
        if !fm.fileExists(atPath: gitDir.path) {
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: "/usr/bin/git")
            proc.arguments = ["init", "-q"]
            proc.currentDirectoryURL = workspaceURL
            proc.standardOutput = Pipe()
            proc.standardError = Pipe()
            try? proc.run()
            proc.waitUntilExit()
        }
        let agentsMD = workspaceURL.appendingPathComponent("AGENTS.md")
        let mcpInvokeHint: String
        if backend == .opencode {
            mcpInvokeHint = """
            - To invoke ApexSwarm MCP tools in OpenCode v2, use your `execute` tool with JS code:
              `return await tools.apexswarm.apex_synthesize_artifact({ prompt: "...", output_path: "index.html", kind: "html" });`
              `return await tools.apexswarm.apex_visual_audit({ file_path: "index.html", prompt: "..." });`
              `return await tools.apexswarm.apex_verify_code({ file_path: "main.py" });`
              `return await tools.apexswarm.apex_generate_image({ prompt: "...", output_path: "asset.png" });`
              NEVER call `apexswarm.*` directly as a top-level tool name.
            """
        } else {
            mcpInvokeHint = """
            - You have direct MCP tools: `apex_synthesize_artifact`, `apex_visual_audit`, `apex_verify_code`, `apex_generate_image`.
            """
        }
        let instructions = """
        # ApexSwarm Live Studio Workspace Rules
        - This directory is an isolated project workspace synced live to the Studio Preview pane.
        - Pure questions or explanations: answer concisely WITHOUT creating files or calling tools.
        - Creating a BRAND-NEW interactive HTML5/WebGL/3D/Canvas web app, game, or rich SVG:
          call `apex_synthesize_artifact` (which runs ApexSwarm's multi-lane visual tournament and saves directly to `index.html` or `scene.svg`).
        - Generating an IMAGE, photo, illustration, logo, icon, texture, or game sprite:
          ALWAYS call `apex_generate_image` (local MFLUX / Z-Image-Turbo diffusion engine) and save it as `<name>.png` in this workspace — NEVER say you cannot generate images and NEVER substitute a crude SVG when a raster image is requested. Images saved in this workspace appear automatically in the chat UI.
        - Modifying an EXISTING file in this workspace: NEVER regenerate the full file and NEVER call `apex_synthesize_artifact`; use surgical `edit` patches only.
        - Python/JS scripts: save inside this directory (never `/tmp`) and verify execution before finishing.
        \(mcpInvokeHint)
        """
        try? instructions.write(to: agentsMD, atomically: true, encoding: .utf8)
    }

    public static func buildApexMCPServerSpec(
        repoRoot: URL,
        proxyBaseURL: String,
        workspaceURL: URL
    ) -> HarnessMCPServerSpec? {
        let fm = FileManager.default
        let home = fm.homeDirectoryForCurrentUser
        var searchRoots: [URL] = [
            repoRoot,
            repoRoot.appendingPathComponent("engine", isDirectory: true),
            home.appendingPathComponent("next-lm_v1.0/ApexSwarm", isDirectory: true),
            home.appendingPathComponent("next-lm_v1.0", isDirectory: true),
            home.appendingPathComponent("Documents/next-lm_v1.0/ApexSwarm", isDirectory: true),
            home.appendingPathComponent("Documents/next-lm_v1.0", isDirectory: true),
        ]
        if let envDir = ProcessInfo.processInfo.environment["APEXSWARM_ENGINE_DIR"], !envDir.isEmpty {
            searchRoots.insert(URL(fileURLWithPath: envDir, isDirectory: true), at: 0)
        }
        guard let pyRoot = searchRoots.first(where: {
            fm.fileExists(atPath: $0.appendingPathComponent("inkling_lab/mcp_server.py").path)
        }) else {
            return nil
        }
        let py = locatePython(repoRoot: repoRoot)
        return HarnessMCPServerSpec(
            name: "apexswarm",
            command: py.path,
            args: ["-m", "inkling_lab.mcp_server"],
            env: [
                "PYTHONPATH": pyRoot.path,
                "APEX_PROXY_URL": proxyBaseURL,
                "APEX_WORKSPACE_DIR": workspaceURL.path,
                "OPENAI_API_KEY": "local-apex-swarm",
            ]
        )
    }

    public static func prepareLaunchConfiguration(
        backend: HarnessBackendKind,
        repoRoot: URL,
        dataDir: URL,
        workspaceURL: URL,
        proxyBaseURL: String,
        modelId: String = "apex-swarm-auto",
        disableThinkingForTools: Bool = true
    ) throws -> HarnessLaunchConfiguration {
        guard let bin = locateBinary(for: backend, repoRoot: repoRoot, dataDir: dataDir) else {
            throw HarnessError.binaryNotFound(backend)
        }
        try ensureIsolatedGitWorkspace(at: workspaceURL, backend: backend)

        let fm = FileManager.default
        let stateBase = dataDir.appendingPathComponent("harness-state", isDirectory: true)
        try fm.createDirectory(at: stateBase, withIntermediateDirectories: true)

        let v1URL = proxyBaseURL.hasSuffix("/v1") ? proxyBaseURL : "\(proxyBaseURL)/v1"
        // Strip external cloud API keys so OMP/OpenCode never route by mistake to api.openai.com/anthropic!
        var env = ProcessInfo.processInfo.environment.filter { key, _ in
            !key.hasPrefix("OPENAI_") && !key.hasPrefix("ANTHROPIC_") && !key.hasPrefix("GEMINI_")
        }
        let pyDir = locatePython(repoRoot: repoRoot).deletingLastPathComponent().path
        let existingPath = env["PATH"] ?? "/usr/bin:/bin"
        env["PATH"] = "\(bin.deletingLastPathComponent().path):\(pyDir):/opt/homebrew/bin:/usr/local/bin:\(existingPath)"

        var mcpList: [HarnessMCPServerSpec] = []
        if let apexMCP = buildApexMCPServerSpec(repoRoot: repoRoot, proxyBaseURL: proxyBaseURL, workspaceURL: workspaceURL) {
            mcpList.append(apexMCP)
        }

        switch backend {
        case .opencode:
            let ocRoot = stateBase.appendingPathComponent("opencode2", isDirectory: true)
            let cfgDir = ocRoot.appendingPathComponent("config/opencode", isDirectory: true)
            try fm.createDirectory(at: cfgDir, withIntermediateDirectories: true)
            let cfgFile = cfgDir.appendingPathComponent("opencode.json")

            var modelsDict: [String: Any] = [:]
            for mid in ["apex-swarm-auto", "apex-swarm-max", "apex-swarm-fast"] {
                var entry: [String: Any] = [
                    "name": mid,
                    "modelID": mid,
                    "capabilities": [
                        "tools": true,
                        "input": ["text", "image"],
                        "output": ["text"],
                    ],
                    "limit": [
                        "context": 65536,
                        "output": 32768,
                    ],
                    "compatibility": [
                        "reasoningField": "reasoning_content",
                    ],
                ]
                if disableThinkingForTools {
                    entry["body"] = [
                        "chat_template_kwargs": ["enable_thinking": false],
                        "reasoning_effort": "none",
                    ]
                }
                modelsDict[mid] = entry
            }

            var mcpDict: [String: Any] = [:]
            for m in mcpList {
                mcpDict[m.name] = [
                    "type": "local",
                    "command": [m.command] + m.args,
                    "environment": m.env,
                    "enabled": true,
                ]
            }

            let configObj: [String: Any] = [
                "$schema": "https://opencode.ai/config.json",
                "model": "apex/\(modelId)",
                "agents": [
                    "title": ["model": "apex/apex-swarm-fast"],
                ],
                "share": "disabled",
                "mcp": mcpDict,
                "providers": [
                    "apex": [
                        "name": "ApexSwarm Local",
                        "package": "@opencode/ai/providers/openai-compatible",
                        "settings": [
                            "baseURL": v1URL,
                            "apiKey": "local-apex-swarm",
                            "timeout": false,
                            "headerTimeout": 3600000,
                            "chunkTimeout": 3600000,
                        ],
                        "models": modelsDict,
                    ],
                ],
            ]
            let cfgData = try JSONSerialization.data(withJSONObject: configObj, options: [.prettyPrinted, .sortedKeys])
            try cfgData.write(to: cfgFile, options: .atomic)

            env["XDG_DATA_HOME"] = ocRoot.appendingPathComponent("data").path
            env["XDG_CONFIG_HOME"] = ocRoot.appendingPathComponent("config").path
            env["XDG_CACHE_HOME"] = ocRoot.appendingPathComponent("cache").path
            env["XDG_STATE_HOME"] = ocRoot.appendingPathComponent("state").path
            env["OPENCODE_CONFIG"] = cfgFile.path

            return HarnessLaunchConfiguration(
                backend: .opencode,
                executableURL: bin,
                arguments: ["acp"],
                environment: env,
                workspaceURL: workspaceURL,
                mcpServers: mcpList
            )

        case .omp:
            let ompDir = stateBase.appendingPathComponent("omp", isDirectory: true)
            try fm.createDirectory(at: ompDir, withIntermediateDirectories: true)
            writeOMPModelsConfig(ompDir: ompDir, v1URL: v1URL, repoRoot: repoRoot)
            let ompConfigYAML = """
            modelRoles:
              default: apex/\(modelId)
              smol: apex/apex-swarm-fast
              plan: apex/apex-swarm-max
              slow: apex/apex-swarm-max
            """
            try? ompConfigYAML.write(to: ompDir.appendingPathComponent("config.yml"), atomically: true, encoding: .utf8)

            env["PI_CODING_AGENT_DIR"] = ompDir.path
            env["OMP_CODING_AGENT_DIR"] = ompDir.path
            env["PI_SMOL_MODEL"] = "apex/apex-swarm-fast"
            env["PI_PLAN_MODEL"] = "apex/apex-swarm-max"
            env["PI_SLOW_MODEL"] = "apex/apex-swarm-max"
            if disableThinkingForTools {
                env["APEX_CONCISE_TOOL_EFFORT"] = "none"
            }

            return HarnessLaunchConfiguration(
                backend: .omp,
                executableURL: bin,
                arguments: ["acp"],
                environment: env,
                workspaceURL: workspaceURL,
                mcpServers: mcpList
            )

        case .directApex:
            throw HarnessError.binaryNotFound(.directApex)
        }
    }

    private static func writeOMPModelsConfig(ompDir: URL, v1URL: String, repoRoot: URL) {
        let cfgScript = repoRoot.appendingPathComponent("scripts/ialocal_omp_config.py")
        let py = locatePython(repoRoot: repoRoot)
        if FileManager.default.fileExists(atPath: cfgScript.path) {
            var allOK = true
            for mid in ["apex-swarm-fast", "apex-swarm-max", "apex-swarm-auto"] {
                let p = Process()
                p.executableURL = py
                p.arguments = [cfgScript.path, v1URL, mid, "local-apex-swarm", "apex", ompDir.path]
                p.standardOutput = Pipe()
                p.standardError = Pipe()
                do {
                    try p.run()
                    p.waitUntilExit()
                    if p.terminationStatus != 0 { allOK = false }
                } catch {
                    allOK = false
                }
            }
            if allOK { return }
        }

        // Offline fallback models.yml so OMP ACP initializes cleanly even before stack warm-up
        let yaml = """
        providers:
          apex:
            baseUrl: "\(v1URL)"
            apiKey: "local-apex-swarm"
            api: openai-completions
            models:
              - id: apex-swarm-auto
                name: apex-swarm-auto
                reasoning: true
                input: [text, image]
                contextWindow: 65536
                maxTokens: 32768
              - id: apex-swarm-max
                name: apex-swarm-max
                reasoning: true
                input: [text, image]
                contextWindow: 65536
                maxTokens: 32768
              - id: apex-swarm-fast
                name: apex-swarm-fast
                reasoning: false
                input: [text, image]
                contextWindow: 65536
                maxTokens: 32768
        """
        try? yaml.write(to: ompDir.appendingPathComponent("models.yml"), atomically: true, encoding: .utf8)
    }
}

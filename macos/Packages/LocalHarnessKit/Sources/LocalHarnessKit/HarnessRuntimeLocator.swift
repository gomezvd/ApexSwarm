import Foundation

public struct HarnessModelLimits: Sendable, Equatable {
    public var context: Int
    public var output: Int

    public init(context: Int = 262144, output: Int = 32768) {
        self.context = max(16384, context)
        self.output = max(4096, min(output, max(4096, context / 2)))
    }
}

public enum HarnessWorkspaceMode: Sendable, Equatable {
    case studio
    case swarmCoordinator
    case swarmWorker
}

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
        let appSup = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
        var candidates: [URL] = []
        if let appSup {
            candidates.append(appSup.appendingPathComponent("ApexSwarm/venv/bin/python"))
        }
        candidates.append(contentsOf: [
            repoRoot.appendingPathComponent(".venv/bin/python"),
            repoRoot.deletingLastPathComponent().appendingPathComponent(".venv/bin/python"),
            fm.homeDirectoryForCurrentUser.appendingPathComponent("next-lm_v1.0/.venv/bin/python"),
            fm.homeDirectoryForCurrentUser.appendingPathComponent("Documents/next-lm_v1.0/.venv/bin/python"),
            URL(fileURLWithPath: "/opt/homebrew/bin/python3"),
            URL(fileURLWithPath: "/usr/local/bin/python3"),
            URL(fileURLWithPath: "/usr/bin/python3"),
        ])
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
            proc.standardOutput = FileHandle.nullDevice
            proc.standardError = FileHandle.nullDevice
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
          1. Call `apex_synthesize_artifact` ONCE passing the user's COMPLETE, VERBATIM prompt (including every custom gameplay mechanic, probability, phase progression, control, and aesthetic detail — NEVER abridge or summarize the prompt).
          2. If `apex_synthesize_artifact` returns `"verified": true` (already playtested in Chromium with 0 errors and verified motion), SKIP `apex_visual_audit` — STOP calling tools immediately and reply concisely to the user in their language!
          3. Only if `"verified"` is false/absent, call `apex_visual_audit` ONCE with `apply_fix: true` (`{ file_path: "index.html", prompt: "<user prompt>", apply_fix: true }`), then STOP once `ok: true`! NEVER rewrite `index.html` CSS/JS from scratch after `apex_synthesize_artifact`, and NEVER launch headless Chrome/Chromium, CDP WebSocket scripts, or background HTTP servers via `shell`/`bash`.
        - Deep Research requests (messages starting with `/research` or `/investiga`, or asking for a deep research report):
          1. NEVER call built-in `websearch` (which has no external API key) and NEVER loop dozens of `webfetch` calls! ApexSwarm's proxy has a built-in zero-key 4-phase Deep Research engine with live web grounding + anti-hallucination URL audit.
          2. Call `apex_synthesize_artifact` ONCE passing the COMPLETE, VERBATIM `/research <user prompt>` (preserving the `/research` prefix!), with `output_path: "index.html", kind: "html"` (or `report.md` if Markdown was requested).
          3. If HTML was generated, run `apex_visual_audit` ONCE (`{ file_path: "index.html", prompt: "<user prompt>", apply_fix: true }`), then STOP calling tools and present a concise summary of the key findings in the user's language!
        - Swarm / Multi-Lane Deep Synthesis requests (messages starting with `/swarm` or explicitly requesting `apex-swarm-max`):
          1. Call `apex_synthesize_artifact` passing the COMPLETE, VERBATIM prompt AND `model: "apex-swarm-max"` so ApexSwarm runs its full multi-lane swarm pipeline.
          2. Verify once with `apex_visual_audit` (`apply_fix: true`) and STOP once `ok: true`!
        - Generating a standalone IMAGE, photo, illustration, logo, or portrait:
          ALWAYS call `apex_generate_image` and save it as `<name>.png` in this workspace — NEVER say you cannot generate images and NEVER substitute a crude SVG when a raster image is requested.
        - Modifying an EXISTING file in this workspace on a follow-up user turn:
          * For targeted bugfixes or small parameter tweaks: apply focused `edit` patches and run ONE `apex_visual_audit` check.
          * When the user asks to IMPROVE, ENRICH, or ADD MORE DETAIL/QUALITY to an existing 3D scene or web app: spend deliberate thinking time first (`read` `index.html` and run `apex_visual_audit` to diagnose visual gaps), then apply substantial multi-section `edit` upgrades (articulated 3D sub-parts, procedural PBR textures, architecture/props, lighting/atmosphere — never trivial 2-line edits!), and verify cleanly with `apex_visual_audit({ file_path: "index.html", prompt: "<user prompt>", apply_fix: true })`. NEVER launch raw headless Chrome/CDP loops or background HTTP servers via `shell`/`bash`.
        - Python/JS scripts: save inside this directory (never `/tmp`) and verify execution before finishing.
        \(mcpInvokeHint)
        """
        try? instructions.write(to: agentsMD, atomically: true, encoding: .utf8)
    }

    public static func ensureSwarmCoordinatorWorkspace(at workspaceURL: URL, backend: HarnessBackendKind = .omp) throws {
        let fm = FileManager.default
        try fm.createDirectory(at: workspaceURL, withIntermediateDirectories: true)
        let agentsMD = workspaceURL.appendingPathComponent("AGENTS.md")
        let cliRule: String
        if backend == .opencode {
            cliRule = """
            - Invoke Swarm MCP tools via `execute`: `tools.apexswarm_swarm.swarm_title(...)`, `tools.apexswarm_swarm.swarm_update_group(...)`, `tools.apexswarm_swarm.swarm_add(...)`, `tools.apexswarm_swarm.swarm_post(...)`, `tools.apexswarm_swarm.swarm_status(...)`, `tools.apexswarm_swarm.swarm_merge_worker(...)`, `tools.apexswarm_swarm.swarm_kill(...)`, `tools.apexswarm_swarm.swarm_snapshot(...)`.
            """
        } else {
            cliRule = """
            - In OMP v19.4, invoke Swarm MCP tools as direct `bash` CLIs (`mcp__apexswarm_swarm_swarm_add`, `mcp__apexswarm_swarm_swarm_post`, `mcp__apexswarm_swarm_swarm_update_group`, `mcp__apexswarm_swarm_swarm_merge_worker`, `mcp__apexswarm_swarm_swarm_kill`, `mcp__apexswarm_swarm_swarm_status`).
            - **OMP CLI `@` TRAP:** NEVER start `--to` or `--message` values with `@` (OMP treats any argument starting with `@` as `@FILE` and fails with ENOENT). Always pass plain names like `--to coordinator --message "Listo: ..."` or `--message-file <path>`; the Swarm server auto-prepends `@target`.
            """
        }
        let instructions = """
        # ApexSwarm Multi-Agent Swarm Workspace Rules (OVERRIDES Single-Agent Studio Rules)
        - This directory is a **MULTI-AGENT SWARM WORKSPACE** coordinated via `/v1/swarm/*` and `apexswarm_swarm` MCP tools.
        - **NEVER collapse a multi-part project into a single solo `apex_synthesize_artifact` call or write large codebases yourself as Coordinator!**
        - **Dynamic Multi-Wave Parallelism (MANDATORY):**
          1. The Coordinator is an **orchestrator**, NOT a solo coder. Do NOT assign implementation groups to `owner: coordinator` while parallel worker slots are free (`free_worker_slots > 0` in `swarm_status`).
          2. `swarm_update_group` ONLY updates the visual Overview card — it does **NOT** open an agent! You MUST call `swarm_add` to spawn each real parallel worker.
          3. Open **new waves of parallel workers dynamically** whenever a phase finishes (e.g. after research/architecture) OR whenever a task reveals independent modules, subsystems, datasets, or verification lanes (up to `max_workers` concurrently; call `swarm_merge_worker` + `swarm_kill` after each wave to recycle slots).
          4. **Parallelizing large HTML5/Web apps:** decompose into disjoint modular files (e.g. `src/styles.css` + `src/store.js`, `src/mod-*.js`, `tests/qa.js`) authored in parallel across isolated git worktrees (`workspace: "share"`), merge them cleanly with `swarm_merge_worker`, and assemble/verify the final `index.html` cleanly (with a dedicated `verifier` worker or `apex_visual_audit`).
          5. **Workers may also spawn parallel helpers** via `swarm_add` when their own assignment splits into large independent subtasks and `free_worker_slots > 0`.
          6. **END YOUR TURN IMMEDIATELY after calling `swarm_add` for a wave** — NEVER poll `swarm_status`, run `sleep`, or implement delegated work yourself while workers are running. The reactive board automatically wakes you when workers finish and report.
        \(cliRule)
        - Save all project files, briefs (`.swarm_briefs/`), and scripts inside this workspace (never `/tmp`).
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

    public static func buildSwarmMCPServerSpec(
        repoRoot: URL,
        proxyBaseURL: String,
        swarmId: String,
        memberName: String
    ) -> HarnessMCPServerSpec? {
        let fm = FileManager.default
        let home = fm.homeDirectoryForCurrentUser
        var searchRoots: [URL] = [
            repoRoot,
            repoRoot.appendingPathComponent("engine", isDirectory: true),
            home.appendingPathComponent("next-lm_v1.0/ApexSwarm", isDirectory: true),
            home.appendingPathComponent("Documents/next-lm_v1.0/ApexSwarm", isDirectory: true),
        ]
        if let envDir = ProcessInfo.processInfo.environment["APEXSWARM_ENGINE_DIR"], !envDir.isEmpty {
            searchRoots.insert(URL(fileURLWithPath: envDir, isDirectory: true), at: 0)
        }
        guard let pyRoot = searchRoots.first(where: {
            fm.fileExists(atPath: $0.appendingPathComponent("inkling_lab/swarm_mcp_server.py").path)
        }) else {
            return nil
        }
        let py = locatePython(repoRoot: repoRoot)
        return HarnessMCPServerSpec(
            name: "apexswarm_swarm",
            command: py.path,
            args: ["-m", "inkling_lab.swarm_mcp_server"],
            env: [
                "PYTHONPATH": pyRoot.path,
                "APEX_PROXY_URL": proxyBaseURL,
                "APEX_SWARM_ID": swarmId,
                "APEX_SWARM_MEMBER": memberName,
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
        disableThinkingForTools: Bool = true,
        contextWindow: Int = 262144,
        maxOutputTokens: Int = 32768,
        modelLimits: [String: HarnessModelLimits] = [:],
        extraMCPServers: [HarnessMCPServerSpec] = [],
        sessionTag: String? = nil,
        writeAgentsMD: Bool = true,
        workspaceMode: HarnessWorkspaceMode = .studio
    ) throws -> HarnessLaunchConfiguration {
        guard let bin = locateBinary(for: backend, repoRoot: repoRoot, dataDir: dataDir) else {
            throw HarnessError.binaryNotFound(backend)
        }
        if writeAgentsMD {
            switch workspaceMode {
            case .studio:
                try ensureIsolatedGitWorkspace(at: workspaceURL, backend: backend)
            case .swarmCoordinator:
                try ensureSwarmCoordinatorWorkspace(at: workspaceURL, backend: backend)
            case .swarmWorker:
                try FileManager.default.createDirectory(at: workspaceURL, withIntermediateDirectories: true)
            }
        } else {
            try FileManager.default.createDirectory(at: workspaceURL, withIntermediateDirectories: true)
        }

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
        mcpList.append(contentsOf: extraMCPServers)

        let fallbackLimits = HarnessModelLimits(context: contextWindow, output: maxOutputTokens)
        func limitsFor(_ mid: String) -> HarnessModelLimits {
            modelLimits[mid] ?? fallbackLimits
        }

        switch backend {
        case .opencode:
            let ocRoot = stateBase.appendingPathComponent("opencode2", isDirectory: true)
            let rawTag = sessionTag ?? "\(workspaceURL.lastPathComponent)_\(Self.stableHexHash(workspaceURL.path))"
            let wsTag = rawTag.replacingOccurrences(of: "[^A-Za-z0-9._-]", with: "_", options: .regularExpression)
            let cfgDir = ocRoot.appendingPathComponent("config/opencode/sessions/\(wsTag)", isDirectory: true)
            try fm.createDirectory(at: cfgDir, withIntermediateDirectories: true)
            let cfgFile = cfgDir.appendingPathComponent("opencode.json")

            var modelsDict: [String: Any] = [:]
            for mid in ["apex-swarm-auto", "apex-swarm-max", "apex-swarm-fast"] {
                let lim = limitsFor(mid)
                var entry: [String: Any] = [
                    "name": mid,
                    "modelID": mid,
                    "capabilities": [
                        "tools": true,
                        "input": ["text", "image"],
                        "output": ["text"],
                    ],
                    "limit": [
                        "context": lim.context,
                        "output": lim.output,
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
            let ompBase = stateBase.appendingPathComponent("omp", isDirectory: true)
            let ompDir: URL
            if let st = sessionTag, !st.isEmpty {
                let safeTag = st.replacingOccurrences(of: "[^A-Za-z0-9._-]", with: "_", options: .regularExpression)
                ompDir = ompBase.appendingPathComponent("workers/\(safeTag)", isDirectory: true)
            } else {
                ompDir = ompBase
            }
            try fm.createDirectory(at: ompDir, withIntermediateDirectories: true)
            writeOMPModelsConfig(
                ompDir: ompDir,
                v1URL: v1URL,
                autoLimits: limitsFor("apex-swarm-auto"),
                maxLimits: limitsFor("apex-swarm-max"),
                fastLimits: limitsFor("apex-swarm-fast")
            )
            let thinkingLine = (workspaceMode == .swarmWorker || (workspaceMode == .swarmCoordinator && modelId != "apex-swarm-max"))
                ? "defaultThinkingLevel: medium\n"
                : ""
            let ompConfigYAML = """
            \(thinkingLine)modelRoles:
              default: apex/\(modelId)
              smol: apex/apex-swarm-fast
              plan: apex/apex-swarm-max
              slow: apex/apex-swarm-max
            """
            try? ompConfigYAML.write(to: ompDir.appendingPathComponent("config.yml"), atomically: true, encoding: .utf8)

            // Also write mcp.json in ompDir so OMP discovers local stdio MCP servers reliably alongside ACP session/new
            var ompMcpServers: [String: Any] = [:]
            for m in mcpList {
                ompMcpServers[m.name] = [
                    "type": "stdio",
                    "command": m.command,
                    "args": m.args,
                    "env": m.env,
                ]
            }
            if let mcpData = try? JSONSerialization.data(withJSONObject: ["mcpServers": ompMcpServers], options: [.prettyPrinted, .sortedKeys]) {
                try? mcpData.write(to: ompDir.appendingPathComponent("mcp.json"), options: .atomic)
            }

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

    private static func writeOMPModelsConfig(
        ompDir: URL,
        v1URL: String,
        autoLimits: HarnessModelLimits,
        maxLimits: HarnessModelLimits,
        fastLimits: HarnessModelLimits
    ) {
        let yaml = """
        providers:
          apex:
            baseUrl: "\(v1URL)"
            apiKey: "local-apex-swarm"
            api: openai-completions
            compat:
              supportsDeveloperRole: false
              supportsReasoningEffort: true
              maxTokensField: max_tokens
            models:
              - id: apex-swarm-auto
                name: apex-swarm-auto
                reasoning: true
                input: [text, image]
                contextWindow: \(autoLimits.context)
                maxTokens: \(autoLimits.output)
                cost: {input: 0, output: 0, cacheRead: 0, cacheWrite: 0}
              - id: apex-swarm-max
                name: apex-swarm-max
                reasoning: true
                input: [text, image]
                contextWindow: \(maxLimits.context)
                maxTokens: \(maxLimits.output)
                cost: {input: 0, output: 0, cacheRead: 0, cacheWrite: 0}
              - id: apex-swarm-fast
                name: apex-swarm-fast
                reasoning: false
                input: [text, image]
                contextWindow: \(fastLimits.context)
                maxTokens: \(fastLimits.output)
                cost: {input: 0, output: 0, cacheRead: 0, cacheWrite: 0}
        """
        try? yaml.write(to: ompDir.appendingPathComponent("models.yml"), atomically: true, encoding: .utf8)
    }

    public static func stableHexHash(_ text: String) -> String {
        var hash: UInt64 = 0xcbf29ce484222325
        for byte in text.utf8 {
            hash ^= UInt64(byte)
            hash = hash &* 0x100000001b3
        }
        return String(format: "%016llx", hash)
    }
}

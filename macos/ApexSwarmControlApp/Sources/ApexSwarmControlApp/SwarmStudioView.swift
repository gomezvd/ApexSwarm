import AppKit
import SwiftUI

struct SwarmStudioView: View {
    @ObservedObject var swarm: SwarmCoordinator
    @ObservedObject private var l10n = AppLocalization.shared

    enum CenterTab: String, CaseIterable, Identifiable {
        case overview = "Resumen"
        case board = "Tablón"
        case inspector = "Inspector"

        var id: String { rawValue }
        var localizedTitle: String {
            switch self {
            case .overview: return L("Resumen", "Overview")
            case .board: return L("Tablón", "Board")
            case .inspector: return "Inspector"
            }
        }
        var icon: String {
            switch self {
            case .overview: return "square.grid.2x2"
            case .board: return "bubble.left.and.bubble.right"
            case .inspector: return "terminal"
            }
        }
    }

    @State private var centerTab: CenterTab = .overview
    @State private var showPreviewPane: Bool = true
    @State private var hasAppliedInitialWidthLayout: Bool = false
    @State private var showNewSwarmSheet: Bool = false
    @State private var showAddWorkerSheet: Bool = false
    @State private var addWorkerName: String = ""
    @State private var addWorkerRole: String = ""
    @State private var addWorkerModel: String = "apex-swarm-auto"
    @State private var addWorkerWorkspace: String = "share"
    @State private var addWorkerBrief: String = ""
    @State private var newGoalDraft: String = ""
    @State private var modalGoalDraft: String = ""
    @State private var boardInput: String = ""
    @State private var boardTarget: String = "coordinator"
    @State private var previewReloadToken: UUID = UUID()
    @State private var previewErrors: [String] = []
    @State private var showPreviewErrorsPopover: Bool = false
    @State private var previewSnapshotBox = WebViewSnapshotBox()
    @State private var pendingSnapshotCapture: Bool = false
    @State private var zoomedSnapshot: SwarmTimelineSnapshot? = nil

    private var swarmTemplates: [(String, String, String)] {
        [
            (
                "sparkles.rectangle.stack",
                L("App Web Full-Feature", "Full-Feature Web App"),
                L(
                    "Construye una aplicación web interactiva completa de gestión financiera personal con 3 vistas, gráficos en vivo, localStorage y diseño editorial oscuro. Divide entre arquitectura/UI, motor de analítica y verificador visual.",
                    "Build a complete interactive personal finance web app with 3 views, live charts, localStorage, and dark editorial styling. Split across architecture/UI, analytics engine, and visual verifier."
                )
            ),
            (
                "gamecontroller.fill",
                L("Juego 3D WebGL Complejo", "Complex 3D WebGL Game"),
                L(
                    "Crea un juego 3D completo en Three.js de defensa orbital con nave articulada, oleadas de enemigos, física, audio procedural y HUD completo. Asigna motor 3D, diseño de niveles/HUD y verificador de jugabilidad en paralelo.",
                    "Build a full 3D Three.js orbital defense game with an articulated ship, enemy waves, physics, procedural audio, and complete HUD. Assign 3D engine, level/HUD design, and playtest verifier in parallel."
                )
            ),
            (
                "doc.text.magnifyingglass",
                L("Investigación + Dashboard", "Research + Dashboard"),
                L(
                    "Investiga los últimos avances en inferencia especulativa y arquitecturas MoE 2025-2026 con fuentes verificadas y construye un informe HTML interactivo con comparativas y gráficas SVG.",
                    "Research the latest advances in speculative inference and MoE architectures (2025-2026) with verified sources and build an interactive HTML report with comparisons and SVG charts."
                )
            ),
            (
                "cpu.fill",
                L("Simulador Multi-Agente", "Multi-Agent Simulator"),
                L(
                    "Construye un simulador interactivo de ciudad inteligente en HTML5 Canvas coordinando tráfico, calidad del aire, economía municipal y políticas públicas en tiempo real.",
                    "Build an interactive smart-city simulator in HTML5 Canvas coordinating traffic, air quality, municipal economy, and public policies in real time."
                )
            ),
        ]
    }

    var body: some View {
        GeometryReader { geo in
            VStack(spacing: 0) {
                topRibbon
                Divider().background(ApexTheme.hairline)

                if let active = swarm.activeSwarm {
                    HSplitView {
                        rosterSidebar(active)
                            .frame(minWidth: 190, idealWidth: 230, maxWidth: 280)

                        centerWorkspace(active)
                            .frame(minWidth: 320, maxWidth: .infinity)

                        if showPreviewPane {
                            swarmPreviewPane(active)
                                .frame(minWidth: 280, idealWidth: 420, maxWidth: .infinity)
                        }
                    }
                } else {
                    emptyLauncherView
                }
            }
            .onAppear {
                swarm.refreshSwarmList()
                if !hasAppliedInitialWidthLayout {
                    hasAppliedInitialWidthLayout = true
                    if geo.size.width < 980 {
                        showPreviewPane = false
                    }
                }
            }
        }
        .background(ApexTheme.surface0)
        .sheet(isPresented: $showNewSwarmSheet) {
            newSwarmModal
        }
        .sheet(isPresented: $showAddWorkerSheet) {
            addWorkerModal
        }
        .sheet(item: $zoomedSnapshot) { snap in
            snapshotModal(snap)
        }
    }

    // MARK: - Top Ribbon

    private var topRibbon: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 10) {
                ribbonLeadingGroup
                Spacer(minLength: 6)
                ribbonTrailingGroup
            }
            VStack(spacing: 6) {
                HStack(spacing: 10) {
                    ribbonLeadingGroup
                    Spacer(minLength: 4)
                }
                HStack(spacing: 8) {
                    ribbonTrailingGroup
                    Spacer(minLength: 0)
                }
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .background(ApexTheme.surface1)
    }

    @ViewBuilder
    private var ribbonLeadingGroup: some View {
        HStack(spacing: 10) {
            HStack(spacing: 7) {
                Image(systemName: "person.3.sequence.fill")
                    .font(.system(size: 13.5, weight: .bold))
                    .foregroundColor(ApexTheme.accentBright)
                Text(L("Swarm Multi-Agente", "Multi-Agent Swarm"))
                    .font(.system(size: 13, weight: .bold))
                    .foregroundColor(ApexTheme.textPrimary)
                    .fixedSize()
            }

            if !swarm.swarms.isEmpty {
                Menu {
                    ForEach(swarm.swarms) { row in
                        Button(action: {
                            Task { await swarm.selectSwarm(id: row.id) }
                        }) {
                            HStack {
                                Text("\(row.title) (\(row.member_count) \(L("agentes", "agents")))")
                                if swarm.activeSwarm?.id == row.id {
                                    Image(systemName: "checkmark")
                                }
                            }
                        }
                    }
                } label: {
                    HStack(spacing: 5) {
                        Text(swarm.activeSwarm?.title ?? L("Seleccionar Swarm", "Select Swarm"))
                            .font(.system(size: 11.5, weight: .semibold))
                            .foregroundColor(ApexTheme.textPrimary)
                            .lineLimit(1)
                            .frame(maxWidth: 190, alignment: .leading)
                        Image(systemName: "chevron.down")
                            .font(.system(size: 9.5))
                            .foregroundColor(ApexTheme.textMuted)
                    }
                    .padding(.horizontal, 9)
                    .padding(.vertical, 4)
                    .background(
                        RoundedRectangle(cornerRadius: 7)
                            .fill(ApexTheme.surface2)
                            .overlay(RoundedRectangle(cornerRadius: 7).stroke(ApexTheme.hairline, lineWidth: 1))
                    )
                }
                .menuStyle(.borderlessButton)
            }

            if let active = swarm.activeSwarm {
                StatusPill(
                    text: active.status == "running"
                        ? L("\(active.workingCount) trabajando · \(active.waitingCount) en espera", "\(active.workingCount) working · \(active.waitingCount) waiting")
                        : (active.status == "completed" ? L("Completado", "Completed") : L("Detenido", "Stopped")),
                    dotColor: active.workingCount > 0 ? ApexTheme.ok : (active.status == "running" ? ApexTheme.accent : ApexTheme.textMuted),
                    subtle: true
                )
                .fixedSize()
            }
        }
    }

    @ViewBuilder
    private var ribbonTrailingGroup: some View {
        HStack(spacing: 8) {
            Picker("", selection: $swarm.preferredBackend) {
                Text(L("OMP v19.4 (Agentes)", "OMP v19.4 (Agents)")).tag(HarnessBackendKind.omp)
                Text("OpenCode v2").tag(HarnessBackendKind.opencode)
            }
            .pickerStyle(.menu)
            .frame(width: 152)
            .help(L(
                "Motor ACP para cada miembro del Swarm (OMP v19.4 recomendado por roles smol/plan/slow y tools de ingeniería)",
                "ACP engine for each Swarm member (OMP v19.4 recommended for smol/plan/slow roles and engineering tools)"
            ))

            Stepper("\(L("Máx.", "Max")) \(swarm.maxWorkersSetting)", value: $swarm.maxWorkersSetting, in: 2...10)
                .font(.system(size: 11, weight: .medium))
                .foregroundColor(ApexTheme.textSecondary)
                .fixedSize()
                .help(L("Límite de workers paralelos simultáneos por Swarm", "Maximum concurrent parallel workers per Swarm"))

            Button(action: {
                modalGoalDraft = ""
                showNewSwarmSheet = true
            }) {
                Label(L("Nuevo /swarm", "New /swarm"), systemImage: "plus.circle.fill")
                    .font(.system(size: 11.5, weight: .semibold))
            }
            .buttonStyle(.borderedProminent)
            .tint(ApexTheme.accent)
            .controlSize(.small)
            .fixedSize()

            if let active = swarm.activeSwarm, active.status == "running" {
                Button(action: { swarm.stopActiveSwarm() }) {
                    Label(L("Detener", "Stop"), systemImage: "stop.fill")
                        .font(.system(size: 11.5, weight: .semibold))
                }
                .buttonStyle(.borderedProminent)
                .tint(ApexTheme.err)
                .controlSize(.small)
                .fixedSize()
            }

            Button(action: { showPreviewPane.toggle() }) {
                Image(systemName: showPreviewPane ? "rectangle.righthalf.inset.filled" : "rectangle.split.2x1")
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .tint(showPreviewPane ? ApexTheme.accent : ApexTheme.textSecondary)
            .help(L("Mostrar/ocultar Vista Previa en vivo del workspace del Swarm", "Show/hide live preview of the Swarm workspace"))
        }
    }

    // MARK: - Left Roster Sidebar

    private func rosterSidebar(_ active: SwarmSessionModel) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 6) {
                Text(L("ROSTER DE AGENTES", "AGENT ROSTER"))
                    .font(.system(size: 10.5, weight: .bold))
                    .foregroundColor(ApexTheme.textMuted)
                Spacer()
                Text("\(active.activeWorkerCount)/\(active.max_workers)")
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .foregroundColor(ApexTheme.accentBright)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 1)
                    .background(Capsule().fill(ApexTheme.accentSoft))
                    .help(L("Workers paralelos activos sobre el máximo configurado (\(active.freeWorkerSlots) slots libres)", "Active parallel workers out of configured max (\(active.freeWorkerSlots) free slots)"))
                if active.status == "running" && active.freeWorkerSlots > 0 {
                    Button(action: {
                        addWorkerName = ""
                        addWorkerRole = ""
                        addWorkerModel = active.default_worker_model
                        addWorkerWorkspace = "share"
                        addWorkerBrief = ""
                        showAddWorkerSheet = true
                    }) {
                        Image(systemName: "plus.circle.fill")
                            .font(.system(size: 13))
                            .foregroundColor(ApexTheme.accent)
                    }
                    .buttonStyle(.plain)
                    .help(L("Abrir un nuevo agente paralelo en este Swarm", "Spawn a new parallel agent in this Swarm"))
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 10)

            Divider().background(ApexTheme.hairline)

            ScrollView {
                VStack(spacing: 8) {
                    ForEach(active.members) { member in
                        rosterCard(member, isSelected: swarm.selectedMemberName == member.name)
                    }
                }
                .padding(10)
            }

            Divider().background(ApexTheme.hairline)

            HStack(spacing: 8) {
                Button(action: {
                    NSWorkspace.shared.open(URL(fileURLWithPath: active.workspace_path, isDirectory: true))
                }) {
                    Label("Workspace", systemImage: "folder")
                        .font(.system(size: 11, weight: .medium))
                }
                .buttonStyle(.bordered)
                .controlSize(.small)

                Spacer()

                Text("\(active.totalTokens / 1000)k tok")
                    .font(.system(size: 10.5, design: .monospaced))
                    .foregroundColor(ApexTheme.textMuted)
            }
            .padding(10)
            .background(ApexTheme.surface1)
        }
        .background(ApexTheme.surface1.opacity(0.65))
    }

    private func rosterCard(_ member: SwarmMember, isSelected: Bool) -> some View {
        let st = member.memberState
        let avatarColor = memberColor(member.name)
        return VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 7) {
                ZStack {
                    Circle()
                        .fill(avatarColor.opacity(0.22))
                        .frame(width: 24, height: 24)
                    Text(String(member.name.prefix(1)).uppercased())
                        .font(.system(size: 11, weight: .bold))
                        .foregroundColor(avatarColor)
                }

                VStack(alignment: .leading, spacing: 1) {
                    HStack(spacing: 5) {
                        Text("@\(member.name)")
                            .font(.system(size: 12, weight: .bold, design: .monospaced))
                            .foregroundColor(ApexTheme.textPrimary)
                            .lineLimit(1)
                        Spacer(minLength: 2)
                        Text(member.shortModelBadge)
                            .font(.system(size: 9, weight: .bold, design: .monospaced))
                            .foregroundColor(ApexTheme.accentBright)
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1)
                            .background(Capsule().fill(ApexTheme.accentSoft))
                    }
                    Text(member.role)
                        .font(.system(size: 10.5))
                        .foregroundColor(ApexTheme.textSecondary)
                        .lineLimit(1)
                }
            }

            HStack(spacing: 6) {
                Circle()
                    .fill(st.color)
                    .frame(width: 7, height: 7)
                Text(st.label)
                    .font(.system(size: 10.5, weight: .semibold))
                    .foregroundColor(st.color)

                if member.workspace_mode == "share" {
                    Text(member.merged ? "worktree ✓" : "worktree")
                        .font(.system(size: 9.5, design: .monospaced))
                        .foregroundColor(member.merged ? ApexTheme.ok : ApexTheme.warn)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(RoundedRectangle(cornerRadius: 4).fill(ApexTheme.surface3))
                }

                Spacer()

                if member.wall_sec > 0 {
                    Text("\(Int(member.wall_sec))s")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundColor(ApexTheme.textMuted)
                }
            }

            if !member.active_tool.isEmpty {
                Text("⚙︎ \(member.active_tool)")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundColor(ApexTheme.accentBright)
                    .lineLimit(1)
                    .truncationMode(.tail)
            }
        }
        .padding(9)
        .background(
            RoundedRectangle(cornerRadius: 10)
                .fill(isSelected ? ApexTheme.surface3 : ApexTheme.surface2)
                .overlay(
                    RoundedRectangle(cornerRadius: 10)
                        .stroke(isSelected ? ApexTheme.accentBorder : ApexTheme.hairline, lineWidth: 1)
                )
        )
        .contentShape(Rectangle())
        .onTapGesture {
            swarm.selectedMemberName = member.name
            centerTab = .inspector
        }
        .contextMenu {
            Button(L("Inspeccionar agente", "Inspect agent")) {
                swarm.selectedMemberName = member.name
                centerTab = .inspector
            }
            Button(L("Mencionar en Tablón", "Mention on Board")) {
                boardTarget = member.name
                centerTab = .board
            }
            Divider()
            Menu(L("Cambiar modelo", "Switch model")) {
                Button(L("apex-swarm-max (Profundo)", "apex-swarm-max (Deep)")) { swarm.switchMemberModel(name: member.name, model: "apex-swarm-max") }
                Button(L("apex-swarm-auto (Equilibrado)", "apex-swarm-auto (Balanced)")) { swarm.switchMemberModel(name: member.name, model: "apex-swarm-auto") }
                Button(L("apex-swarm-fast (Rápido)", "apex-swarm-fast (Fast)")) { swarm.switchMemberModel(name: member.name, model: "apex-swarm-fast") }
            }
            if member.workspace_mode == "share" && !member.merged && member.memberState != .killed {
                Button(L("Integrar worktree a principal", "Merge worktree into main")) {
                    swarm.mergeWorker(name: member.name)
                }
            }
            if member.name != "coordinator" && member.memberState != .killed {
                Divider()
                Button(role: .destructive) {
                    swarm.killWorker(name: member.name)
                } label: {
                    Label(L("Terminar worker", "Terminate worker"), systemImage: "xmark.circle")
                }
            }
        }
    }

    // MARK: - Center Workspace (Overview / Board / Inspector)

    private func centerWorkspace(_ active: SwarmSessionModel) -> some View {
        VStack(spacing: 0) {
            HStack(spacing: 6) {
                ForEach(CenterTab.allCases) { tab in
                    Button(action: { centerTab = tab }) {
                        HStack(spacing: 5) {
                            Image(systemName: tab.icon)
                                .font(.system(size: 11.5))
                            Text(tab.localizedTitle)
                                .font(.system(size: 12, weight: centerTab == tab ? .bold : .medium))
                            if tab == .board {
                                Text("\(active.posts.count)")
                                    .font(.system(size: 10, design: .monospaced))
                                    .padding(.horizontal, 5)
                                    .background(Capsule().fill(ApexTheme.surface3))
                            }
                        }
                        .foregroundColor(centerTab == tab ? ApexTheme.accentBright : ApexTheme.textSecondary)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 6)
                        .background(
                            RoundedRectangle(cornerRadius: 8)
                                .fill(centerTab == tab ? ApexTheme.accentSoft : Color.clear)
                        )
                    }
                    .buttonStyle(.plain)
                }
                Spacer()
                if let err = swarm.lastError {
                    Text(err)
                        .font(.system(size: 11))
                        .foregroundColor(ApexTheme.err)
                        .lineLimit(1)
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 7)
            .background(ApexTheme.surface1)

            Divider().background(ApexTheme.hairline)

            switch centerTab {
            case .overview:
                overviewPane(active)
            case .board:
                boardPane(active)
            case .inspector:
                inspectorPane(active)
            }
        }
        .background(ApexTheme.surface0)
    }

    private func overviewPane(_ active: SwarmSessionModel) -> some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                // Goal Banner
                ApexCard(highlight: true) {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text(active.title)
                                .font(.system(size: 17, weight: .bold))
                                .foregroundColor(ApexTheme.textPrimary)
                            Spacer()
                            Text("\(L("Motor", "Engine")): \(active.backend.uppercased())")
                                .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                                .foregroundColor(ApexTheme.accentBright)
                                .padding(.horizontal, 8)
                                .padding(.vertical, 3)
                                .background(Capsule().fill(ApexTheme.accentSoft))
                        }
                        Text(active.goal)
                            .font(.system(size: 12.5))
                            .foregroundColor(ApexTheme.textSecondary)
                            .fixedSize(horizontal: false, vertical: true)

                        HStack(spacing: 16) {
                            metricPill(label: "Workers", value: "\(active.activeWorkerCount)/\(active.max_workers)")
                            metricPill(label: L("Trabajando", "Working"), value: "\(active.workingCount)")
                            metricPill(label: L("Grupos", "Groups"), value: "\(active.groups.filter { $0.status == "done" || $0.status == "verified" }.count)/\(active.groups.count)")
                            metricPill(label: L("Mensajes Tablón", "Board Posts"), value: "\(active.posts.count)")
                            metricPill(label: L("Capturas", "Snapshots"), value: "\(active.timeline.count)")
                        }
                        .padding(.top, 4)
                    }
                }

                // Work Groups
                VStack(alignment: .leading, spacing: 10) {
                    Text(L("GRUPOS DE TRABAJO", "WORK GROUPS"))
                        .font(.system(size: 11, weight: .bold))
                        .foregroundColor(ApexTheme.textMuted)

                    if active.groups.isEmpty {
                        ApexCard {
                            HStack(spacing: 8) {
                                ProgressView().controlSize(.small)
                                Text(L("El coordinador está descomponiendo el objetivo en grupos de trabajo y asignando agentes…", "Coordinator is breaking down the goal into work groups and assigning agents…"))
                                    .font(.system(size: 12))
                                    .foregroundColor(ApexTheme.textSecondary)
                            }
                        }
                    } else {
                        LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 10) {
                            ForEach(active.groups) { grp in
                                ApexCard(padding: 12) {
                                    VStack(alignment: .leading, spacing: 8) {
                                        HStack {
                                            Text(grp.title)
                                                .font(.system(size: 13, weight: .bold))
                                                .foregroundColor(ApexTheme.textPrimary)
                                                .lineLimit(1)
                                            Spacer()
                                            Text(grp.statusLabel)
                                                .font(.system(size: 10, weight: .bold))
                                                .foregroundColor(grp.statusColor)
                                                .padding(.horizontal, 7)
                                                .padding(.vertical, 2)
                                                .background(Capsule().fill(grp.statusColor.opacity(0.16)))
                                        }
                                        ProgressView(value: grp.progress)
                                            .tint(grp.statusColor)
                                        if !grp.summary.isEmpty {
                                            Text(grp.summary)
                                                .font(.system(size: 11.5))
                                                .foregroundColor(ApexTheme.textSecondary)
                                                .lineLimit(3)
                                        }
                                        HStack {
                                            if !grp.owner.isEmpty {
                                                Text("@\(grp.owner)")
                                                    .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                                                    .foregroundColor(memberColor(grp.owner))
                                            }
                                            Spacer()
                                            Text("\(Int(grp.progress * 100))%")
                                                .font(.system(size: 10.5, design: .monospaced))
                                                .foregroundColor(ApexTheme.textMuted)
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Visual Screenshot Timeline
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Text(L("LÍNEA DE TIEMPO VISUAL", "VISUAL TIMELINE"))
                            .font(.system(size: 11, weight: .bold))
                            .foregroundColor(ApexTheme.textMuted)
                        Spacer()
                    }

                    if active.timeline.isEmpty {
                        ApexCard {
                            Text(L("Aquí aparecerán los hitos y capturas visuales conforme los agentes y el verificador avancen.", "Milestones and visual screenshots will appear here as agents and the verifier make progress."))
                                .font(.system(size: 12))
                                .foregroundColor(ApexTheme.textMuted)
                        }
                    } else {
                        ScrollView(.horizontal, showsIndicators: true) {
                            HStack(spacing: 12) {
                                ForEach(active.timeline) { snap in
                                    VStack(alignment: .leading, spacing: 6) {
                                        if !snap.image_path.isEmpty, let nsImg = NSImage(contentsOfFile: snap.image_path) {
                                            Image(nsImage: nsImg)
                                                .resizable()
                                                .aspectRatio(contentMode: .fill)
                                                .frame(width: 220, height: 135)
                                                .clipShape(RoundedRectangle(cornerRadius: 8))
                                                .onTapGesture { zoomedSnapshot = snap }
                                        } else {
                                            ZStack {
                                                RoundedRectangle(cornerRadius: 8).fill(ApexTheme.surface3)
                                                Image(systemName: "flag.checkered")
                                                    .font(.system(size: 24))
                                                    .foregroundColor(ApexTheme.accent)
                                            }
                                            .frame(width: 220, height: 135)
                                        }
                                        Text(snap.caption)
                                            .font(.system(size: 11.5, weight: .semibold))
                                            .foregroundColor(ApexTheme.textPrimary)
                                            .lineLimit(2)
                                            .frame(width: 220, alignment: .leading)
                                        Text("@\(snap.author) · \(String(snap.ts.suffix(9)).replacingOccurrences(of: "Z", with: ""))")
                                            .font(.system(size: 10, design: .monospaced))
                                            .foregroundColor(ApexTheme.textMuted)
                                    }
                                    .padding(8)
                                    .background(
                                        RoundedRectangle(cornerRadius: 10)
                                            .fill(ApexTheme.surface2)
                                            .overlay(RoundedRectangle(cornerRadius: 10).stroke(ApexTheme.hairline, lineWidth: 1))
                                    )
                                }
                            }
                        }
                    }
                }
            }
            .padding(16)
        }
    }

    private func boardPane(_ active: SwarmSessionModel) -> some View {
        VStack(spacing: 0) {
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 10) {
                        ForEach(active.posts) { post in
                            boardPostCard(post)
                                .id(post.id)
                        }
                    }
                    .padding(14)
                }
                .onChange(of: active.posts.count) { _, _ in
                    if let lastId = active.posts.last?.id {
                        withAnimation(.easeOut(duration: 0.2)) {
                            proxy.scrollTo(lastId, anchor: .bottom)
                        }
                    }
                }
            }

            Divider().background(ApexTheme.hairline)

            // User Steering Composer on the Shared Board
            VStack(spacing: 6) {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        Text(L("Dirigir a:", "Address:"))
                            .font(.system(size: 10.5))
                            .foregroundColor(ApexTheme.textMuted)
                        ForEach(["coordinator", "all"] + active.members.filter { $0.name != "coordinator" && $0.memberState != .killed }.map { $0.name }, id: \.self) { target in
                            Button(action: { boardTarget = target }) {
                                Text("@\(target)")
                                    .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                                    .foregroundColor(boardTarget == target ? .black : ApexTheme.textSecondary)
                                    .padding(.horizontal, 8)
                                    .padding(.vertical, 3)
                                    .background(
                                        Capsule().fill(boardTarget == target ? ApexTheme.accent : ApexTheme.surface3)
                                    )
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }

                HStack(spacing: 8) {
                    TextField(L("Escribe un mensaje al tablón para @\(boardTarget)…", "Write a board message to @\(boardTarget)…"), text: $boardInput, axis: .vertical)
                        .textFieldStyle(.plain)
                        .font(.system(size: 12.5))
                        .foregroundColor(ApexTheme.textPrimary)
                        .lineLimit(1...4)
                        .padding(9)
                        .background(
                            RoundedRectangle(cornerRadius: 9)
                                .fill(ApexTheme.surface3)
                                .overlay(RoundedRectangle(cornerRadius: 9).stroke(ApexTheme.hairline, lineWidth: 1))
                        )
                        .onSubmit(submitBoardPost)

                    Button(action: submitBoardPost) {
                        Label(L("Publicar", "Post"), systemImage: "paperplane.fill")
                            .font(.system(size: 11.5, weight: .semibold))
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(ApexTheme.accent)
                    .disabled(boardInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
            }
            .padding(10)
            .background(ApexTheme.surface1)
        }
    }

    private func boardPostCard(_ post: SwarmBoardPost) -> some View {
        let color = memberColor(post.author)
        return VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 7) {
                Circle()
                    .fill(color)
                    .frame(width: 8, height: 8)
                Text("@\(post.author)")
                    .font(.system(size: 12, weight: .bold, design: .monospaced))
                    .foregroundColor(color)
                if post.kind == "brief" {
                    Text("BRIEF")
                        .font(.system(size: 9, weight: .bold))
                        .foregroundColor(ApexTheme.accentBright)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(Capsule().fill(ApexTheme.accentSoft))
                } else if post.kind == "goal" {
                    Text(L("OBJETIVO", "GOAL"))
                        .font(.system(size: 9, weight: .bold))
                        .foregroundColor(ApexTheme.ok)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(Capsule().fill(ApexTheme.ok.opacity(0.16)))
                }
                ForEach(post.mentions, id: \.self) { m in
                    Text("→ @\(m)")
                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                        .foregroundColor(ApexTheme.textSecondary)
                }
                Spacer()
                Text(String(post.ts.suffix(9)).replacingOccurrences(of: "Z", with: ""))
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundColor(ApexTheme.textMuted)
            }
            Text(post.content)
                .font(.system(size: 12.5))
                .foregroundColor(ApexTheme.textPrimary)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(11)
        .background(
            RoundedRectangle(cornerRadius: 10)
                .fill(post.author == "user" ? ApexTheme.accentSoft : ApexTheme.surface2)
                .overlay(
                    RoundedRectangle(cornerRadius: 10)
                        .stroke(post.author == "user" ? ApexTheme.accentBorder : ApexTheme.hairline, lineWidth: 1)
                )
        )
    }

    private func inspectorPane(_ active: SwarmSessionModel) -> some View {
        let member = active.members.first(where: { $0.name == swarm.selectedMemberName }) ?? active.members.first
        let logs = swarm.agentLogs[member?.name ?? "coordinator"] ?? []
        return VStack(spacing: 0) {
            if let m = member {
                HStack(spacing: 10) {
                    Text("@\(m.name)")
                        .font(.system(size: 13.5, weight: .bold, design: .monospaced))
                        .foregroundColor(memberColor(m.name))
                    Text(m.role)
                        .font(.system(size: 12))
                        .foregroundColor(ApexTheme.textSecondary)
                    StatusPill(text: m.memberState.label, dotColor: m.memberState.color, subtle: true)
                    Spacer()
                    Text("\(m.model) · \(m.workspace_mode == "share" ? "\(L("rama", "branch")) \(m.branch)" : L("workspace compartido", "shared workspace"))")
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundColor(ApexTheme.textMuted)
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 9)
                .background(ApexTheme.surface2)
                Divider().background(ApexTheme.hairline)
            }

            ScrollView {
                LazyVStack(alignment: .leading, spacing: 8) {
                    if logs.isEmpty {
                        Text(L("Sin eventos todavía para este agente. Los turnos, pensamientos y llamadas de herramientas aparecerán aquí en tiempo real.", "No events yet for this agent. Turns, thoughts, and tool calls will stream here in real time."))
                            .font(.system(size: 12))
                            .foregroundColor(ApexTheme.textMuted)
                            .padding(16)
                    } else {
                        ForEach(logs) { entry in
                            VStack(alignment: .leading, spacing: 4) {
                                Text(entry.title)
                                    .font(.system(size: 11, weight: .bold, design: .monospaced))
                                    .foregroundColor(entry.kind == .error ? ApexTheme.err : (entry.kind == .tool ? ApexTheme.ok : (entry.kind == .thought ? ApexTheme.textMuted : ApexTheme.accentBright)))
                                Text(entry.body)
                                    .font(.system(size: entry.kind == .tool ? 11 : 12, design: entry.kind == .tool ? .monospaced : .default))
                                    .foregroundColor(entry.kind == .thought ? ApexTheme.textSecondary : ApexTheme.textPrimary)
                                    .textSelection(.enabled)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                            .padding(10)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(
                                RoundedRectangle(cornerRadius: 8)
                                    .fill(ApexTheme.surface2)
                                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(ApexTheme.hairline, lineWidth: 1))
                            )
                        }
                    }
                }
                .padding(14)
            }
        }
    }

    // MARK: - Right Live Preview Pane

    private func swarmPreviewPane(_ active: SwarmSessionModel) -> some View {
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                Image(systemName: "play.rectangle.fill")
                    .foregroundColor(ApexTheme.accent)
                Text(swarm.activePreviewArtifact?.title ?? L("Vista Previa del Swarm", "Swarm Live Preview"))
                    .font(.system(size: 12, weight: .bold))
                    .foregroundColor(ApexTheme.textPrimary)
                if let v = swarm.activePreviewArtifact?.version {
                    Text("v\(v)")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundColor(ApexTheme.accentBright)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 1)
                        .background(Capsule().fill(ApexTheme.accentSoft))
                }
                Spacer()
                if !previewErrors.isEmpty {
                    Button(action: { showPreviewErrorsPopover.toggle() }) {
                        HStack(spacing: 4) {
                            Circle().fill(ApexTheme.err).frame(width: 6, height: 6)
                            Text("\(previewErrors.count) err")
                                .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                                .foregroundColor(ApexTheme.err)
                        }
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2.5)
                        .background(
                            Capsule()
                                .fill(ApexTheme.err.opacity(0.14))
                                .overlay(Capsule().stroke(ApexTheme.err.opacity(0.45), lineWidth: 1))
                        )
                    }
                    .buttonStyle(.plain)
                    .help(L("Ver errores de ejecución JS de la Vista Previa", "View preview JS runtime errors"))
                    .popover(isPresented: $showPreviewErrorsPopover, arrowEdge: .bottom) {
                        VStack(alignment: .leading, spacing: 8) {
                            HStack {
                                Text(L("Errores JS en Vista Previa (\(previewErrors.count))", "Preview JS Errors (\(previewErrors.count))"))
                                    .font(.system(size: 12, weight: .bold))
                                    .foregroundColor(ApexTheme.textPrimary)
                                Spacer()
                                Button(L("Limpiar", "Clear")) {
                                    previewErrors = []
                                    showPreviewErrorsPopover = false
                                }
                                .font(.system(size: 11))
                                .buttonStyle(.plain)
                                .foregroundColor(ApexTheme.accent)
                            }
                            Divider().background(ApexTheme.hairline)
                            ScrollView {
                                LazyVStack(alignment: .leading, spacing: 6) {
                                    ForEach(Array(previewErrors.enumerated()), id: \.offset) { idx, err in
                                        HStack(alignment: .top, spacing: 6) {
                                            Text("#\(idx + 1)")
                                                .font(.system(size: 10, weight: .bold, design: .monospaced))
                                                .foregroundColor(ApexTheme.err)
                                            Text(err)
                                                .font(.system(size: 11, design: .monospaced))
                                                .foregroundColor(ApexTheme.textPrimary)
                                                .textSelection(.enabled)
                                                .fixedSize(horizontal: false, vertical: true)
                                        }
                                    }
                                }
                            }
                            .frame(maxHeight: 220)
                        }
                        .padding(12)
                        .frame(width: 420)
                        .background(ApexTheme.surface1)
                    }
                }
                Button(action: {
                    previewErrors = []
                    previewReloadToken = UUID()
                }) {
                    Image(systemName: "arrow.clockwise")
                }
                .buttonStyle(.borderless)
                .help(L("Recargar vista previa", "Reload preview"))

                if swarm.activePreviewArtifact != nil {
                    Button(action: captureLivePreviewSnapshot) {
                        Image(systemName: "camera")
                    }
                    .buttonStyle(.borderless)
                    .help(L("Guardar captura en la Línea de Tiempo del Swarm", "Save screenshot to Swarm Timeline"))
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(ApexTheme.surface1)

            Divider().background(ApexTheme.hairline)

            if let art = swarm.activePreviewArtifact {
                let html = art.kind == .svg
                    ? "<!DOCTYPE html><html><body style='margin:0;background:#0e1018;display:flex;align-items:center;justify-content:center;height:100vh'>\(art.code)</body></html>"
                    : art.code
                ApexWebView(
                    htmlContent: html,
                    reloadToken: previewReloadToken,
                    runtimeErrors: $previewErrors,
                    onConsole: { _ in },
                    onFPS: { _ in },
                    onDidFinishLoad: {
                        if pendingSnapshotCapture {
                            pendingSnapshotCapture = false
                            DispatchQueue.main.asyncAfter(deadline: .now() + 0.35) {
                                performPreviewSnapshotCapture()
                            }
                        }
                    },
                    snapshotBox: previewSnapshotBox
                )
                .id(art.id)
            } else {
                VStack(spacing: 10) {
                    Spacer()
                    Image(systemName: "cube.transparent")
                        .font(.system(size: 32))
                        .foregroundColor(ApexTheme.textMuted)
                    Text(L("Sin artefacto HTML/SVG aún en el workspace del Swarm", "No HTML/SVG artifact yet in the Swarm workspace"))
                        .font(.system(size: 12.5, weight: .semibold))
                        .foregroundColor(ApexTheme.textSecondary)
                    Text(L("En cuanto los agentes escriban o fusionen `index.html`, se renderizará aquí en vivo bajo la CSP del Studio.", "As soon as agents write or merge `index.html`, it will render live here under the Studio CSP."))
                        .font(.system(size: 11.5))
                        .foregroundColor(ApexTheme.textMuted)
                        .multilineTextAlignment(.center)
                        .frame(maxWidth: 280)
                    Spacer()
                }
                .padding(20)
            }
        }
        .background(ApexTheme.surface0)
    }

    // MARK: - Empty State & Launcher Modal

    private var emptyLauncherView: some View {
        VStack(spacing: 20) {
            Spacer()
            Image(systemName: "person.3.sequence.fill")
                .font(.system(size: 46))
                .foregroundColor(ApexTheme.accentBright)
            VStack(spacing: 6) {
                Text(L("Swarm Multi-Agente (OMP v19.4 + ApexSwarm)", "Multi-Agent Swarm (OMP v19.4 + ApexSwarm)"))
                    .font(.system(size: 22, weight: .bold))
                    .foregroundColor(ApexTheme.textPrimary)
                Text(L(
                    "Lanza un coordinador y varios agentes especializados trabajando en paralelo sobre git worktrees aislados, con tablón compartido (@menciones), grupos de trabajo y vista previa en vivo.",
                    "Launch a coordinator and specialized agents working in parallel on isolated git worktrees, with a shared message board (@mentions), work groups, and live preview."
                ))
                    .font(.system(size: 13))
                    .foregroundColor(ApexTheme.textSecondary)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 540)
            }

            HStack(spacing: 10) {
                TextField(L("/swarm Describe el proyecto complejo que quieres que ejecute el equipo…", "/swarm Describe the complex project you want the team to build…"), text: $newGoalDraft, axis: .vertical)
                    .textFieldStyle(.plain)
                    .font(.system(size: 13))
                    .foregroundColor(ApexTheme.textPrimary)
                    .lineLimit(1...4)
                    .padding(12)
                    .background(
                        RoundedRectangle(cornerRadius: 11)
                            .fill(ApexTheme.surface2)
                            .overlay(RoundedRectangle(cornerRadius: 11).stroke(ApexTheme.accentBorder, lineWidth: 1))
                    )
                    .onSubmit(launchFromDraft)

                Button(action: launchFromDraft) {
                    Label(swarm.isStarting ? L("Iniciando…", "Starting…") : L("Lanzar Swarm", "Launch Swarm"), systemImage: "bolt.fill")
                        .font(.system(size: 12.5, weight: .bold))
                }
                .buttonStyle(.borderedProminent)
                .tint(ApexTheme.accent)
                .controlSize(.large)
                .disabled(newGoalDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || swarm.isStarting)
            }
            .frame(maxWidth: 680)

            LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 10) {
                ForEach(swarmTemplates, id: \.1) { icon, title, prompt in
                    Button(action: {
                        swarm.launchSwarm(goal: prompt)
                    }) {
                        HStack(alignment: .top, spacing: 10) {
                            Image(systemName: icon)
                                .foregroundColor(ApexTheme.accent)
                                .font(.system(size: 15))
                                .frame(width: 22)
                            VStack(alignment: .leading, spacing: 3) {
                                Text(title)
                                    .font(.system(size: 12.5, weight: .semibold))
                                    .foregroundColor(ApexTheme.textPrimary)
                                Text(prompt)
                                    .font(.system(size: 11))
                                    .foregroundColor(ApexTheme.textMuted)
                                    .lineLimit(2)
                            }
                            Spacer(minLength: 0)
                        }
                        .padding(12)
                        .background(
                            RoundedRectangle(cornerRadius: 10)
                                .fill(ApexTheme.surface2)
                                .overlay(RoundedRectangle(cornerRadius: 10).stroke(ApexTheme.hairline, lineWidth: 1))
                        )
                    }
                    .buttonStyle(.plain)
                    .disabled(swarm.isStarting)
                }
            }
            .frame(maxWidth: 680)
            Spacer()
        }
        .padding(24)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var newSwarmModal: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text(L("Lanzar Nuevo Swarm (/swarm)", "Launch New Swarm (/swarm)"))
                .font(.system(size: 16, weight: .bold))
                .foregroundColor(ApexTheme.textPrimary)
            Text(L(
                "Describe el objetivo completo. El coordinador dividirá las tareas en paralelo entre agentes \(swarm.preferredBackend == .omp ? "OMP v19.4" : "OpenCode v2").",
                "Describe the complete goal. The coordinator will split tasks in parallel across \(swarm.preferredBackend == .omp ? "OMP v19.4" : "OpenCode v2") agents."
            ))
                .font(.system(size: 12))
                .foregroundColor(ApexTheme.textSecondary)
            TextEditor(text: $modalGoalDraft)
                .font(.system(size: 13))
                .frame(height: 130)
                .padding(6)
                .background(RoundedRectangle(cornerRadius: 8).fill(ApexTheme.surface2))
            HStack {
                Spacer()
                Button(L("Cancelar", "Cancel")) { showNewSwarmSheet = false }
                    .buttonStyle(.bordered)
                Button(swarm.isStarting ? L("Iniciando…", "Starting…") : L("Lanzar Swarm", "Launch Swarm")) {
                    let g = sanitizeSwarmGoal(modalGoalDraft)
                    guard !g.isEmpty else { return }
                    modalGoalDraft = ""
                    showNewSwarmSheet = false
                    swarm.launchSwarm(goal: g)
                }
                .buttonStyle(.borderedProminent)
                .tint(ApexTheme.accent)
                .disabled(sanitizeSwarmGoal(modalGoalDraft).isEmpty || swarm.isStarting)
            }
        }
        .padding(20)
        .frame(width: 520)
        .background(ApexTheme.surface1)
    }

    private var addWorkerModal: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(L("Abrir Agente Paralelo", "Spawn Parallel Agent"))
                .font(.system(size: 16, weight: .bold))
                .foregroundColor(ApexTheme.textPrimary)
            Text(L(
                "Lanza un nuevo worker paralelo en el Swarm activo (con git worktree aislado si eliges `share`).",
                "Launch a new parallel worker in the active Swarm (using an isolated git worktree if you choose `share`)."
            ))
                .font(.system(size: 12))
                .foregroundColor(ApexTheme.textSecondary)

            HStack(spacing: 10) {
                TextField(L("Nombre (ej. mod-kyc)", "Name (e.g. mod-kyc)"), text: $addWorkerName)
                    .textFieldStyle(.roundedBorder)
                TextField(L("Rol (ej. Módulo KYC/AML)", "Role (e.g. KYC/AML Module)"), text: $addWorkerRole)
                    .textFieldStyle(.roundedBorder)
            }

            HStack(spacing: 12) {
                Picker(L("Modelo", "Model"), selection: $addWorkerModel) {
                    Text("apex-swarm-auto").tag("apex-swarm-auto")
                    Text("apex-swarm-max").tag("apex-swarm-max")
                    Text("apex-swarm-fast").tag("apex-swarm-fast")
                }
                .pickerStyle(.menu)

                Picker("Workspace", selection: $addWorkerWorkspace) {
                    Text(L("Worktree aislado (share)", "Isolated worktree (share)")).tag("share")
                    Text(L("Compartido (inherit)", "Shared (inherit)")).tag("inherit")
                }
                .pickerStyle(.menu)
            }

            Text(L("Asignación (brief):", "Assignment (brief):"))
                .font(.system(size: 11.5, weight: .semibold))
                .foregroundColor(ApexTheme.textSecondary)
            TextEditor(text: $addWorkerBrief)
                .font(.system(size: 12.5))
                .frame(height: 110)
                .padding(6)
                .background(RoundedRectangle(cornerRadius: 8).fill(ApexTheme.surface2))

            HStack {
                Spacer()
                Button(L("Cancelar", "Cancel")) { showAddWorkerSheet = false }
                    .buttonStyle(.bordered)
                Button(L("Abrir Agente", "Spawn Agent")) {
                    swarm.addWorkerManual(
                        name: addWorkerName,
                        role: addWorkerRole,
                        model: addWorkerModel,
                        workspaceMode: addWorkerWorkspace,
                        brief: addWorkerBrief
                    )
                    showAddWorkerSheet = false
                }
                .buttonStyle(.borderedProminent)
                .tint(ApexTheme.accent)
                .disabled(
                    addWorkerName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                        || addWorkerBrief.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                )
            }
        }
        .padding(20)
        .frame(width: 500)
        .background(ApexTheme.surface1)
    }

    private func snapshotModal(_ snap: SwarmTimelineSnapshot) -> some View {
        VStack(spacing: 12) {
            HStack {
                Text(snap.caption)
                    .font(.system(size: 14, weight: .bold))
                Spacer()
                Button(L("Cerrar", "Close")) { zoomedSnapshot = nil }
                    .buttonStyle(.borderedProminent)
            }
            if let nsImg = NSImage(contentsOfFile: snap.image_path) {
                Image(nsImage: nsImg)
                    .resizable()
                    .aspectRatio(contentMode: .fit)
                    .frame(maxWidth: 960, maxHeight: 620)
            }
        }
        .padding(16)
        .background(ApexTheme.surface1)
    }

    // MARK: - Helpers

    private func sanitizeSwarmGoal(_ raw: String) -> String {
        var g = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if g.lowercased().hasPrefix("/swarm ") {
            g = String(g.dropFirst(7)).trimmingCharacters(in: .whitespacesAndNewlines)
        } else if g.lowercased() == "/swarm" {
            g = ""
        }
        return g
    }

    private func launchFromDraft() {
        let g = sanitizeSwarmGoal(newGoalDraft)
        guard !g.isEmpty, !swarm.isStarting else { return }
        newGoalDraft = ""
        swarm.launchSwarm(goal: g)
    }

    private func submitBoardPost() {
        let txt = boardInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !txt.isEmpty else { return }
        boardInput = ""
        swarm.sendUserBoardMessage(txt, to: boardTarget)
    }

    private func captureLivePreviewSnapshot() {
        guard swarm.activePreviewArtifact != nil else { return }
        if !showPreviewPane {
            pendingSnapshotCapture = true
            showPreviewPane = true
            return
        }
        if previewSnapshotBox.capturePNG != nil {
            performPreviewSnapshotCapture()
        } else {
            pendingSnapshotCapture = true
        }
    }

    private func performPreviewSnapshotCapture() {
        previewSnapshotBox.capturePNG? { b64 in
            guard let b64, let data = Data(base64Encoded: b64) else { return }
            let ver = swarm.activePreviewArtifact?.version ?? 1
            swarm.recordSnapshotFromPNG(data: data, caption: L("Vista previa v\(ver)", "Preview v\(ver)"))
        }
    }

    private func metricPill(label: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(label)
                .font(.system(size: 10))
                .foregroundColor(ApexTheme.textMuted)
            Text(value)
                .font(.system(size: 13, weight: .bold, design: .monospaced))
                .foregroundColor(ApexTheme.textPrimary)
        }
    }

    private func memberColor(_ name: String) -> Color {
        switch name.lowercased() {
        case "coordinator": return ApexTheme.accentBright
        case "user": return ApexTheme.ok
        case "system": return ApexTheme.textMuted
        default:
            let palette: [Color] = [
                Color(red: 0.65, green: 0.55, blue: 0.98),
                Color(red: 0.96, green: 0.65, blue: 0.25),
                Color(red: 0.28, green: 0.85, blue: 0.78),
                Color(red: 0.95, green: 0.45, blue: 0.68),
                Color(red: 0.55, green: 0.85, blue: 0.35),
            ]
            var hash: UInt64 = 0xcbf29ce484222325
            for b in name.lowercased().utf8 {
                hash ^= UInt64(b)
                hash = hash &* 0x100000001b3
            }
            return palette[Int(hash % UInt64(palette.count))]
        }
    }
}

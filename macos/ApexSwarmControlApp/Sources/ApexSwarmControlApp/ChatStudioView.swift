import AppKit
import SwiftUI
import UniformTypeIdentifiers

private struct ChatScrollBottomMaxYKey: PreferenceKey {
    static let defaultValue: CGFloat = 0
    static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) {
        value = nextValue()
    }
}

struct ChatStudioView: View {
    @ObservedObject var controller: StackController
    @ObservedObject private var l10n = AppLocalization.shared
    @State private var draftPrompt: String = ""
    @State private var showSessionsDrawer: Bool = false
    @State private var showProjectsSheet: Bool = false
    @StateObject private var voiceDictation = VoiceDictationManager()
    @State private var stickToBottom: Bool = true
    @State private var waitBus = BlandibluInteractionBus()

    private var starterPrompts: [(String, String, String)] {
        [
            (
                "gamecontroller",
                L("Tetris Espacial", "Space Tetris"),
                L(
                    "Crea un juego de Tetris con inspiracion espacial, con planetas orbitando y galaxias con cientos de estrellas rotando en el fondo",
                    "Build a space-themed Tetris game with orbiting planets and rotating starfield galaxies in the background"
                )
            ),
            (
                "chart.xyaxis.line",
                L("Panel Interactivo", "Interactive Dashboard"),
                L(
                    "Crea un panel interactivo en HTML5 con graficos animados en tiempo real para monitorizar energia solar y baterias",
                    "Create an interactive HTML5 dashboard with live animated charts monitoring solar energy and batteries"
                )
            ),
            (
                "chevron.left.forwardslash.chevron.right",
                L("Algoritmo Python", "Python Algorithm"),
                L(
                    "Implementa en Python 3 un algoritmo de flujo maximo de coste minimo con auto-tests ejecutables y explicacion clara",
                    "Implement a min-cost max-flow algorithm in Python 3 with runnable self-tests and a clear explanation"
                )
            ),
            (
                "waveform",
                L("Sintetizador Web", "Web Synthesizer"),
                L(
                    "Crea una aplicacion web de sintetizador musical con teclado interactivo, visualizador de onda en Canvas y controles de audio",
                    "Build a web music synthesizer app with an interactive keyboard, Canvas waveform visualizer, and audio controls"
                )
            ),
        ]
    }

    var body: some View {
        VStack(spacing: 0) {
            unifiedHeroRibbon
            Divider().background(ApexTheme.hairline)
            HSplitView {
                chatPane
                    .frame(minWidth: 380, idealWidth: controller.showStudioPane ? 480 : 960, maxWidth: .infinity)
                if controller.showStudioPane {
                    LiveArtifactPane(controller: controller, interactionBus: waitBus)
                        .frame(minWidth: 440, idealWidth: 640, maxWidth: .infinity)
                }
            }
            .overlay {
                StudioWaitOverlay(
                    controller: controller,
                    telemetry: controller.telemetry,
                    bus: waitBus
                )
            }
        }
        .background(ApexTheme.surface0)
        .sheet(isPresented: $showProjectsSheet) {
            ProjectsSheetView(controller: controller)
        }
    }

    // MARK: - Unified Telemetry Strip (Single-System View)

    private var unifiedHeroRibbon: some View {
        HStack(spacing: 12) {
            Button(action: { showSessionsDrawer.toggle() }) {
                Image(systemName: "sidebar.left")
                    .foregroundColor(ApexTheme.textSecondary)
            }
            .buttonStyle(.plain)
            .help(L("Conversaciones guardadas", "Saved conversations"))

            Button(action: { controller.newSession() }) {
                HStack(spacing: 4) {
                    Image(systemName: "square.and.pencil")
                    Text(L("Nuevo", "New"))
                }
                .font(.system(size: 11, weight: .semibold))
                .foregroundColor(ApexTheme.textSecondary)
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .disabled(controller.isGenerating)
            .help(L("Iniciar nueva conversación sin contexto anterior", "Start a new conversation without prior context"))

            Button(action: { showProjectsSheet = true }) {
                HStack(spacing: 5) {
                    if let proj = controller.activeProject {
                        Circle()
                            .fill(Color(apexHex: proj.color))
                            .frame(width: 8, height: 8)
                        Text(proj.name)
                            .lineLimit(1)
                    } else {
                        Image(systemName: "folder")
                        Text(L("Proyectos", "Projects"))
                    }
                }
                .font(.system(size: 11, weight: .semibold))
                .foregroundColor(controller.activeProject != nil ? ApexTheme.accentBright : ApexTheme.textSecondary)
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .help(L("Seleccionar proyecto o gestionar notas del proyecto", "Select project or manage project notes"))

            ChatTelemetryRibbon(telemetry: controller.telemetry, isGenerating: controller.isGenerating)

            Spacer()

            Button(action: { controller.researchModeEnabled.toggle() }) {
                HStack(spacing: 5) {
                    Image(systemName: controller.researchModeEnabled ? "magnifyingglass.circle.fill" : "magnifyingglass.circle")
                    Text(L("Investigación", "Research"))
                }
                .font(.system(size: 11.5, weight: .semibold))
            }
            .buttonStyle(.bordered)
            .tint(controller.researchModeEnabled ? ApexTheme.accent : ApexTheme.textSecondary)
            .help(L(
                "Activar pipeline de Investigación Profunda (descomposición en ejes, análisis paralelo Zero-Copy KV y síntesis verificada sin URLs inventadas)",
                "Enable Deep Research pipeline (axis decomposition, parallel Zero-Copy KV analysis, and verified synthesis without hallucinated URLs)"
            ))

            Button(action: { controller.showStudioPane.toggle() }) {
                HStack(spacing: 5) {
                    Image(systemName: controller.showStudioPane ? "rectangle.righthalf.inset.filled" : "rectangle.split.2x1")
                    Text(L("Vista Previa", "Preview"))
                }
                .font(.system(size: 11.5, weight: .semibold))
            }
            .buttonStyle(.bordered)
            .tint(controller.showStudioPane ? ApexTheme.accent : ApexTheme.textSecondary)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .background(ApexTheme.surface1)
    }

    // MARK: - Chat Pane

    private var chatPane: some View {
        ZStack(alignment: .leading) {
            VStack(spacing: 0) {
                GeometryReader { chatGeo in
                    Group {
                        if controller.currentSession.messages.isEmpty {
                            WelcomeEmptyOrWaitSpace(
                                controller: controller,
                                telemetry: controller.telemetry,
                                bus: waitBus
                            ) {
                                welcomeEmptyView
                            }
                        } else {
                            let bottomRunway: CGFloat = controller.isGenerating
                                ? max(220, min(chatGeo.size.height * 0.44, 340))
                                : 16
                            ScrollViewReader { proxy in
                                ZStack(alignment: .bottomTrailing) {
                                    ScrollView {
                                        VStack(spacing: 0) {
                                            VStack(alignment: .leading, spacing: 14) {
                                                ForEach(controller.currentSession.messages) { msg in
                                                    ChatMessageCard(msg: msg, controller: controller)
                                                        .id(msg.id)
                                                }
                                            }
                                            .padding(16)

                                            StudioEmptySpaceSensor(slot: .chatEmpty, bus: waitBus)
                                                .frame(
                                                    maxWidth: .infinity,
                                                    minHeight: bottomRunway,
                                                    maxHeight: controller.isGenerating ? .infinity : bottomRunway
                                                )
                                                .background(
                                                    GeometryReader { anchorGeo in
                                                        Color.clear.preference(
                                                            key: ChatScrollBottomMaxYKey.self,
                                                            value: anchorGeo.frame(in: .named("chatScrollArea")).maxY
                                                        )
                                                    }
                                                )
                                                .id("chat-empty-wait-slot")
                                        }
                                        .frame(minHeight: chatGeo.size.height, alignment: .top)
                                    }
                                    .coordinateSpace(name: "chatScrollArea")
                                    .onPreferenceChange(ChatScrollBottomMaxYKey.self) { maxY in
                                        let distanceFromBottom = maxY - chatGeo.size.height
                                        let nearBottom = distanceFromBottom <= 96
                                        if stickToBottom != nearBottom {
                                            stickToBottom = nearBottom
                                        }
                                    }
                                    .onAppear {
                                        stickToBottom = true
                                        proxy.scrollTo("chat-empty-wait-slot", anchor: .bottom)
                                    }
                                    .onChange(of: controller.currentSessionId) { _, _ in
                                        stickToBottom = true
                                        DispatchQueue.main.async {
                                            proxy.scrollTo("chat-empty-wait-slot", anchor: .bottom)
                                        }
                                    }
                                    .onChange(of: controller.currentSession.messages.count) { _, _ in
                                        stickToBottom = true
                                        withAnimation(.easeOut(duration: 0.22)) {
                                            proxy.scrollTo("chat-empty-wait-slot", anchor: .bottom)
                                        }
                                    }
                                    .onChange(of: controller.currentSession.messages.last?.content) { _, _ in
                                        if stickToBottom {
                                            proxy.scrollTo("chat-empty-wait-slot", anchor: .bottom)
                                        }
                                    }
                                    .onChange(of: controller.currentSession.messages.last?.deliberation.count) { _, _ in
                                        if stickToBottom {
                                            withAnimation(.easeOut(duration: 0.18)) {
                                                proxy.scrollTo("chat-empty-wait-slot", anchor: .bottom)
                                            }
                                        }
                                    }
                                    .onChange(of: controller.isGenerating) { _, generating in
                                        if generating {
                                            stickToBottom = true
                                            withAnimation(.easeOut(duration: 0.22)) {
                                                proxy.scrollTo("chat-empty-wait-slot", anchor: .bottom)
                                            }
                                        }
                                    }

                                    if !stickToBottom {
                                        Button(action: {
                                            stickToBottom = true
                                            withAnimation(.easeOut(duration: 0.22)) {
                                                proxy.scrollTo("chat-empty-wait-slot", anchor: .bottom)
                                            }
                                        }) {
                                            HStack(spacing: 4) {
                                                Image(systemName: "arrow.down")
                                                    .font(.system(size: 10, weight: .bold))
                                                Text(L("Ir al final", "Jump to bottom"))
                                                    .font(.system(size: 11, weight: .semibold))
                                            }
                                            .foregroundColor(ApexTheme.textPrimary)
                                            .padding(.horizontal, 10)
                                            .padding(.vertical, 6)
                                            .background(
                                                Capsule()
                                                    .fill(ApexTheme.surface3.opacity(0.95))
                                                    .overlay(Capsule().stroke(ApexTheme.accentBorder, lineWidth: 1))
                                                    .shadow(color: Color.black.opacity(0.35), radius: 6)
                                            )
                                        }
                                        .buttonStyle(.plain)
                                        .padding(12)
                                        .transition(.opacity)
                                    }
                                }
                            }
                        }
                    }
                    .background(BlandibluAnchorView(slot: .chatViewport, bus: waitBus))
                }
                if let firstCap = controller.lastCapturedMemories.first {
                    HStack(spacing: 8) {
                        Text("🧠")
                            .font(.system(size: 12))
                        Text(L("Recordado:", "Remembered:"))
                            .font(.system(size: 11.5, weight: .semibold))
                            .foregroundColor(ApexTheme.accentBright)
                        Text(firstCap.text)
                            .font(.system(size: 11.5))
                            .foregroundColor(ApexTheme.textPrimary)
                            .lineLimit(1)
                        Spacer()
                        Button(L("Deshacer", "Undo")) {
                            controller.undoCapturedMemory(firstCap)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.mini)
                        Button(action: { controller.lastCapturedMemories = [] }) {
                            Image(systemName: "xmark")
                                .font(.system(size: 10))
                                .foregroundColor(ApexTheme.textMuted)
                        }
                        .buttonStyle(.plain)
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 6)
                    .background(ApexTheme.surface2)
                }
                Divider().background(ApexTheme.hairline)
                composerBar
            }

            if showSessionsDrawer {
                Color.black.opacity(0.32)
                    .ignoresSafeArea()
                    .onTapGesture {
                        withAnimation(.easeInOut(duration: 0.18)) {
                            showSessionsDrawer = false
                        }
                    }
                HStack(spacing: 0) {
                    sessionsSidebar
                    Divider().background(ApexTheme.hairlineStrong)
                }
                .shadow(color: Color.black.opacity(0.45), radius: 14, x: 4, y: 0)
                .transition(.move(edge: .leading))
            }
        }
        .animation(.easeInOut(duration: 0.18), value: showSessionsDrawer)
    }

    private var sessionsSidebar: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text(L("Conversaciones", "Conversations"))
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundColor(ApexTheme.textSecondary)
                Spacer()
                if controller.sessions.count > 1 {
                    Button(action: { controller.deleteAllOtherSessions() }) {
                        Image(systemName: "trash")
                            .font(.system(size: 11))
                            .foregroundColor(ApexTheme.textMuted)
                    }
                    .buttonStyle(.plain)
                    .disabled(controller.isGenerating)
                    .help(L("Borrar todas las conversaciones excepto la actual", "Delete all conversations except the current one"))
                }
                Button(action: { controller.newSession() }) {
                    Image(systemName: "plus.circle.fill")
                        .foregroundColor(ApexTheme.accent)
                }
                .buttonStyle(.plain)
                .disabled(controller.isGenerating)
                .help(L("Nueva conversación", "New conversation"))
            }
            .padding(.horizontal, 10)
            .padding(.top, 10)

            if !controller.projects.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    Button(action: { controller.selectProject(nil) }) {
                        HStack(spacing: 6) {
                            Image(systemName: "tray.full")
                                .font(.system(size: 10.5))
                                .foregroundColor(ApexTheme.textMuted)
                            Text(L("Todos", "All"))
                                .font(.system(size: 11.5, weight: controller.activeProjectId == nil ? .semibold : .regular))
                                .foregroundColor(controller.activeProjectId == nil ? ApexTheme.textPrimary : ApexTheme.textSecondary)
                            Spacer()
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(RoundedRectangle(cornerRadius: 7).fill(controller.activeProjectId == nil ? ApexTheme.accentSoft : Color.clear))
                    }
                    .buttonStyle(.plain)
                    .padding(.horizontal, 6)

                    ForEach(controller.projects) { proj in
                        Button(action: { controller.selectProject(proj.id) }) {
                            HStack(spacing: 6) {
                                Circle()
                                    .fill(Color(apexHex: proj.color))
                                    .frame(width: 8, height: 8)
                                Text(proj.name)
                                    .font(.system(size: 11.5, weight: controller.activeProjectId == proj.id ? .semibold : .regular))
                                    .foregroundColor(controller.activeProjectId == proj.id ? ApexTheme.textPrimary : ApexTheme.textSecondary)
                                    .lineLimit(1)
                                Spacer()
                            }
                            .padding(.horizontal, 10)
                            .padding(.vertical, 5)
                            .background(RoundedRectangle(cornerRadius: 7).fill(controller.activeProjectId == proj.id ? ApexTheme.accentSoft : Color.clear))
                        }
                        .buttonStyle(.plain)
                        .padding(.horizontal, 6)
                    }
                    Divider().background(ApexTheme.hairline).padding(.vertical, 4)
                }
            }

            ScrollView {
                LazyVStack(alignment: .leading, spacing: 4) {
                    ForEach(controller.filteredSessions) { s in
                        HStack(spacing: 4) {
                            Button(action: {
                                controller.selectSession(s.id)
                                showSessionsDrawer = false
                            }) {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(s.title)
                                        .font(.system(size: 11.5, weight: s.id == controller.currentSessionId ? .semibold : .regular))
                                        .foregroundColor(s.id == controller.currentSessionId ? ApexTheme.textPrimary : ApexTheme.textSecondary)
                                        .lineLimit(1)
                                    Text("\(s.messages.count) \(L("mensajes", "messages")) · \(s.artifacts.count) \(L("vistas", "views"))")
                                        .font(.system(size: 10))
                                        .foregroundColor(ApexTheme.textMuted)
                                }
                                .frame(maxWidth: .infinity, alignment: .leading)
                            }
                            .buttonStyle(.plain)

                            Button(action: { controller.deleteSession(s.id) }) {
                                Image(systemName: "trash")
                                    .font(.system(size: 10.5))
                                    .foregroundColor(ApexTheme.textMuted)
                                    .padding(4)
                            }
                            .buttonStyle(.plain)
                            .disabled(controller.isGenerating && s.id == controller.currentSessionId)
                            .help(L("Eliminar esta conversación", "Delete this conversation"))
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 7)
                        .background(
                            RoundedRectangle(cornerRadius: 8)
                                .fill(s.id == controller.currentSessionId ? ApexTheme.accentSoft : Color.clear)
                        )
                        .contextMenu {
                            Button(role: .destructive) {
                                controller.deleteSession(s.id)
                            } label: {
                                Label(L("Eliminar conversación", "Delete conversation"), systemImage: "trash")
                            }
                        }
                    }
                }
                .padding(.horizontal, 6)
            }
        }
        .frame(width: 215)
        .background(ApexTheme.surface1)
    }

    private var welcomeEmptyView: some View {
        VStack(spacing: 18) {
            Spacer()
            ApexLogoMark(size: 62)
            VStack(spacing: 6) {
                Text("ApexSwarm Control")
                    .font(.system(size: 24, weight: .bold))
                    .foregroundColor(ApexTheme.textPrimary)
                Text(L(
                    "Estudio local de inteligencia artificial en Apple Silicon.\nDiseña, ejecuta y previsualiza juegos, aplicaciones web y código directamente desde esta conversación.",
                    "Local AI studio running on Apple Silicon.\nDesign, run, and preview games, web apps, and code directly from this conversation."
                ))
                    .font(.system(size: 13))
                    .foregroundColor(ApexTheme.textSecondary)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 480)
            }

            LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 10) {
                ForEach(starterPrompts, id: \.1) { icon, title, prompt in
                    Button(action: { controller.sendPrompt(prompt) }) {
                        HStack(alignment: .top, spacing: 10) {
                            Image(systemName: icon)
                                .foregroundColor(ApexTheme.accent)
                                .font(.system(size: 14))
                                .frame(width: 20)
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
                }
            }
            .frame(maxWidth: 580)
            Spacer()
        }
        .padding(24)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var composerBar: some View {
        VStack(spacing: 8) {
            HStack(spacing: 8) {
                HStack(spacing: 2) {
                    let isFast = controller.selectedMode == .fast
                    Button(action: {
                        controller.selectedMode = .fast
                    }) {
                        HStack(spacing: 4) {
                            Image(systemName: "bolt.fill")
                                .font(.system(size: 9.5, weight: .semibold))
                            Text(L("Rápido", "Fast"))
                                .font(.system(size: 10.5, weight: isFast ? .bold : .medium))
                        }
                        .foregroundColor(isFast ? .white : ApexTheme.textSecondary)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3.5)
                        .background(Capsule().fill(isFast ? ApexTheme.ok : Color.clear))
                    }
                    .buttonStyle(.plain)
                    .disabled(controller.isGenerating)
                    .help(L("Respuesta directa ultrarrápida en 1 carril (apex-swarm-fast)", "Ultra-fast single-lane direct response (apex-swarm-fast)"))

                    ForEach(ApexComputeDepth.allCases) { depth in
                        let isSelected = controller.selectedMode != .fast && controller.selectedComputeDepth == depth
                        let labelTitle: String = (depth == .balanced) ? L("Equilibrado", "Balanced") : depth.title
                        Button(action: {
                            controller.selectedMode = (depth == .ultra) ? .max : .auto
                            controller.selectedComputeDepth = depth
                        }) {
                            HStack(spacing: 4) {
                                Image(systemName: depth.iconName)
                                    .font(.system(size: 9.5, weight: .semibold))
                                Text(labelTitle)
                                    .font(.system(size: 10.5, weight: isSelected ? .bold : .medium))
                            }
                            .foregroundColor(isSelected ? .white : ApexTheme.textSecondary)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3.5)
                            .background(
                                Capsule()
                                    .fill(isSelected ? (depth == .ultra ? ApexTheme.warn : ApexTheme.accent) : Color.clear)
                            )
                        }
                        .buttonStyle(.plain)
                        .disabled(controller.isGenerating)
                        .help(depth.helpText)
                    }
                }
                .padding(2)
                .background(
                    Capsule()
                        .fill(ApexTheme.surface2)
                        .overlay(Capsule().stroke(ApexTheme.hairline, lineWidth: 1))
                )
                .fixedSize(horizontal: true, vertical: false)
                .layoutPriority(2)

                Spacer()

                if controller.effectiveHarnessBackend != .directApex {
                    Button(action: { controller.openActiveSessionWorkspaceInFinder() }) {
                        HStack(spacing: 4) {
                            Image(systemName: "folder")
                            Text("Workspace")
                        }
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundColor(ApexTheme.textSecondary)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.mini)
                    .help(L("Abrir la carpeta de trabajo viva (FSEvents) de esta sesión en Finder", "Open this session's live workspace folder (FSEvents) in Finder"))
                }
            }
            if let art = controller.activeArtifact {
                HStack(spacing: 8) {
                    Toggle(isOn: $controller.attachActiveArtifact) {
                        HStack(spacing: 5) {
                            Image(systemName: "arrow.triangle.2.circlepath")
                                .foregroundColor(controller.attachActiveArtifact ? ApexTheme.accent : ApexTheme.textMuted)
                            Text(L("Iterar sobre el artefacto actual", "Iterate on current artifact") + ": v\(art.version) (\(art.kind.label))\(art.harnessAction != nil ? " · ⚡ Studio Harness" : "")")
                                .font(.system(size: 11, weight: .medium))
                                .foregroundColor(controller.attachActiveArtifact ? ApexTheme.textPrimary : ApexTheme.textSecondary)
                            Text(L("· desmarcado = petición nueva", "· unchecked = new request"))
                                .font(.system(size: 10.5))
                                .foregroundColor(ApexTheme.textMuted)
                        }
                    }
                    .toggleStyle(.checkbox)
                    Spacer()
                }
            }

            if !controller.pendingImages.isEmpty || !controller.pendingDocuments.isEmpty || controller.isExtractingDocument {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        ForEach(Array(controller.pendingImages.enumerated()), id: \.offset) { idx, dataURL in
                            ZStack(alignment: .topTrailing) {
                                if let nsImg = StackController.decodeDataURLToNSImage(dataURL) {
                                    Image(nsImage: nsImg)
                                        .resizable()
                                        .aspectRatio(contentMode: .fill)
                                        .frame(width: 56, height: 56)
                                        .clipShape(RoundedRectangle(cornerRadius: 8))
                                        .overlay(RoundedRectangle(cornerRadius: 8).stroke(ApexTheme.accentBorder, lineWidth: 1))
                                }
                                Button(action: { controller.removePendingImage(at: idx) }) {
                                    Image(systemName: "xmark.circle.fill")
                                        .font(.system(size: 14))
                                        .foregroundColor(ApexTheme.textPrimary)
                                        .background(Circle().fill(ApexTheme.surface0))
                                }
                                .buttonStyle(.plain)
                                .offset(x: 4, y: -4)
                            }
                        }
                        ForEach(Array(controller.pendingDocuments.enumerated()), id: \.element.id) { idx, doc in
                            HStack(spacing: 7) {
                                Image(systemName: doc.sfSymbolName)
                                    .font(.system(size: 14))
                                    .foregroundColor(doc.kind == "pdf" ? ApexTheme.err : (doc.kind == "spreadsheet" ? ApexTheme.ok : (doc.kind == "presentation" ? ApexTheme.warn : ApexTheme.accent)))
                                VStack(alignment: .leading, spacing: 1) {
                                    Text(doc.filename)
                                        .font(.system(size: 11.5, weight: .semibold))
                                        .foregroundColor(ApexTheme.textPrimary)
                                        .lineLimit(1)
                                    Text([doc.badgeLabel, doc.metaSummary].filter { !$0.isEmpty }.joined(separator: " · "))
                                        .font(.system(size: 9.5, design: .monospaced))
                                        .foregroundColor(ApexTheme.textMuted)
                                        .lineLimit(1)
                                }
                                Button(action: { controller.removePendingDocument(at: idx) }) {
                                    Image(systemName: "xmark.circle.fill")
                                        .font(.system(size: 13))
                                        .foregroundColor(ApexTheme.textMuted)
                                }
                                .buttonStyle(.plain)
                            }
                            .padding(.horizontal, 9)
                            .padding(.vertical, 6)
                            .background(
                                RoundedRectangle(cornerRadius: 8)
                                    .fill(ApexTheme.surface2)
                                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(ApexTheme.accentBorder, lineWidth: 1))
                            )
                        }
                        if controller.isExtractingDocument {
                            HStack(spacing: 6) {
                                ProgressView().controlSize(.small)
                                Text(L("Extrayendo...", "Extracting..."))
                                    .font(.system(size: 11))
                                    .foregroundColor(ApexTheme.textSecondary)
                            }
                            .padding(.horizontal, 10)
                            .padding(.vertical, 6)
                            .background(RoundedRectangle(cornerRadius: 8).fill(ApexTheme.surface2))
                        }
                    }
                    .padding(.vertical, 2)
                }
            }

            if draftPrompt.trimmingCharacters(in: .whitespaces).hasPrefix("/") && !draftPrompt.contains(" ") {
                let query = draftPrompt.trimmingCharacters(in: .whitespaces).lowercased()
                let slashItems: [(String, String, String)] = [
                    ("/swarm", "person.3.sequence.fill", L("Lanzar Swarm multi-agente en paralelo (OMP v19.4 + Tablón estilo Antigravity)", "Launch parallel multi-agent Swarm (OMP v19.4 + shared board)")),
                    ("/research", "magnifyingglass.circle.fill", L("Investigación profunda multi-eje con búsqueda en vivo y citas verificadas", "Multi-axis deep research with live search and verified citations")),
                    ("/fast", "bolt.fill", L("Respuesta directa ultrarrápida en 1 carril", "Ultra-fast single-lane direct response")),
                ].filter { $0.0.hasPrefix(query) }
                if !slashItems.isEmpty {
                    VStack(alignment: .leading, spacing: 4) {
                        ForEach(slashItems, id: \.0) { cmd, icon, desc in
                            Button(action: {
                                draftPrompt = "\(cmd) "
                                if cmd == "/swarm" {
                                    controller.swarmModeEnabled = true
                                    controller.researchModeEnabled = false
                                } else if cmd == "/research" {
                                    controller.researchModeEnabled = true
                                    controller.swarmModeEnabled = false
                                } else if cmd == "/fast" {
                                    controller.selectedMode = .fast
                                    controller.researchModeEnabled = false
                                    controller.swarmModeEnabled = false
                                }
                            }) {
                                HStack(spacing: 8) {
                                    Image(systemName: icon)
                                        .font(.system(size: 12))
                                        .foregroundColor(cmd == "/swarm" ? ApexTheme.ok : ApexTheme.accentBright)
                                        .frame(width: 18)
                                    Text(cmd)
                                        .font(.system(size: 12, weight: .bold, design: .monospaced))
                                        .foregroundColor(ApexTheme.textPrimary)
                                    Text(desc)
                                        .font(.system(size: 11.5))
                                        .foregroundColor(ApexTheme.textSecondary)
                                        .lineLimit(1)
                                    Spacer()
                                }
                                .padding(.horizontal, 10)
                                .padding(.vertical, 6)
                                .background(RoundedRectangle(cornerRadius: 7).fill(ApexTheme.surface2))
                            }
                            .buttonStyle(.plain)
                        }
                    }
                    .padding(6)
                    .background(
                        RoundedRectangle(cornerRadius: 10)
                            .fill(ApexTheme.surface1)
                            .overlay(RoundedRectangle(cornerRadius: 10).stroke(ApexTheme.accentBorder, lineWidth: 1))
                    )
                }
            }

            HStack(alignment: .bottom, spacing: 10) {
                Button(action: { controller.pickAttachmentsFromPanel() }) {
                    Image(systemName: "paperclip")
                        .font(.system(size: 15, weight: .semibold))
                        .foregroundColor((controller.pendingImages.isEmpty && controller.pendingDocuments.isEmpty) ? ApexTheme.textSecondary : ApexTheme.accent)
                        .frame(width: 34, height: 34)
                        .background(
                            RoundedRectangle(cornerRadius: 9)
                                .fill(ApexTheme.surface3)
                                .overlay(RoundedRectangle(cornerRadius: 9).stroke(ApexTheme.hairline, lineWidth: 1))
                        )
                }
                .buttonStyle(.plain)
                .disabled(controller.isGenerating)
                .help(L("Adjuntar documentos (PDF, Word, Excel, PowerPoint, código, texto) o imágenes", "Attach documents (PDF, Word, Excel, PowerPoint, code, text) or images"))

                Button(action: {
                    voiceDictation.toggle(
                        proxyBaseURL: controller.proxyBaseURL,
                        scratchDir: controller.dataDir.appendingPathComponent("stt_tmp", isDirectory: true),
                        onTranscript: { text in
                            let existing = draftPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
                            draftPrompt = existing.isEmpty ? text : "\(existing) \(text)"
                        },
                        onError: { msg in
                            controller.showToast(msg)
                        }
                    )
                }) {
                    HStack(spacing: 4) {
                        if voiceDictation.isTranscribing {
                            ProgressView()
                                .controlSize(.small)
                        } else {
                            Image(systemName: voiceDictation.isRecording ? "stop.circle.fill" : "mic.fill")
                                .font(.system(size: 14, weight: .semibold))
                                .foregroundColor(voiceDictation.isRecording ? ApexTheme.err : ApexTheme.textSecondary)
                        }
                        if voiceDictation.isRecording {
                            Text(voiceDictation.formattedElapsed)
                                .font(.system(size: 10, weight: .bold, design: .monospaced))
                                .foregroundColor(ApexTheme.err)
                        }
                    }
                    .padding(.horizontal, voiceDictation.isRecording ? 8 : 0)
                    .frame(minWidth: 34, minHeight: 34)
                    .background(
                        RoundedRectangle(cornerRadius: 9)
                            .fill(voiceDictation.isRecording ? ApexTheme.err.opacity(0.16) : ApexTheme.surface3)
                            .overlay(
                                RoundedRectangle(cornerRadius: 9)
                                    .stroke(voiceDictation.isRecording ? ApexTheme.err.opacity(0.65) : ApexTheme.hairline, lineWidth: 1)
                            )
                    )
                }
                .buttonStyle(.plain)
                .disabled(controller.isGenerating || voiceDictation.isTranscribing)
                .help(voiceDictation.isRecording
                    ? L("Detener grabación y transcribir", "Stop recording and transcribe")
                    : L("Dictado por voz local ES/EN (Cohere Transcribe 2 Nano)", "Local ES/EN voice dictation (Cohere Transcribe 2 Nano)"))

                TextField(L("Describe una aplicación, juego, algoritmo o adjunta documentos/imágenes...", "Describe an app, game, algorithm, or attach documents/images..."), text: $draftPrompt, axis: .vertical)
                    .textFieldStyle(.plain)
                    .font(.system(size: 13))
                    .foregroundColor(ApexTheme.textPrimary)
                    .lineLimit(1...5)
                    .padding(10)
                    .background(
                        RoundedRectangle(cornerRadius: 10)
                            .fill(ApexTheme.surface3)
                            .overlay(RoundedRectangle(cornerRadius: 10).stroke(ApexTheme.hairline, lineWidth: 1))
                    )
                    .onSubmit {
                        let canSend = !draftPrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !controller.pendingImages.isEmpty || !controller.pendingDocuments.isEmpty
                        if canSend && !controller.isGenerating && !controller.isExtractingDocument {
                            let p = draftPrompt
                            draftPrompt = ""
                            controller.sendPrompt(p)
                        }
                    }

                if controller.isGenerating {
                    Button(action: { controller.cancelGeneration() }) {
                        Label(L("Detener", "Stop"), systemImage: "stop.fill")
                            .font(.system(size: 12, weight: .semibold))
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(ApexTheme.err)
                } else {
                    Button(action: {
                        let p = draftPrompt
                        draftPrompt = ""
                        controller.sendPrompt(p)
                    }) {
                        Label(L("Enviar", "Send"), systemImage: "arrow.up.circle.fill")
                            .font(.system(size: 12, weight: .semibold))
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(ApexTheme.accent)
                    .disabled((draftPrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && controller.pendingImages.isEmpty && controller.pendingDocuments.isEmpty) || controller.isExtractingDocument)
                }
            }
        }
        .padding(12)
        .background(ApexTheme.surface1)
        .onDrop(of: [.fileURL, .image], isTargeted: nil) { providers in
            for provider in providers {
                if provider.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) {
                    provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
                        if let data = item as? Data, let url = URL(dataRepresentation: data, relativeTo: nil) {
                            Task { @MainActor in controller.addAttachment(from: url) }
                        } else if let url = item as? URL {
                            Task { @MainActor in controller.addAttachment(from: url) }
                        }
                    }
                } else if provider.hasItemConformingToTypeIdentifier(UTType.image.identifier) {
                    provider.loadDataRepresentation(forTypeIdentifier: UTType.image.identifier) { data, _ in
                        if let data, let img = NSImage(data: data) {
                            Task { @MainActor in controller.addImage(nsImage: img) }
                        }
                    }
                }
            }
            return true
        }
    }
}

// MARK: - Chat Message Card

private struct ChatTelemetryRibbon: View {
    @ObservedObject var telemetry: ApexTelemetryFeed
    @ObservedObject private var l10n = AppLocalization.shared
    let isGenerating: Bool

    var body: some View {
        let values = telemetry.snapshot?.unified
        HStack(spacing: 12) {
            StatusPill(
                text: values.map { localizeBackendStatus($0.status) } ?? (isGenerating ? L("Razonando...", "Reasoning...") : L("Sin conexión", "Offline")),
                dotColor: telemetry.snapshot?.backend_ok == true ? (isGenerating ? ApexTheme.accent : ApexTheme.ok) : ApexTheme.err
            )

            if let u = values {
                HStack(spacing: 16) {
                    let tpsVal = u.aggregate_tps > 0 ? u.aggregate_tps : u.last_aggregate_tps
                    ribbonMetric(
                        label: L("RENDIMIENTO", "THROUGHPUT"),
                        value: tpsVal > 0 ? String(format: "%.0f tok/s", tpsVal) : L("En reposo", "Idle"),
                        emphasized: u.aggregate_tps > 0
                    )
                    ribbonMetric(
                        label: L("MEMORIA", "MEMORY"),
                        value: String(format: "%.1f / %.0f GB", u.active_memory_gb, u.total_memory_gb),
                        emphasized: false
                    )
                    if u.active_lanes > 0 {
                        ribbonMetric(label: L("PROCESOS", "LANES"), value: "\(u.active_lanes) \(L("activos", "active"))", emphasized: true)
                    }
                }
            }

        }
    }

    private func ribbonMetric(label: String, value: String, emphasized: Bool) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(label)
                .font(.system(size: 9, weight: .semibold))
                .foregroundColor(ApexTheme.textMuted)
            Text(value)
                .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
                .foregroundColor(emphasized ? ApexTheme.accentBright : ApexTheme.textPrimary)
        }
    }
}

private struct ChatMessageCard: View {
    let msg: ChatMessage
    @ObservedObject var controller: StackController
    @ObservedObject private var l10n = AppLocalization.shared
    @State private var showDelib: Bool = false
    @State private var showReasoning: Bool = false
    @State private var expandFullContent: Bool = false

    var body: some View {
        VStack(alignment: msg.role == "user" ? .trailing : .leading, spacing: 7) {
            HStack(spacing: 8) {
                if msg.role == "assistant" {
                    ApexLogoMark(size: 16)
                    Text("ApexSwarm")
                        .font(.system(size: 11.5, weight: .semibold))
                        .foregroundColor(ApexTheme.textPrimary)
                    if let sec = msg.wallSeconds {
                        Text(String(format: "%.1fs", sec))
                            .font(.system(size: 10.5, design: .monospaced))
                            .foregroundColor(ApexTheme.textMuted)
                    }
                    if let tok = msg.totalTokens, tok > 0 {
                        Text("\(tok) tok")
                            .font(.system(size: 10.5, design: .monospaced))
                            .foregroundColor(ApexTheme.textMuted)
                    }
                    Spacer()
                } else {
                    Spacer()
                    Text(L("Tú", "You"))
                        .font(.system(size: 11, weight: .medium))
                        .foregroundColor(ApexTheme.textMuted)
                }
            }

            if msg.role == "assistant" && msg.finishReason == "length" {
                Label(L("Respuesta incompleta · límite de tokens", "Incomplete response · token limit reached"), systemImage: "exclamationmark.circle")
                    .font(.system(size: 11))
                    .foregroundColor(ApexTheme.warn)
            }

            if msg.role == "assistant" && !msg.deliberation.isEmpty {
                DisclosureGroup(
                    isExpanded: $showDelib,
                    content: {
                        VStack(alignment: .leading, spacing: 4) {
                            ForEach(msg.deliberation) { step in
                                HStack(alignment: .top, spacing: 6) {
                                    Text(String(format: "[%4.1fs]", step.timestamp))
                                        .font(.system(size: 10, design: .monospaced))
                                        .foregroundColor(ApexTheme.textMuted)
                                    Text(step.label)
                                        .font(.system(size: 11))
                                        .foregroundColor(ApexTheme.textSecondary)
                                }
                            }
                        }
                        .padding(.top, 4)
                    },
                    label: {
                        HStack(spacing: 6) {
                            Image(systemName: "waveform")
                                .foregroundColor(ApexTheme.accent)
                                .font(.system(size: 10.5))
                            Text(msg.deliberation.last?.label ?? L("Proceso de verificación", "Verification pipeline"))
                                .font(.system(size: 11, weight: .medium))
                                .foregroundColor(ApexTheme.textSecondary)
                                .lineLimit(1)
                        }
                    }
                )
                .padding(8)
                .background(
                    RoundedRectangle(cornerRadius: 8)
                        .fill(ApexTheme.surface2)
                        .overlay(RoundedRectangle(cornerRadius: 8).stroke(ApexTheme.hairline, lineWidth: 1))
                )
            }

            if let aid = msg.artifactId,
               let art = controller.currentSession.artifacts.first(where: { $0.id == aid }) {
                let relatedVersions = controller.currentSession.artifacts.filter {
                    $0.sourcePrompt == art.sourcePrompt && $0.kind == art.kind
                }
                VStack(alignment: .leading, spacing: 6) {
                    Button(action: {
                        controller.selectedArtifactId = aid
                        controller.showStudioPane = true
                    }) {
                        HStack(spacing: 10) {
                            Image(systemName: art.isWebPreviewable ? "play.circle.fill" : "terminal.fill")
                                .font(.system(size: 18))
                                .foregroundColor(ApexTheme.accent)
                            VStack(alignment: .leading, spacing: 2) {
                                HStack(spacing: 6) {
                                    Text(L("Vista v\(art.version) · \(art.kind.label) lista", "Preview v\(art.version) · \(art.kind.label) ready"))
                                        .font(.system(size: 12, weight: .semibold))
                                        .foregroundColor(ApexTheme.textPrimary)
                                    if art.harnessAction != nil {
                                        Text(L("⚡ Pulido", "⚡ Polished"))
                                            .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                                            .foregroundColor(ApexTheme.ok)
                                            .padding(.horizontal, 6)
                                            .padding(.vertical, 1.5)
                                            .background(Capsule().fill(ApexTheme.ok.opacity(0.14)))
                                    }
                                }
                                Text(art.harnessSummary ?? L("\(art.code.count) caracteres · Abrir en el panel interactivo", "\(art.code.count) chars · Open in interactive pane"))
                                    .font(.system(size: 10.5))
                                    .foregroundColor(ApexTheme.textSecondary)
                                    .lineLimit(1)
                            }
                            Spacer()
                            Image(systemName: "chevron.right")
                                .font(.system(size: 11, weight: .semibold))
                                .foregroundColor(ApexTheme.textMuted)
                        }
                        .padding(10)
                        .background(
                            RoundedRectangle(cornerRadius: 10)
                                .fill(ApexTheme.accentSoft)
                                .overlay(RoundedRectangle(cornerRadius: 10).stroke(ApexTheme.accentBorder, lineWidth: 1))
                        )
                    }
                    .buttonStyle(.plain)

                    if relatedVersions.count > 1 {
                        HStack(spacing: 5) {
                            Text(L("Versiones:", "Versions:"))
                                .font(.system(size: 10, weight: .medium))
                                .foregroundColor(ApexTheme.textMuted)
                            ForEach(relatedVersions) { ver in
                                let isActive = controller.activeArtifact?.id == ver.id
                                Button(action: {
                                    controller.selectedArtifactId = ver.id
                                    controller.showStudioPane = true
                                }) {
                                    Text("v\(ver.version)")
                                        .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                                        .foregroundColor(isActive ? ApexTheme.accentBright : ApexTheme.textSecondary)
                                        .padding(.horizontal, 7)
                                        .padding(.vertical, 2)
                                        .background(
                                            Capsule()
                                                .fill(isActive ? ApexTheme.accentSoft : ApexTheme.surface2)
                                                .overlay(
                                                    Capsule().stroke(
                                                        isActive ? ApexTheme.accent : ApexTheme.hairlineStrong,
                                                        lineWidth: 1
                                                    )
                                                )
                                        )
                                }
                                .buttonStyle(.plain)
                            }
                        }
                    }
                }
            }

            if !msg.documents.isEmpty {
                HStack(spacing: 6) {
                    if msg.role == "user" { Spacer() }
                    ForEach(msg.documents) { doc in
                        HStack(spacing: 5) {
                            Image(systemName: doc.sfSymbolName)
                                .font(.system(size: 11))
                                .foregroundColor(ApexTheme.accent)
                            Text(doc.filename)
                                .font(.system(size: 11, weight: .medium))
                                .foregroundColor(ApexTheme.textPrimary)
                                .lineLimit(1)
                            Text(doc.badgeLabel)
                                .font(.system(size: 9, weight: .semibold, design: .monospaced))
                                .foregroundColor(ApexTheme.textMuted)
                        }
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(
                            RoundedRectangle(cornerRadius: 7)
                                .fill(ApexTheme.surface2)
                                .overlay(RoundedRectangle(cornerRadius: 7).stroke(ApexTheme.hairlineStrong, lineWidth: 1))
                        )
                    }
                }
            }

            if !msg.imageDataURLs.isEmpty {
                HStack(spacing: 8) {
                    if msg.role == "user" { Spacer() }
                    ForEach(Array(msg.imageDataURLs.enumerated()), id: \.offset) { _, dataURL in
                        if let nsImg = StackController.decodeDataURLToNSImage(dataURL) {
                            Image(nsImage: nsImg)
                                .resizable()
                                .aspectRatio(contentMode: .fit)
                                .frame(maxWidth: 220, maxHeight: 150)
                                .clipShape(RoundedRectangle(cornerRadius: 10))
                                .overlay(RoundedRectangle(cornerRadius: 10).stroke(ApexTheme.accentBorder, lineWidth: 1))
                        }
                    }
                }
            }

            if msg.role == "assistant" && !msg.reasoning.isEmpty {
                DisclosureGroup(L("Razonamiento del modelo", "Model reasoning"), isExpanded: $showReasoning) {
                    if showReasoning {
                        Text(msg.reasoning)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundColor(ApexTheme.textSecondary)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.top, 5)
                    }
                }
                .font(.system(size: 11, weight: .medium))
                .foregroundColor(ApexTheme.textMuted)
            }

            if !msg.content.isEmpty {
                let rendered = displayedContentResult
                VStack(alignment: msg.role == "user" ? .trailing : .leading, spacing: 6) {
                    ChatMarkdown(source: expandFullContent ? msg.content : rendered.text)
                        .equatable()
                        .font(.system(size: 12.5))
                        .foregroundColor(ApexTheme.textPrimary)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: msg.role == "user" ? .trailing : .leading)

                    if rendered.wasCollapsed {
                        Button(action: { expandFullContent.toggle() }) {
                            HStack(spacing: 4) {
                                Image(systemName: expandFullContent ? "chevron.up" : "chevron.down")
                                    .font(.system(size: 10, weight: .semibold))
                                Text(expandFullContent ? L("Contraer bloque de código", "Collapse code block") : L("Mostrar código completo en el chat", "Show full code in chat"))
                                    .font(.system(size: 11, weight: .medium))
                            }
                            .foregroundColor(ApexTheme.accent)
                        }
                        .buttonStyle(.plain)
                        .padding(.top, 2)
                    }
                }
                .padding(11)
                .frame(maxWidth: .infinity, alignment: msg.role == "user" ? .trailing : .leading)
                .background(
                    RoundedRectangle(cornerRadius: 11)
                        .fill(msg.role == "user" ? ApexTheme.surface3 : ApexTheme.surface2)
                        .overlay(
                            RoundedRectangle(cornerRadius: 11)
                                .stroke(msg.role == "user" ? ApexTheme.accentBorder : ApexTheme.hairline, lineWidth: 1)
                        )
                )
            } else if msg.role == "assistant" && controller.isGenerating {
                HStack(spacing: 8) {
                    ProgressView()
                        .controlSize(.small)
                        .frame(width: 16, height: 16)
                    Text(L("Elaborando y verificando respuesta...", "Drafting and verifying response..."))
                        .font(.system(size: 12))
                        .foregroundColor(ApexTheme.textSecondary)
                }
                .padding(10)
            }
        }
    }

    private static let fencedCodeRegex = try? NSRegularExpression(
        pattern: "```([a-zA-Z0-9_+-]*)\\s*\\n([\\s\\S]*?)```",
        options: []
    )

    /// Preserves 100% of prose/explanations at any length and only collapses truly large
    /// code/HTML/SVG blocks that already live in Vista Previa (or are actively streaming HTML/SVG).
    private var displayedContentResult: (text: String, wasCollapsed: Bool) {
        let raw = msg.content
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        let lowerHead = String(trimmed.prefix(160)).lowercased()

        // 1. Raw unfenced HTML/SVG document (streaming or completed)
        if raw.count > 400 && (
            lowerHead.hasPrefix("<!doctype html")
            || lowerHead.hasPrefix("<html")
            || lowerHead.hasPrefix("<svg")
        ) {
            let note = msg.artifactId != nil
                ? L("*Código completo en Vista Previa*", "*Full code in Preview*")
                : L("*Preparando Vista Previa interactiva…*", "*Preparing interactive Preview…*")
            return (note, true)
        }

        // 2. Actively streaming an unclosed ```html or ```svg block: keep ALL prose before it!
        if msg.artifactId == nil,
           let openRange = raw.range(of: "```html\n", options: [.caseInsensitive])
            ?? raw.range(of: "```svg\n", options: [.caseInsensitive]) {
            let afterOpen = raw[openRange.upperBound...]
            if !afterOpen.contains("```") && afterOpen.count > 240 {
                let lead = raw[..<openRange.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines)
                let note = L("*Preparando Vista Previa interactiva…*", "*Preparing interactive Preview…*")
                return (lead.isEmpty ? note : (lead + "\n\n" + note), true)
            }
        }

        // 3. Completed message with an artifact: ONLY replace individual huge fenced code blocks,
        //    never truncating surrounding prose or small/medium inline code examples.
        guard msg.artifactId != nil, let regex = Self.fencedCodeRegex else {
            return (raw, false)
        }

        let ns = raw as NSString
        let matches = regex.matches(in: raw, range: NSRange(location: 0, length: ns.length))
        guard !matches.isEmpty else { return (raw, false) }

        var result = ""
        var cursor = 0
        var collapsedAny = false

        for m in matches {
            let lang = ns.substring(with: m.range(at: 1)).lowercased().trimmingCharacters(in: .whitespaces)
            let bodyLen = m.range(at: 2).length
            let isWebBlock = (lang == "html" || lang == "htm" || lang == "svg")
            let threshold = isWebBlock ? 1200 : 2800

            if bodyLen >= threshold {
                if m.range.location > cursor {
                    result += ns.substring(with: NSRange(location: cursor, length: m.range.location - cursor))
                }
                let label = lang.isEmpty ? L("código", "code") : lang.uppercased()
                result += "\n*\(L("Bloque \(label) completo en Vista Previa (\(bodyLen) caracteres)", "Full \(label) block in Preview (\(bodyLen) chars)"))*\n"
                cursor = m.range.location + m.range.length
                collapsedAny = true
            }
        }

        if !collapsedAny {
            return (raw, false)
        }
        if cursor < ns.length {
            result += ns.substring(from: cursor)
        }
        return (result.trimmingCharacters(in: .whitespacesAndNewlines), true)
    }
}

private struct ChatMarkdown: View, Equatable {
    let source: String

    private struct Block: Identifiable {
        let id: Int
        let kinds: [PresentationIntent.Kind]
        var text: AttributedString
    }

    private var blocks: [Block] {
        guard let markdown = try? AttributedString(
            markdown: source,
            options: AttributedString.MarkdownParsingOptions(
                allowsExtendedAttributes: true,
                interpretedSyntax: .full,
                failurePolicy: .returnPartiallyParsedIfPossible
            )
        ) else {
            return [Block(id: 0, kinds: [], text: AttributedString(source))]
        }
        var parsed: [Block] = []
        var lastCellIdentity: Int? = nil
        for run in markdown.runs {
            let components = run.presentationIntent?.components ?? []
            // Group table cells belonging to the same table row onto one structured row
            let tableRowComponent = components.first {
                switch $0.kind {
                case .tableHeaderRow, .tableRow: return true
                default: return false
                }
            }
            let tableCellComponent = components.first {
                if case .tableCell = $0.kind { return true }
                return false
            }

            let id = tableRowComponent?.identity ?? components.first?.identity ?? 0
            let text = AttributedString(markdown[run.range])
            if let last = parsed.indices.last, parsed[last].id == id {
                if let cellId = tableCellComponent?.identity, cellId != lastCellIdentity {
                    parsed[last].text += AttributedString("  |  ")
                }
                parsed[last].text += text
            } else {
                parsed.append(Block(id: id, kinds: components.map(\.kind), text: text))
            }
            lastCellIdentity = tableCellComponent?.identity
        }
        return parsed.isEmpty ? [Block(id: 0, kinds: [], text: AttributedString(source))] : parsed
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            ForEach(Array(blocks.enumerated()), id: \.offset) { _, block in
                if block.kinds.contains(where: { if case .tableHeaderRow = $0 { return true }; return false }) {
                    Text(block.text)
                        .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
                        .foregroundColor(ApexTheme.accentBright)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(.vertical, 3)
                        .padding(.horizontal, 6)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(ApexTheme.surface3.opacity(0.65), in: RoundedRectangle(cornerRadius: 4))
                } else if block.kinds.contains(where: { if case .tableRow = $0 { return true }; return false }) {
                    Text(block.text)
                        .font(.system(size: 11.5, design: .monospaced))
                        .foregroundColor(ApexTheme.textPrimary)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(.vertical, 2)
                        .padding(.horizontal, 6)
                        .frame(maxWidth: .infinity, alignment: .leading)
                } else {
                    switch block.kinds.first {
                    case .header(let level):
                        Text(block.text)
                            .font(.system(size: level <= 2 ? 16 : 13, weight: .semibold))
                            .fixedSize(horizontal: false, vertical: true)
                    case .codeBlock:
                        Text(block.text)
                            .font(.system(size: 11.5, design: .monospaced))
                            .fixedSize(horizontal: false, vertical: true)
                            .padding(7)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(ApexTheme.surface0, in: RoundedRectangle(cornerRadius: 5))
                    case .thematicBreak:
                        Divider()
                    default:
                        HStack(alignment: .firstTextBaseline, spacing: 6) {
                            if let item = block.kinds.first(where: { if case .listItem = $0 { return true }; return false }),
                               case .listItem(let ordinal) = item {
                                Text(block.kinds.contains(.orderedList) ? "\(ordinal)." : "•")
                                    .foregroundColor(ApexTheme.textSecondary)
                            }
                            if block.kinds.contains(.blockQuote) {
                                Text(block.text)
                                    .italic()
                                    .foregroundColor(ApexTheme.textSecondary)
                                    .fixedSize(horizontal: false, vertical: true)
                            } else {
                                Text(block.text)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }
                    }
                }
            }
        }
    }
}

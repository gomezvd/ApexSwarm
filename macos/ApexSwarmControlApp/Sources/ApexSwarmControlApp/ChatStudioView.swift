import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct ChatStudioView: View {
    @ObservedObject var controller: StackController
    @State private var draftPrompt: String = ""
    @State private var showSessionsDrawer: Bool = false

    private let starterPrompts: [(String, String, String)] = [
        ("gamecontroller", "Tetris Espacial", "Crea un juego de Tetris con inspiracion espacial, con planetas orbitando y galaxias con cientos de estrellas rotando en el fondo"),
        ("chart.xyaxis.line", "Panel Interactivo", "Crea un panel interactivo en HTML5 con graficos animados en tiempo real para monitorizar energia solar y baterias"),
        ("chevron.left.forwardslash.chevron.right", "Algoritmo Python", "Implementa en Python 3 un algoritmo de flujo maximo de coste minimo con auto-tests ejecutables y explicacion clara"),
        ("waveform", "Sintetizador Web", "Crea una aplicacion web de sintetizador musical con teclado interactivo, visualizador de onda en Canvas y controles de audio"),
    ]

    var body: some View {
        VStack(spacing: 0) {
            unifiedHeroRibbon
            Divider().background(ApexTheme.hairline)
            HSplitView {
                chatPane
                    .frame(minWidth: 380, idealWidth: controller.showStudioPane ? 480 : 960, maxWidth: .infinity)
                if controller.showStudioPane {
                    LiveArtifactPane(controller: controller)
                        .frame(minWidth: 440, idealWidth: 640, maxWidth: .infinity)
                }
            }
        }
        .background(ApexTheme.surface0)
    }

    // MARK: - Unified Telemetry Strip (Single-System View)

    private var unifiedHeroRibbon: some View {
        HStack(spacing: 12) {
            Button(action: { showSessionsDrawer.toggle() }) {
                Image(systemName: "sidebar.left")
                    .foregroundColor(ApexTheme.textSecondary)
            }
            .buttonStyle(.plain)
            .help("Conversaciones guardadas")

            Button(action: { controller.newSession() }) {
                HStack(spacing: 4) {
                    Image(systemName: "square.and.pencil")
                    Text("Nuevo")
                }
                .font(.system(size: 11, weight: .semibold))
                .foregroundColor(ApexTheme.textSecondary)
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .disabled(controller.isGenerating)
            .help("Iniciar nueva conversación sin contexto anterior")

            ChatTelemetryRibbon(telemetry: controller.telemetry, isGenerating: controller.isGenerating)

            Spacer()

            Picker("", selection: $controller.selectedMode) {
                ForEach(ApexModelMode.allCases) { m in
                    Text(m.title).tag(m)
                }
            }
            .pickerStyle(.menu)
            .frame(width: 152)

            if controller.selectedMode != .fast {
                Picker("", selection: $controller.selectedComputeDepth) {
                    ForEach(ApexComputeDepth.allCases) { d in
                        Text(d.title).tag(d)
                    }
                }
                .pickerStyle(.menu)
                .frame(width: 148)
                .help("Nivel de cómputo en inferencia: Normal, Profundo (PlanSearch + 4L) o Ultra (máxima reflexión + verificación monótona)")
            }

            Button(action: { controller.researchModeEnabled.toggle() }) {
                HStack(spacing: 5) {
                    Image(systemName: controller.researchModeEnabled ? "magnifyingglass.circle.fill" : "magnifyingglass.circle")
                    Text("Investigación")
                }
                .font(.system(size: 11.5, weight: .semibold))
            }
            .buttonStyle(.bordered)
            .tint(controller.researchModeEnabled ? ApexTheme.accent : ApexTheme.textSecondary)
            .help("Activar pipeline de Investigación Profunda (descomposición en ejes, análisis paralelo Zero-Copy KV y síntesis verificada sin URLs inventadas)")

            Button(action: { controller.showStudioPane.toggle() }) {
                HStack(spacing: 5) {
                    Image(systemName: controller.showStudioPane ? "rectangle.righthalf.inset.filled" : "rectangle.split.2x1")
                    Text("Vista Previa")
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
        HStack(spacing: 0) {
            if showSessionsDrawer {
                sessionsSidebar
                Divider().background(ApexTheme.hairline)
            }
            VStack(spacing: 0) {
                if controller.currentSession.messages.isEmpty {
                    welcomeEmptyView
                } else {
                    ScrollViewReader { proxy in
                        ScrollView {
                            LazyVStack(alignment: .leading, spacing: 14) {
                                ForEach(controller.currentSession.messages) { msg in
                                    ChatMessageCard(msg: msg, controller: controller)
                                        .id(msg.id)
                                }
                            }
                            .padding(16)
                        }
                        .onChange(of: controller.currentSession.messages.last?.content) { _, _ in
                            if let lastId = controller.currentSession.messages.last?.id {
                                proxy.scrollTo(lastId, anchor: .bottom)
                            }
                        }
                    }
                }
                Divider().background(ApexTheme.hairline)
                composerBar
            }
        }
    }

    private var sessionsSidebar: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Conversaciones")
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
                    .help("Borrar todas las conversaciones excepto la actual")
                }
                Button(action: { controller.newSession() }) {
                    Image(systemName: "plus.circle.fill")
                        .foregroundColor(ApexTheme.accent)
                }
                .buttonStyle(.plain)
                .disabled(controller.isGenerating)
                .help("Nueva conversación")
            }
            .padding(.horizontal, 10)
            .padding(.top, 10)

            ScrollView {
                LazyVStack(alignment: .leading, spacing: 4) {
                    ForEach(controller.sessions) { s in
                        HStack(spacing: 4) {
                            Button(action: { controller.selectSession(s.id) }) {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(s.title)
                                        .font(.system(size: 11.5, weight: s.id == controller.currentSessionId ? .semibold : .regular))
                                        .foregroundColor(s.id == controller.currentSessionId ? ApexTheme.textPrimary : ApexTheme.textSecondary)
                                        .lineLimit(1)
                                    Text("\(s.messages.count) mensajes · \(s.artifacts.count) vistas")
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
                            .help("Eliminar esta conversación")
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
                                Label("Eliminar conversación", systemImage: "trash")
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
                Text("Estudio local de inteligencia artificial en Apple Silicon.\nDiseña, ejecuta y previsualiza juegos, aplicaciones web y código directamente desde esta conversación.")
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
                Menu {
                    ForEach(HarnessBackendKind.allCases) { h in
                        Button(action: { controller.selectedHarnessBackend = h }) {
                            HStack {
                                Text(h.title)
                                if controller.selectedHarnessBackend == h {
                                    Image(systemName: "checkmark")
                                }
                            }
                        }
                    }
                } label: {
                    HStack(spacing: 6) {
                        Circle()
                            .fill(controller.effectiveHarnessBackend == .directApex ? ApexTheme.warn : ApexTheme.ok)
                            .frame(width: 6.5, height: 6.5)
                        Text("Harness: \(controller.effectiveHarnessBackend.title)")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundColor(ApexTheme.textPrimary)
                        Image(systemName: "chevron.up.chevron.down")
                            .font(.system(size: 9, weight: .semibold))
                            .foregroundColor(ApexTheme.textMuted)
                    }
                    .padding(.horizontal, 9)
                    .padding(.vertical, 4)
                    .background(
                        Capsule()
                            .fill(ApexTheme.accentSoft)
                            .overlay(Capsule().stroke(ApexTheme.accentBorder, lineWidth: 1))
                    )
                }
                .menuStyle(.borderlessButton)
                .disabled(controller.isGenerating)
                .help("Cambiar el harness integrado (OpenCode v2, OMP v18 o Directo SSE)")

                if controller.effectiveHarnessBackend != .directApex {
                    HStack(spacing: 5) {
                        Image(systemName: "sparkles")
                            .font(.system(size: 9.5))
                            .foregroundColor(controller.isApexMCPServerPresent ? ApexTheme.ok : ApexTheme.warn)
                        Text(controller.isApexMCPServerPresent ? "MCP · Web · QA · Sandbox · Imágenes" : "ACP sin MCP")
                            .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                            .foregroundColor(ApexTheme.textSecondary)
                            .lineLimit(1)
                    }
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3.5)
                    .background(
                        Capsule()
                            .fill(ApexTheme.surface2)
                            .overlay(Capsule().stroke(ApexTheme.hairline, lineWidth: 1))
                    )
                }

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
                    .help("Abrir la carpeta de trabajo viva (FSEvents) de esta sesión en Finder")
                }
            }
            if let art = controller.activeArtifact {
                HStack(spacing: 8) {
                    Toggle(isOn: $controller.attachActiveArtifact) {
                        HStack(spacing: 5) {
                            Image(systemName: "arrow.triangle.2.circlepath")
                                .foregroundColor(controller.attachActiveArtifact ? ApexTheme.accent : ApexTheme.textMuted)
                            Text("Iterar sobre el artefacto actual: v\(art.version) (\(art.kind.label))\(art.harnessAction != nil ? " · ⚡ Studio Harness" : "")")
                                .font(.system(size: 11, weight: .medium))
                                .foregroundColor(controller.attachActiveArtifact ? ApexTheme.textPrimary : ApexTheme.textSecondary)
                            Text("· desmarcado = petición nueva")
                                .font(.system(size: 10.5))
                                .foregroundColor(ApexTheme.textMuted)
                        }
                    }
                    .toggleStyle(.checkbox)
                    Spacer()
                }
            }

            if !controller.pendingImages.isEmpty {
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
                    }
                    .padding(.vertical, 2)
                }
            }

            HStack(alignment: .bottom, spacing: 10) {
                Button(action: { controller.pickImagesFromPanel() }) {
                    Image(systemName: "photo.badge.plus")
                        .font(.system(size: 16))
                        .foregroundColor(controller.pendingImages.isEmpty ? ApexTheme.textSecondary : ApexTheme.accent)
                        .frame(width: 34, height: 34)
                        .background(
                            RoundedRectangle(cornerRadius: 9)
                                .fill(ApexTheme.surface3)
                                .overlay(RoundedRectangle(cornerRadius: 9).stroke(ApexTheme.hairline, lineWidth: 1))
                        )
                }
                .buttonStyle(.plain)
                .disabled(controller.isGenerating)
                .help("Adjuntar imagen o captura para visión (Splash 1.7.3)")

                TextField("Describe una aplicación, juego, algoritmo o adjunta una imagen...", text: $draftPrompt, axis: .vertical)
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
                        let canSend = !draftPrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !controller.pendingImages.isEmpty
                        if canSend && !controller.isGenerating {
                            let p = draftPrompt
                            draftPrompt = ""
                            controller.sendPrompt(p)
                        }
                    }

                if controller.isGenerating {
                    Button(action: { controller.cancelGeneration() }) {
                        Label("Detener", systemImage: "stop.fill")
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
                        Label("Enviar", systemImage: "arrow.up.circle.fill")
                            .font(.system(size: 12, weight: .semibold))
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(ApexTheme.accent)
                    .disabled(draftPrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && controller.pendingImages.isEmpty)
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
                            Task { @MainActor in controller.addImage(from: url) }
                        } else if let url = item as? URL {
                            Task { @MainActor in controller.addImage(from: url) }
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
    let isGenerating: Bool

    var body: some View {
        let values = telemetry.snapshot?.unified
        HStack(spacing: 12) {
            StatusPill(
                text: values?.status ?? (isGenerating ? "Razonando..." : "Sin conexión"),
                dotColor: telemetry.snapshot?.backend_ok == true ? (isGenerating ? ApexTheme.accent : ApexTheme.ok) : ApexTheme.err
            )

            if let u = values {
                HStack(spacing: 16) {
                    let tpsVal = u.aggregate_tps > 0 ? u.aggregate_tps : u.last_aggregate_tps
                    ribbonMetric(
                        label: "RENDIMIENTO",
                        value: tpsVal > 0 ? String(format: "%.0f tok/s", tpsVal) : "En reposo",
                        emphasized: u.aggregate_tps > 0
                    )
                    ribbonMetric(
                        label: "MEMORIA",
                        value: String(format: "%.1f / %.0f GB", u.active_memory_gb, u.total_memory_gb),
                        emphasized: false
                    )
                    if u.active_lanes > 0 {
                        ribbonMetric(label: "PROCESOS", value: "\(u.active_lanes) activos", emphasized: true)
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
    @State private var showDelib: Bool = false
    @State private var showReasoning: Bool = false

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
                    Text("Tú")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundColor(ApexTheme.textMuted)
                }
            }

            if msg.role == "assistant" && msg.finishReason == "length" {
                Label("Respuesta incompleta · límite de tokens", systemImage: "exclamationmark.circle")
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
                            Text(msg.deliberation.last?.label ?? "Proceso de verificación")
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
                                    Text("Vista v\(art.version) · \(art.kind.label) lista")
                                        .font(.system(size: 12, weight: .semibold))
                                        .foregroundColor(ApexTheme.textPrimary)
                                    if art.harnessAction != nil {
                                        Text("⚡ Pulido")
                                            .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                                            .foregroundColor(ApexTheme.ok)
                                            .padding(.horizontal, 6)
                                            .padding(.vertical, 1.5)
                                            .background(Capsule().fill(ApexTheme.ok.opacity(0.14)))
                                    }
                                }
                                Text(art.harnessSummary ?? "\(art.code.count) caracteres · Abrir en el panel interactivo")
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
                            Text("Versiones:")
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
                DisclosureGroup("Razonamiento del modelo", isExpanded: $showReasoning) {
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
                ChatMarkdown(source: displayedContent)
                    .equatable()
                    .font(.system(size: 12.5))
                    .foregroundColor(ApexTheme.textPrimary)
                    .textSelection(.enabled)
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
                    ProgressView().scaleEffect(0.7)
                    Text("Elaborando y verificando respuesta...")
                        .font(.system(size: 12))
                        .foregroundColor(ApexTheme.textSecondary)
                }
                .padding(10)
            }
        }
    }

    private var displayedContent: String {
        let trimmed = msg.content.trimmingCharacters(in: .whitespacesAndNewlines)
        let lowerHead = String(trimmed.prefix(120)).lowercased()
        let isStreamingArtifact = (
            msg.artifactId == nil
            && msg.content.count > 240
            && (
                lowerHead.hasPrefix("```html")
                || lowerHead.hasPrefix("```svg")
                || lowerHead.hasPrefix("<!doctype html")
                || lowerHead.hasPrefix("<html")
                || lowerHead.hasPrefix("<svg")
                || msg.content.contains("```html\n")
                || msg.content.contains("```svg\n")
            )
        )
        guard (msg.artifactId != nil && msg.content.count > 600) || isStreamingArtifact else {
            return msg.content
        }
        let preview = String(msg.content.prefix(700))
        let note = msg.artifactId != nil
            ? "*Código completo en Vista Previa*"
            : "*Preparando Vista Previa interactiva…*"
        if let fence = preview.range(of: "```") {
            let lead = preview[..<fence.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines)
            return lead.isEmpty ? note : (lead + "\n\n" + note)
        }
        if preview.trimmingCharacters(in: .whitespacesAndNewlines).hasPrefix("<") { return note }
        return preview + "\n\n…\n\n" + note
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
        guard let markdown = try? AttributedString(markdown: source) else {
            return [Block(id: 0, kinds: [], text: AttributedString(source))]
        }
        var parsed: [Block] = []
        for run in markdown.runs {
            let components = run.presentationIntent?.components ?? []
            let id = components.first?.identity ?? 0
            let text = AttributedString(markdown[run.range])
            if let last = parsed.indices.last, parsed[last].id == id {
                parsed[last].text += text
            } else {
                parsed.append(Block(id: id, kinds: components.map(\.kind), text: text))
            }
        }
        return parsed.isEmpty ? [Block(id: 0, kinds: [], text: AttributedString(source))] : parsed
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            ForEach(Array(blocks.enumerated()), id: \.offset) { _, block in
                switch block.kinds.first {
                case .header(let level):
                    Text(block.text).font(.system(size: level <= 2 ? 16 : 13, weight: .semibold))
                case .codeBlock:
                    Text(block.text)
                        .font(.system(size: 11.5, design: .monospaced))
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
                            Text(block.text).italic().foregroundColor(ApexTheme.textSecondary)
                        } else {
                            Text(block.text)
                        }
                    }
                }
            }
        }
    }
}

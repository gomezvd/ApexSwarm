import AppKit
import SwiftUI

struct HarnessesView: View {
    @ObservedObject var controller: StackController

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Integraciones y API Local")
                        .font(.system(size: 20, weight: .bold))
                        .foregroundColor(ApexTheme.textPrimary)
                    Text("Usa ApexSwarm desde tus herramientas de desarrollo favoritas mediante API compatible con OpenAI.")
                        .font(.system(size: 12.5))
                        .foregroundColor(ApexTheme.textSecondary)
                }

                ApexCard(highlight: true) {
                    HStack {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("DIRECCIÓN API LOCAL")
                                .font(.system(size: 10, weight: .semibold))
                                .foregroundColor(ApexTheme.textMuted)
                            Text("\(controller.proxyBaseURL)/v1")
                                .font(.system(size: 16, weight: .bold, design: .monospaced))
                                .foregroundColor(ApexTheme.accentBright)
                                .textSelection(.enabled)
                            Text("Modelos disponibles: apex-swarm-auto · apex-swarm-max · apex-swarm-fast")
                                .font(.system(size: 11.5))
                                .foregroundColor(ApexTheme.textSecondary)
                        }
                        Spacer()
                        Button("Copiar URL") {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString("\(controller.proxyBaseURL)/v1", forType: .string)
                            controller.showToast("Dirección API copiada")
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(ApexTheme.accent)
                    }
                }

                ApexCard(highlight: true) {
                    VStack(alignment: .leading, spacing: 10) {
                        HStack {
                            Label("Harness Open-Source Integrado en Estudio (ACP + MCP)", systemImage: "cpu.fill")
                                .font(.system(size: 13.5, weight: .semibold))
                                .foregroundColor(ApexTheme.textPrimary)
                            Spacer()
                            Picker("Motor activo:", selection: $controller.selectedHarnessBackend) {
                                ForEach(HarnessBackendKind.allCases) { h in
                                    Text(h.title).tag(h)
                                }
                            }
                            .frame(width: 260)
                        }
                        Text(controller.effectiveHarnessBackend.descriptionText)
                            .font(.system(size: 11.5))
                            .foregroundColor(ApexTheme.textSecondary)
                        HStack(spacing: 12) {
                            StatusPill(
                                text: controller.isHarnessBackendAvailable(.opencode) ? "OpenCode v2 ACP listo" : "OpenCode v2 no instalado",
                                dotColor: controller.isHarnessBackendAvailable(.opencode) ? ApexTheme.ok : ApexTheme.warn
                            )
                            StatusPill(
                                text: controller.isHarnessBackendAvailable(.omp) ? "OMP v18 Swarm listo" : "OMP v18 no instalado",
                                dotColor: controller.isHarnessBackendAvailable(.omp) ? ApexTheme.ok : ApexTheme.warn
                            )
                            StatusPill(
                                text: controller.isApexMCPServerPresent ? "MCP apexswarm (4 tools)" : "MCP no disponible",
                                dotColor: controller.isApexMCPServerPresent ? ApexTheme.ok : ApexTheme.warn
                            )
                            Spacer()
                            Button("Abrir Workspace Vivo") {
                                controller.openActiveSessionWorkspaceInFinder()
                            }
                            .buttonStyle(.bordered)
                        }
                    }
                }

                LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible()), GridItem(.flexible())], spacing: 12) {
                    harnessCard(
                        name: "OpenCode 2",
                        desc: "Asistente de ingeniería en terminal con verificación automática de sintaxis y herramientas.",
                        script: "launch_opencode_apexswarm.sh"
                    )
                    harnessCard(
                        name: "Pi Coding Agent",
                        desc: "Agente de desarrollo con streaming continuo y selección automática de profundidad.",
                        script: "launch_pi_apexswarm.sh"
                    )
                    harnessCard(
                        name: "Oh My Pi",
                        desc: "Entorno multi-tarea conectado directamente a ApexSwarm en local.",
                        script: "launch_omp_apexswarm.sh"
                    )
                }

                ApexCard {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Configuración para cualquier cliente OpenAI")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundColor(ApexTheme.textPrimary)
                        Text("""
                        OPENAI_BASE_URL=\(controller.proxyBaseURL)/v1
                        OPENAI_API_KEY=local-apex-swarm
                        MODEL=apex-swarm-auto
                        """)
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundColor(ApexTheme.accentBright)
                        .textSelection(.enabled)
                        .padding(10)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(RoundedRectangle(cornerRadius: 8).fill(ApexTheme.surface0))
                    }
                }
            }
            .padding(20)
        }
        .background(ApexTheme.surface0)
    }

    private func harnessCard(name: String, desc: String, script: String) -> some View {
        ApexCard {
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 8) {
                    Image(systemName: "terminal.fill")
                        .foregroundColor(ApexTheme.accent)
                    Text(name)
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundColor(ApexTheme.textPrimary)
                }
                Text(desc)
                    .font(.system(size: 11.5))
                    .foregroundColor(ApexTheme.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 4)
                Button("Abrir en Terminal") {
                    controller.launchHarnessInTerminal(scriptName: script)
                }
                .buttonStyle(.bordered)
                .tint(ApexTheme.accent)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

struct SettingsView: View {
    @ObservedObject var controller: StackController

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Motor y Ajustes")
                        .font(.system(size: 20, weight: .bold))
                        .foregroundColor(ApexTheme.textPrimary)
                    Text("Control del motor local de inferencia y opciones de rendimiento.")
                        .font(.system(size: 12.5))
                        .foregroundColor(ApexTheme.textSecondary)
                }

                ApexCard(highlight: true) {
                    HStack(spacing: 12) {
                        StatusPill(
                            text: controller.isOnline
                                ? "\(controller.activeEngineKind.shortTitle) activo (:\(controller.activeBackendPort) + :\(controller.proxyPort))"
                                : "Motor detenido",
                            dotColor: controller.isOnline ? ApexTheme.ok : ApexTheme.err
                        )
                        Spacer()
                        Button("Iniciar") { controller.startStack() }
                            .buttonStyle(.borderedProminent)
                            .tint(ApexTheme.accent)
                            .disabled(controller.stackBusy)
                        Button("Reiniciar") { controller.restartStack() }
                            .buttonStyle(.bordered)
                            .disabled(controller.stackBusy)
                        Button("Detener") { controller.stopStack() }
                            .buttonStyle(.bordered)
                            .tint(ApexTheme.err)
                            .disabled(controller.stackBusy)
                    }
                }

                ApexCard {
                    VStack(alignment: .leading, spacing: 12) {
                        Text("Motor de inferencia")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundColor(ApexTheme.textPrimary)

                        HStack {
                            VStack(alignment: .leading, spacing: 3) {
                                Text("Backend local:")
                                    .font(.system(size: 12.5))
                                    .foregroundColor(ApexTheme.textSecondary)
                                Text(controller.selectedEngine.subtitle)
                                    .font(.system(size: 11))
                                    .foregroundColor(ApexTheme.textMuted)
                            }
                            Spacer()
                            Picker("", selection: $controller.selectedEngine) {
                                ForEach(ApexEngineKind.allCases) { eng in
                                    Text(eng.title).tag(eng)
                                }
                            }
                            .frame(width: 245)
                        }

                        if controller.isOnline && controller.selectedEngine != controller.activeEngineKind {
                            HStack(spacing: 10) {
                                Image(systemName: "arrow.triangle.2.circlepath")
                                    .foregroundColor(ApexTheme.accent)
                                Text("Has seleccionado \(controller.selectedEngine.shortTitle). Reinicia el motor para aplicar el cambio.")
                                    .font(.system(size: 11.5))
                                    .foregroundColor(ApexTheme.textSecondary)
                                Spacer()
                                Button("Aplicar y reiniciar") { controller.restartStack() }
                                    .buttonStyle(.borderedProminent)
                                    .tint(ApexTheme.accent)
                                    .disabled(controller.stackBusy)
                            }
                            .padding(10)
                            .background(RoundedRectangle(cornerRadius: 8).fill(ApexTheme.accentSoft))
                        }

                        HStack(spacing: 10) {
                            Text("¿Quieres instalar o descargar el pack EXL3 2.50bpw (baja VRAM / rápido) u otros modelos?")
                                .font(.system(size: 11))
                                .foregroundColor(ApexTheme.textMuted)
                            Spacer()
                            Button("Gestor de descargas / EXL3") {
                                if controller.selectedEngine == .tensorfold {
                                    controller.selectedInstallProfile = .exl3
                                }
                                controller.checkSetupStatus(openWizardIfMissing: false)
                                controller.showSetupWizard = true
                            }
                            .buttonStyle(.bordered)
                        }

                        Divider().overlay(ApexTheme.hairline)

                        Text("Perfil de cómputo y térmico")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundColor(ApexTheme.textPrimary)

                        HStack {
                            VStack(alignment: .leading, spacing: 3) {
                                Text("Modo Silencioso / Eco (menor temperatura)")
                                    .font(.system(size: 12.5, weight: .medium))
                                    .foregroundColor(ApexTheme.textPrimary)
                                Text("Limita Splash a 4 carriles concurrentes y activa cascada rápida agresiva (-55% a -70% consumo térmico).")
                                    .font(.system(size: 11))
                                    .foregroundColor(ApexTheme.textMuted)
                            }
                            Spacer()
                            Toggle("", isOn: $controller.ecoModeEnabled)
                                .toggleStyle(.switch)
                                .labelsHidden()
                        }

                        HStack {
                            VStack(alignment: .leading, spacing: 3) {
                                Text("Auto-revisión visual tras entrega (Splash Visión)")
                                    .font(.system(size: 12.5, weight: .medium))
                                    .foregroundColor(ApexTheme.textPrimary)
                                Text("Captura automáticamente cada juego o app HTML5 al entregarlo, audita visualmente y repara si detecta fallos o errores JS.")
                                    .font(.system(size: 11))
                                    .foregroundColor(ApexTheme.textMuted)
                            }
                            Spacer()
                            Toggle("", isOn: $controller.autoVisualQAEnabled)
                                .toggleStyle(.switch)
                                .labelsHidden()
                        }

                        HStack {
                            Text("Capacidad máxima en modo profundo:")
                                .font(.system(size: 12.5))
                                .foregroundColor(ApexTheme.textSecondary)
                            Spacer()
                            Picker("", selection: $controller.deepLanesSetting) {
                                Text("Equilibrado (12 carriles)").tag(12)
                                Text("Máxima precisión (20 carriles)").tag(20)
                            }
                            .frame(width: 225)
                        }

                        HStack {
                            Text("Carriles en integraciones de código:")
                                .font(.system(size: 12.5))
                                .foregroundColor(ApexTheme.textSecondary)
                            Spacer()
                            Stepper("\(controller.toolLanesSetting) carriles", value: $controller.toolLanesSetting, in: 4...12, step: 2)
                                .frame(width: 150)
                        }

                        HStack {
                            Text("Componentes locales (Splash 1.7.3 + modelos):")
                                .font(.system(size: 12.5))
                                .foregroundColor(ApexTheme.textSecondary)
                            Spacer()
                            Button("Asistente de instalación") {
                                controller.checkSetupStatus(openWizardIfMissing: false)
                                controller.showSetupWizard = true
                            }
                            .buttonStyle(.bordered)
                        }

                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Text("Carpeta para guardar artefactos:")
                                    .font(.system(size: 12.5))
                                    .foregroundColor(ApexTheme.textSecondary)
                                Spacer()
                                Button("Elegir carpeta...") {
                                    controller.chooseArtifactsFolder()
                                }
                                .buttonStyle(.borderedProminent)
                                .tint(ApexTheme.accent)
                                Button("Abrir") {
                                    controller.openArtifactsFolderInFinder()
                                }
                                .buttonStyle(.bordered)
                                if !controller.artifactsOutputDirPath.isEmpty {
                                    Button("Por defecto") {
                                        controller.resetArtifactsFolder()
                                    }
                                    .buttonStyle(.bordered)
                                }
                            }
                            Text(controller.artifactsOutputDirURL.path)
                                .font(.system(size: 10.5, design: .monospaced))
                                .foregroundColor(ApexTheme.textMuted)
                                .lineLimit(1)
                                .truncationMode(.middle)
                                .textSelection(.enabled)
                        }

                        HStack {
                            Text("Historial de sesiones (JSON):")
                                .font(.system(size: 12.5))
                                .foregroundColor(ApexTheme.textSecondary)
                            Spacer()
                            Button("Abrir en Finder") {
                                NSWorkspace.shared.open(controller.sessionsDir)
                            }
                            .buttonStyle(.bordered)
                        }
                    }
                }

                ApexCard {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text("Registro del motor")
                                .font(.system(size: 13, weight: .semibold))
                                .foregroundColor(ApexTheme.textPrimary)
                            Spacer()
                            Button("Actualizar") { controller.refreshLogs() }
                                .buttonStyle(.bordered)
                        }
                        ScrollView {
                            Text(controller.stackLogPreview.isEmpty ? "Pulsa 'Actualizar' para ver los últimos eventos del motor." : controller.stackLogPreview)
                                .font(.system(size: 11, design: .monospaced))
                                .foregroundColor(ApexTheme.textSecondary)
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(10)
                        }
                        .frame(height: 220)
                        .background(RoundedRectangle(cornerRadius: 8).fill(ApexTheme.surface0))
                    }
                }
            }
            .padding(20)
        }
        .background(ApexTheme.surface0)
        .onAppear { controller.refreshLogs() }
    }
}

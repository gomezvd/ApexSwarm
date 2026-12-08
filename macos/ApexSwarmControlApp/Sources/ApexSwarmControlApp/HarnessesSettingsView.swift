import AppKit
import SwiftUI

struct HarnessesView: View {
    @ObservedObject var controller: StackController
    @ObservedObject private var l10n = AppLocalization.shared

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                VStack(alignment: .leading, spacing: 4) {
                    Text(L("Integraciones y API Local", "Integrations & Local API"))
                        .font(.system(size: 20, weight: .bold))
                        .foregroundColor(ApexTheme.textPrimary)
                    Text(L(
                        "Usa ApexSwarm desde tus herramientas de desarrollo favoritas mediante API compatible con OpenAI.",
                        "Use ApexSwarm from your favorite dev tools via an OpenAI-compatible API."
                    ))
                        .font(.system(size: 12.5))
                        .foregroundColor(ApexTheme.textSecondary)
                }

                ApexCard(highlight: true) {
                    HStack {
                        VStack(alignment: .leading, spacing: 4) {
                            Text(L("DIRECCIÓN API LOCAL", "LOCAL API ENDPOINT"))
                                .font(.system(size: 10, weight: .semibold))
                                .foregroundColor(ApexTheme.textMuted)
                            Text("\(controller.proxyBaseURL)/v1")
                                .font(.system(size: 16, weight: .bold, design: .monospaced))
                                .foregroundColor(ApexTheme.accentBright)
                                .textSelection(.enabled)
                            Text(L("Modelos disponibles: apex-swarm-auto · apex-swarm-max · apex-swarm-fast", "Available models: apex-swarm-auto · apex-swarm-max · apex-swarm-fast"))
                                .font(.system(size: 11.5))
                                .foregroundColor(ApexTheme.textSecondary)
                        }
                        Spacer()
                        Button(L("Copiar URL", "Copy URL")) {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString("\(controller.proxyBaseURL)/v1", forType: .string)
                            controller.showToast(L("Dirección API copiada", "API URL copied"))
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(ApexTheme.accent)
                    }
                }

                ApexCard(highlight: true) {
                    VStack(alignment: .leading, spacing: 10) {
                        HStack {
                            Label(L("Harness Open-Source Integrado en Estudio (ACP + MCP)", "Integrated Open-Source Studio Harness (ACP + MCP)"), systemImage: "cpu.fill")
                                .font(.system(size: 13.5, weight: .semibold))
                                .foregroundColor(ApexTheme.textPrimary)
                            Spacer()
                            Text("\(L("Activo", "Active")): \(controller.effectiveHarnessBackend.shortBadge)")
                                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                .foregroundColor(ApexTheme.accentBright)
                        }
                        Text(controller.effectiveHarnessBackend.localizedDescription)
                            .font(.system(size: 11.5))
                            .foregroundColor(ApexTheme.textSecondary)
                        HStack(spacing: 12) {
                            StatusPill(
                                text: controller.isHarnessBackendAvailable(.opencode) ? L("OpenCode v2 ACP listo", "OpenCode v2 ACP ready") : L("OpenCode v2 no instalado", "OpenCode v2 not installed"),
                                dotColor: controller.isHarnessBackendAvailable(.opencode) ? ApexTheme.ok : ApexTheme.warn
                            )
                            StatusPill(
                                text: controller.isHarnessBackendAvailable(.omp) ? L("OMP v19.4 Swarm listo", "OMP v19.4 Swarm ready") : L("OMP v19.4 no instalado", "OMP v19.4 not installed"),
                                dotColor: controller.isHarnessBackendAvailable(.omp) ? ApexTheme.ok : ApexTheme.warn
                            )
                            StatusPill(
                                text: controller.isApexMCPServerPresent ? "MCP apexswarm (4 tools)" : L("MCP no disponible", "MCP unavailable"),
                                dotColor: controller.isApexMCPServerPresent ? ApexTheme.ok : ApexTheme.warn
                            )
                            Spacer()
                        }
                        Divider().background(ApexTheme.hairline)
                        HStack(spacing: 10) {
                            Text(L("Política de permisos ACP:", "ACP permission policy:"))
                                .font(.system(size: 11.5, weight: .medium))
                                .foregroundColor(ApexTheme.textSecondary)
                            Picker("", selection: $controller.harnessPermissionPolicy) {
                                ForEach(HarnessPermissionPolicy.allCases) { pol in
                                    Text(L(pol.titleES, pol.titleEN)).tag(pol)
                                }
                            }
                            .pickerStyle(.segmented)
                            .labelsHidden()
                        }
                    }
                }

                let harnessCols = Array(
                    repeating: GridItem(.flexible()),
                    count: controller.isPiBinaryInstalled ? 3 : 2
                )
                LazyVGrid(columns: harnessCols, spacing: 12) {
                    harnessCard(
                        name: "OpenCode 2",
                        desc: L("Asistente de ingeniería en terminal con verificación automática de sintaxis y herramientas.", "Terminal engineering assistant with automatic syntax verification and tools."),
                        script: "launch_opencode_apexswarm.sh"
                    )
                    if controller.isPiBinaryInstalled {
                        harnessCard(
                            name: "Pi Coding Agent",
                            desc: L("Agente de desarrollo con streaming continuo y selección automática de profundidad.", "Development agent with continuous streaming and automatic depth selection."),
                            script: "launch_pi_apexswarm.sh"
                        )
                    }
                    harnessCard(
                        name: "Oh My Pi (OMP v19.4)",
                        desc: L("Entorno multi-agente conectado directamente a ApexSwarm en local.", "Multi-agent environment connected directly to local ApexSwarm."),
                        script: "launch_omp_apexswarm.sh"
                    )
                }

                ApexCard {
                    VStack(alignment: .leading, spacing: 8) {
                        Text(L("Configuración para cualquier cliente OpenAI", "Configuration for any OpenAI client"))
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
                Button(L("Abrir en Terminal", "Open in Terminal")) {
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
    @ObservedObject private var l10n = AppLocalization.shared

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                VStack(alignment: .leading, spacing: 4) {
                    Text(L("Motor y Ajustes", "Engine & Settings"))
                        .font(.system(size: 20, weight: .bold))
                        .foregroundColor(ApexTheme.textPrimary)
                    Text(L("Control del motor local de inferencia y opciones de rendimiento.", "Local inference engine control and performance settings."))
                        .font(.system(size: 12.5))
                        .foregroundColor(ApexTheme.textSecondary)
                }

                ApexCard(highlight: true) {
                    HStack(spacing: 12) {
                        StatusPill(
                            text: controller.isOnline
                                ? L("\(controller.activeEngineKind.shortTitle) activo (:\(controller.activeBackendPort) + :\(controller.proxyPort))", "\(controller.activeEngineKind.shortTitle) active (:\(controller.activeBackendPort) + :\(controller.proxyPort))")
                                : L("Motor detenido", "Engine stopped"),
                            dotColor: controller.isOnline ? ApexTheme.ok : ApexTheme.err
                        )
                        Spacer()
                        if !controller.isOnline {
                            Button(L("Iniciar", "Start")) { controller.startStack() }
                                .buttonStyle(.borderedProminent)
                                .tint(ApexTheme.accent)
                                .disabled(controller.stackBusy)
                        } else {
                            Button(L("Reiniciar", "Restart")) { controller.restartStack() }
                                .buttonStyle(.bordered)
                                .disabled(controller.stackBusy)
                            Button(L("Detener", "Stop")) { controller.stopStack() }
                                .buttonStyle(.bordered)
                                .tint(ApexTheme.err)
                                .disabled(controller.stackBusy)
                        }
                    }
                }

                ApexCard {
                    VStack(alignment: .leading, spacing: 12) {
                        Text(L("Motor de inferencia", "Inference Engine"))
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundColor(ApexTheme.textPrimary)

                        HStack {
                            VStack(alignment: .leading, spacing: 3) {
                                Text(L("Backend local:", "Local backend:"))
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

                        if controller.hasPendingRestartSettings {
                            HStack(spacing: 10) {
                                Image(systemName: "arrow.triangle.2.circlepath")
                                    .foregroundColor(ApexTheme.warn)
                                Text(L("Has modificado ajustes del motor (backend, modo Eco o carriles). Reinicia para aplicar los cambios.", "You modified engine settings (backend, Eco mode, or lanes). Restart to apply changes."))
                                    .font(.system(size: 11.5, weight: .medium))
                                    .foregroundColor(ApexTheme.textPrimary)
                                Spacer()
                                Button(L("Reiniciar para aplicar", "Restart to apply")) { controller.restartStack() }
                                    .buttonStyle(.borderedProminent)
                                    .tint(ApexTheme.accent)
                                    .disabled(controller.stackBusy)
                            }
                            .padding(10)
                            .background(
                                RoundedRectangle(cornerRadius: 8)
                                    .fill(ApexTheme.warn.opacity(0.14))
                                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(ApexTheme.warn.opacity(0.45), lineWidth: 1))
                            )
                        }

                        HStack(spacing: 10) {
                            Text(L("Instalar o gestionar componentes locales, motores (Splash / TensorFold EXL3) y modelos:", "Install or manage local components, engines (Splash / TensorFold EXL3), and models:"))
                                .font(.system(size: 11.5))
                                .foregroundColor(ApexTheme.textSecondary)
                            Spacer()
                            Button(L("Asistente de instalación y modelos", "Setup & Models Wizard")) {
                                if controller.selectedEngine == .tensorfold {
                                    controller.selectedInstallProfile = .exl3
                                }
                                controller.checkSetupStatus(openWizardIfMissing: false)
                                controller.showSetupWizard = true
                            }
                            .buttonStyle(.bordered)
                        }

                        Divider().overlay(ApexTheme.hairline)

                        Text(L("Perfil de cómputo y térmico", "Compute & Thermal Profile"))
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundColor(ApexTheme.textPrimary)

                        HStack {
                            VStack(alignment: .leading, spacing: 3) {
                                Text(L("Modo Silencioso / Eco (menor temperatura)", "Quiet / Eco Mode (lower thermals)"))
                                    .font(.system(size: 12.5, weight: .medium))
                                    .foregroundColor(ApexTheme.textPrimary)
                                Text(L("Limita Splash a 4 carriles concurrentes y activa cascada rápida agresiva (-55% a -70% consumo térmico).", "Limits Splash to 4 concurrent lanes and enables aggressive fast cascade (-55% to -70% thermal draw)."))
                                    .font(.system(size: 11))
                                    .foregroundColor(ApexTheme.textMuted)
                            }
                            Spacer()
                            Toggle("", isOn: $controller.ecoModeEnabled)
                                .toggleStyle(.switch)
                                .labelsHidden()
                        }

                        HStack {
                            Text(L("Capacidad máxima en modo profundo:", "Max capacity in deep mode:"))
                                .font(.system(size: 12.5))
                                .foregroundColor(ApexTheme.textSecondary)
                            Spacer()
                            Picker("", selection: $controller.deepLanesSetting) {
                                Text(L("Equilibrado (12 carriles)", "Balanced (12 lanes)")).tag(12)
                                Text(L("Máxima precisión (20 carriles)", "Max precision (20 lanes)")).tag(20)
                            }
                            .frame(width: 225)
                        }

                        HStack {
                            Text(L("Carriles en integraciones de código:", "Coding integration lanes:"))
                                .font(.system(size: 12.5))
                                .foregroundColor(ApexTheme.textSecondary)
                            Spacer()
                            Stepper("\(controller.toolLanesSetting) \(L("carriles", "lanes"))", value: $controller.toolLanesSetting, in: 4...12, step: 2)
                                .frame(width: 150)
                        }

                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Text(L("Carpeta para guardar artefactos:", "Artifacts export folder:"))
                                    .font(.system(size: 12.5))
                                    .foregroundColor(ApexTheme.textSecondary)
                                Spacer()
                                Button(L("Elegir carpeta...", "Choose folder...")) {
                                    controller.chooseArtifactsFolder()
                                }
                                .buttonStyle(.borderedProminent)
                                .tint(ApexTheme.accent)
                                Button(L("Abrir", "Open")) {
                                    controller.openArtifactsFolderInFinder()
                                }
                                .buttonStyle(.bordered)
                                if !controller.artifactsOutputDirPath.isEmpty {
                                    Button(L("Por defecto", "Default")) {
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
                            Text(L("Historial de sesiones (JSON):", "Session history (JSON):"))
                                .font(.system(size: 12.5))
                                .foregroundColor(ApexTheme.textSecondary)
                            Spacer()
                            Button(L("Abrir en Finder", "Open in Finder")) {
                                NSWorkspace.shared.open(controller.sessionsDir)
                            }
                            .buttonStyle(.bordered)
                        }
                    }
                }

                ApexCard {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text(L("Registro del motor", "Engine Logs"))
                                .font(.system(size: 13, weight: .semibold))
                                .foregroundColor(ApexTheme.textPrimary)
                            Spacer()
                            Button(L("Actualizar", "Refresh")) { controller.refreshLogs() }
                                .buttonStyle(.bordered)
                        }
                        ScrollView {
                            Text(controller.stackLogPreview.isEmpty ? L("Pulsa 'Actualizar' para ver los últimos eventos del motor.", "Click 'Refresh' to inspect the latest engine events.") : controller.stackLogPreview)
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

import SwiftUI

/// Native first-run Setup Wizard shown automatically on any Mac where Splash 1.7.3,
/// the lightweight proxy venv, Inkling-2-Mini NVFP4, or DFlash2 have not yet been downloaded.
struct SetupWizardView: View {
    @ObservedObject var controller: StackController
    @ObservedObject private var l10n = AppLocalization.shared

    var body: some View {
        ZStack {
            ApexTheme.surface0.ignoresSafeArea()

            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                HStack(spacing: 14) {
                    ApexLogoMark(size: 46)
                    VStack(alignment: .leading, spacing: 3) {
                        Text(L("Configuración inicial de ApexSwarm", "ApexSwarm Initial Setup"))
                            .font(.system(size: 20, weight: .bold))
                            .foregroundColor(ApexTheme.textPrimary)
                        Text(L(
                            "La app solo incluye nuestro código (~3 MB). Descarga ahora los componentes abiertos desde fuentes oficiales para ejecutar IA local con visión en tu Mac.",
                            "The app only includes our code (~3 MB). Download open components from official sources to run local AI with vision on your Mac."
                        ))
                            .font(.system(size: 12.5))
                            .foregroundColor(ApexTheme.textSecondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer()
                    LanguageSwitcherPill(compact: true)
                    if controller.setupStatus?.ready == true && !controller.isInstallingSetup {
                        Button(action: { controller.showSetupWizard = false }) {
                            Image(systemName: "xmark")
                                .foregroundColor(ApexTheme.textMuted)
                        }
                        .buttonStyle(.plain)
                    }
                }

                ApexCard {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text(L("Perfil de motor y modelo:", "Engine & model profile:"))
                                .font(.system(size: 12, weight: .semibold))
                                .foregroundColor(ApexTheme.textPrimary)
                            Spacer()
                            Picker("", selection: $controller.selectedInstallProfile) {
                                ForEach(ApexInstallProfile.allCases) { prof in
                                    Text(prof.title).tag(prof)
                                }
                            }
                            .frame(width: 390)
                            .disabled(controller.isInstallingSetup)
                        }
                        Text(controller.selectedInstallProfile.subtitle)
                            .font(.system(size: 11))
                            .foregroundColor(ApexTheme.textMuted)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }

                if let st = controller.setupStatus, let ram = st.ram_gb {
                    let profileSummary: String = {
                        switch st.model_profile {
                        case "exl3": return "EXL3 2.50bpw Rápido / Baja VRAM (TensorFold PR5610 · 8L máx)"
                        case "nvfp4": return "NVFP4 oficial (Splash · 8L)"
                        case "gguf_gsq_iq3s", "gguf_iq3": return "GGUF GSQ-RCO IQ3_S (24 GB · Eco 4L)"
                        default: return "GGUF GSQ-RCO Q2_K_XL (16 GB · Eco 2L)"
                        }
                    }()
                    HStack(spacing: 10) {
                        Image(systemName: "memorychip")
                            .foregroundColor(ApexTheme.accentBright)
                        Text(L("Mac detectado: \(ram) GB RAM · Perfil activo: \(profileSummary)", "Detected Mac: \(ram) GB RAM · Active profile: \(profileSummary)"))
                            .font(.system(size: 11.5, weight: .semibold))
                            .foregroundColor(ApexTheme.accentBright)
                        Spacer()
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 8)
                    .background(RoundedRectangle(cornerRadius: 8).fill(ApexTheme.accentSoft))
                }

                ApexCard {
                    VStack(alignment: .leading, spacing: 11) {
                        if controller.selectedInstallProfile == .exl3 {
                            componentRow(
                                title: L("Motor TensorFold PR5610 (Metal 4 NAX / Metal 3 EXL3 · 8L máx)", "TensorFold PR5610 Engine (Metal 4 NAX / Metal 3 EXL3 · 8L max)"),
                                source: "GitHub · grantoverton/TensorFold-pr (inkling2-exl3) · Zig 0.17.0 · ~26 MB",
                                installed: controller.setupStatus?.tensorfold_ok == true
                            )
                            Divider().overlay(ApexTheme.hairline)
                            componentRow(
                                title: L("Entorno ligero del proxy ApexSwarm", "Lightweight ApexSwarm proxy runtime"),
                                source: "PyPI · fastapi, uvicorn, aiohttp, huggingface_hub · ~15 MB",
                                installed: controller.setupStatus?.venv_ok == true
                            )
                            Divider().overlay(ApexTheme.hairline)
                            componentRow(
                                title: controller.setupStatus?.model_label ?? L("Inkling-2-Mini EXL3 2.50bpw + DFlash2 + Visión (TensorFold PR5610)", "Inkling-2-Mini EXL3 2.50bpw + DFlash2 + Vision (TensorFold PR5610)"),
                                source: controller.setupStatus?.model_source ?? "Hugging Face · grant-ai/Inkling-2-Mini-EXL3 · ~9.6 GB",
                                installed: controller.setupStatus?.model_ok == true && controller.setupStatus?.draft_ok == true
                            )
                        } else {
                            componentRow(
                                title: L("Motor Splash 1.7.3 (Metal + Visión + Python 3.13)", "Splash 1.7.3 Engine (Metal + Vision + Python 3.13)"),
                                source: "GitHub Releases · incoai/splash · ~103 MB · SHA256",
                                installed: controller.setupStatus?.splash_ok == true
                            )
                            Divider().overlay(ApexTheme.hairline)
                            componentRow(
                                title: L("Entorno ligero del proxy ApexSwarm", "Lightweight ApexSwarm proxy runtime"),
                                source: "PyPI · fastapi, uvicorn, aiohttp · ~15 MB",
                                installed: controller.setupStatus?.venv_ok == true
                            )
                            Divider().overlay(ApexTheme.hairline)
                            componentRow(
                                title: controller.setupStatus?.model_label ?? L("Modelo Inkling-2-Mini (NVFP4 + MXFP8 + Visión)", "Inkling-2-Mini Model (NVFP4 + MXFP8 + Vision)"),
                                source: controller.setupStatus?.model_source ?? "Hugging Face · thinkingmachines/Inkling-2-Mini · ~20.0 GB",
                                installed: controller.setupStatus?.model_ok == true
                            )
                            Divider().overlay(ApexTheme.hairline)
                            componentRow(
                                title: L("Acelerador especulativo DFlash2", "DFlash2 Speculative Accelerator"),
                                source: "Hugging Face · incoai/Inkling-2-Mini-DFlash2 · ~944 MB",
                                installed: controller.setupStatus?.draft_ok == true
                            )
                        }
                    }
                }

                if let st = controller.setupStatus {
                    let reqGb = st.required_disk_gb ?? 22.0
                    HStack(spacing: 12) {
                        Image(systemName: "internaldrive")
                            .foregroundColor(st.free_gb >= reqGb ? ApexTheme.ok : ApexTheme.warn)
                        Text(String(format: L("Espacio libre: %.1f GB (necesario ~%.0f GB) · Destino: ~/Library/Application Support/ApexSwarm", "Free space: %.1f GB (required ~%.0f GB) · Path: ~/Library/Application Support/ApexSwarm"), st.free_gb, reqGb))
                            .font(.system(size: 11.5))
                            .foregroundColor(ApexTheme.textSecondary)
                        Spacer()
                    }
                }

                if controller.isInstallingSetup || controller.setupProgress > 0 {
                    ApexCard(highlight: true) {
                        VStack(alignment: .leading, spacing: 8) {
                            HStack {
                                Text(controller.setupStepLabel.isEmpty ? L("Preparando instalación...", "Preparing installation...") : controller.setupStepLabel)
                                    .font(.system(size: 12.5, weight: .semibold))
                                    .foregroundColor(ApexTheme.textPrimary)
                                Spacer()
                                Text("\(Int(controller.setupProgress))%")
                                    .font(.system(size: 12, weight: .bold, design: .monospaced))
                                    .foregroundColor(ApexTheme.accentBright)
                            }
                            ProgressView(value: controller.setupProgress, total: 100.0)
                                .tint(ApexTheme.accent)
                            if !controller.setupLog.isEmpty {
                                ScrollView {
                                    Text(controller.setupLog)
                                        .font(.system(size: 10.5, design: .monospaced))
                                        .foregroundColor(ApexTheme.textMuted)
                                        .frame(maxWidth: .infinity, alignment: .leading)
                                        .textSelection(.enabled)
                                }
                                .frame(height: 110)
                                .padding(8)
                                .background(RoundedRectangle(cornerRadius: 8).fill(ApexTheme.surface0))
                            }
                        }
                    }
                }

                if let err = controller.setupError {
                    Text(err)
                        .font(.system(size: 12))
                        .foregroundColor(ApexTheme.err)
                        .padding(10)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(RoundedRectangle(cornerRadius: 8).fill(ApexTheme.surface2))
                }

                HStack(spacing: 12) {
                    if !controller.isInstallingSetup {
                        Button(L("Comprobar de nuevo", "Check again")) {
                            controller.checkSetupStatus(openWizardIfMissing: false)
                        }
                        .buttonStyle(.bordered)

                        if controller.setupStatus?.ready != true {
                            Button(L("Omitir por ahora", "Skip for now")) {
                                controller.showSetupWizard = false
                            }
                            .buttonStyle(.plain)
                            .foregroundColor(ApexTheme.textMuted)
                        }
                    }

                    Spacer()

                    if controller.setupStatus?.ready == true {
                        Button(L("Continuar a ApexSwarm", "Continue to ApexSwarm")) {
                            if controller.selectedInstallProfile == .exl3 {
                                controller.selectedEngine = .tensorfold
                            }
                            controller.showSetupWizard = false
                            if !controller.isOnline { controller.startStack() }
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(ApexTheme.accent)
                    } else {
                        Button(controller.isInstallingSetup ? L("Descargando...", "Downloading...") : L("Descargar e instalar componentes", "Download & install components")) {
                            controller.runSetupInstaller()
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(ApexTheme.accent)
                        .disabled(controller.isInstallingSetup)
                    }
                }
            }
                .padding(28)
                .frame(maxWidth: 680)
                .background(
                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                        .fill(ApexTheme.surface1)
                        .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).stroke(ApexTheme.hairlineStrong, lineWidth: 1))
                )
                .shadow(color: Color.black.opacity(0.5), radius: 30)
                .padding(24)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    private func componentRow(title: String, source: String, installed: Bool) -> some View {
        HStack(spacing: 12) {
            Image(systemName: installed ? "checkmark.circle.fill" : "arrow.down.circle")
                .font(.system(size: 16))
                .foregroundColor(installed ? ApexTheme.ok : ApexTheme.accent)
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.system(size: 12.5, weight: .semibold))
                    .foregroundColor(ApexTheme.textPrimary)
                Text(source)
                    .font(.system(size: 11))
                    .foregroundColor(ApexTheme.textMuted)
            }
            Spacer()
            Text(installed ? L("Instalado", "Installed") : L("Pendiente", "Pending"))
                .font(.system(size: 11, weight: .semibold))
                .foregroundColor(installed ? ApexTheme.ok : ApexTheme.textSecondary)
        }
    }
}

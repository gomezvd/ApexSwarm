import Foundation
import SwiftUI

enum AppLanguage: String, CaseIterable, Identifiable {
    case es = "es"
    case en = "en"

    static let userDefaultsKey = "apex_app_language"

    var id: String { rawValue }

    var shortCode: String {
        switch self {
        case .es: return "ES"
        case .en: return "EN"
        }
    }

    var displayName: String {
        switch self {
        case .es: return "Español"
        case .en: return "English"
        }
    }

    static var systemDefault: AppLanguage {
        let preferred = Locale.preferredLanguages.first?.lowercased() ?? "es"
        return preferred.hasPrefix("en") ? .en : .es
    }
}

@MainActor
final class AppLocalization: ObservableObject {
    static let shared = AppLocalization()

    nonisolated(unsafe) private static var _current: AppLanguage = {
        if let raw = UserDefaults.standard.string(forKey: AppLanguage.userDefaultsKey),
           let saved = AppLanguage(rawValue: raw) {
            return saved
        }
        return AppLanguage.systemDefault
    }()

    nonisolated static var current: AppLanguage { _current }

    @Published var language: AppLanguage {
        willSet {
            Self._current = newValue
            UserDefaults.standard.set(newValue.rawValue, forKey: AppLanguage.userDefaultsKey)
        }
    }

    private init() {
        self.language = Self._current
    }

    func setLanguage(_ lang: AppLanguage) {
        guard language != lang else { return }
        language = lang
    }
}

/// Fast, nonisolated-safe live localization helper (Spanish default / English toggle).
/// Views displaying translated text should observe `AppLocalization.shared` to re-render immediately.
func L(_ es: String, _ en: String) -> String {
    AppLocalization.current == .en ? en : es
}

/// Translates common backend-provided Spanish status badges when English UI is selected.
func localizeBackendStatus(_ raw: String) -> String {
    guard AppLocalization.current == .en else { return raw }
    let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
    switch trimmed {
    case "Listo": return "Ready"
    case "Listo para trabajar": return "Ready to work"
    case "Sin conexión": return "Offline"
    case "Desconectado": return "Disconnected"
    case "Detenido": return "Stopped"
    case "En reposo": return "Idle"
    case "Iniciando…", "Iniciando...": return "Starting…"
    case "Generando…", "Generando...": return "Generating…"
    case "Razonando…", "Razonando...": return "Reasoning…"
    case "Verificando…", "Verificando...": return "Verifying…"
    case "Procesando…", "Procesando...": return "Processing…"
    case "Trabajando…", "Trabajando...": return "Working…"
    case "Verificado": return "Verified"
    case "Activo": return "Active"
    default:
        var out = raw
        out = out.replacingOccurrences(of: "Listo", with: "Ready")
        out = out.replacingOccurrences(of: "Sin conexión", with: "Offline")
        out = out.replacingOccurrences(of: "En reposo", with: "Idle")
        out = out.replacingOccurrences(of: "Generando", with: "Generating")
        out = out.replacingOccurrences(of: "Razonando", with: "Reasoning")
        out = out.replacingOccurrences(of: "Verificando", with: "Verifying")
        out = out.replacingOccurrences(of: "carriles", with: "lanes")
        out = out.replacingOccurrences(of: "activos", with: "active")
        return out
    }
}

extension HarnessBackendKind {
    var localizedTitle: String {
        switch self {
        case .opencode: return "OpenCode v2 (Studio)"
        case .omp: return "OMP v19.4 (Swarm)"
        case .directApex: return L("Directo (Sin Harness)", "Direct (No Harness)")
        }
    }

    var localizedDescription: String {
        switch self {
        case .opencode:
            return L(
                "Harness ACP/IDE generalista con edición quirúrgica, bash, diffs y herramientas MCP.",
                "General-purpose ACP/IDE harness with surgical editing, bash, diffs, and MCP tools."
            )
        case .omp:
            return L(
                "Harness multi-agente con roles smol/plan/slow, subagentes en paralelo y mínimo gasto de tokens.",
                "Multi-agent harness with smol/plan/slow roles, parallel subagents, and minimal token usage."
            )
        case .directApex:
            return L(
                "Conexión directa SSE a /v1/chat/completions sin loop de herramientas local.",
                "Direct SSE connection to /v1/chat/completions without a local tool loop."
            )
        }
    }
}

/// Compact live ES/EN language switcher pill matching the ApexTheme sidebar aesthetic.
struct LanguageSwitcherPill: View {
    @ObservedObject private var l10n = AppLocalization.shared
    var compact: Bool = false

    var body: some View {
        if compact {
            HStack(spacing: 4) {
                Image(systemName: "globe")
                    .font(.system(size: 10.5, weight: .semibold))
                    .foregroundColor(ApexTheme.textMuted)
                segmentedButtons
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 4)
            .background(
                Capsule()
                    .fill(ApexTheme.surface2)
                    .overlay(Capsule().stroke(ApexTheme.hairline, lineWidth: 1))
            )
        } else {
            HStack(spacing: 6) {
                Image(systemName: "globe")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundColor(ApexTheme.textMuted)
                Text(L("Idioma", "Language"))
                    .font(.system(size: 10.5, weight: .semibold))
                    .foregroundColor(ApexTheme.textSecondary)
                Spacer()
                segmentedButtons
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(
                RoundedRectangle(cornerRadius: 9)
                    .fill(ApexTheme.surface2)
                    .overlay(RoundedRectangle(cornerRadius: 9).stroke(ApexTheme.hairline, lineWidth: 1))
            )
        }
    }

    private var segmentedButtons: some View {
        HStack(spacing: 2) {
            ForEach(AppLanguage.allCases) { lang in
                let active = l10n.language == lang
                Button(action: { l10n.setLanguage(lang) }) {
                    Text(lang.shortCode)
                        .font(.system(size: 10, weight: active ? .bold : .medium, design: .monospaced))
                        .foregroundColor(active ? .white : ApexTheme.textSecondary)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2.5)
                        .background(Capsule().fill(active ? ApexTheme.accent : Color.clear))
                }
                .buttonStyle(.plain)
                .help(lang.displayName)
            }
        }
        .padding(2)
        .background(
            Capsule()
                .fill(ApexTheme.surface0)
                .overlay(Capsule().stroke(ApexTheme.hairline, lineWidth: 1))
        )
    }
}

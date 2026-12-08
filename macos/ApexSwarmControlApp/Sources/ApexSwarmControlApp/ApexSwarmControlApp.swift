import AppKit
import SwiftUI

@main
struct ApexSwarmControlApp: App {
    @StateObject private var controller = StackController()
    @NSApplicationDelegateAdaptor(StackLifecycleDelegate.self) private var lifecycle

    var body: some Scene {
        WindowGroup("ApexSwarm Control", id: "main") {
            MainControlShell(controller: controller)
                .frame(minWidth: 1060, minHeight: 700)
                .preferredColorScheme(.dark)
                .onAppear { lifecycle.controller = controller }
        }
        .windowStyle(.titleBar)

        MenuBarExtra {
            MenuBarControlsView(controller: controller, lifecycle: lifecycle)
        } label: {
            Image(systemName: controller.isOnline ? "triangle.fill" : "bolt.slash")
        }
    }
}

private struct MenuBarControlsView: View {
    @ObservedObject var controller: StackController
    let lifecycle: StackLifecycleDelegate
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                ApexLogoMark(size: 16)
                Text("ApexSwarm Control")
                    .font(.system(size: 12.5, weight: .bold))
            }
            MenuTelemetrySummary(telemetry: controller.telemetry)
            Divider()
            Button("Abrir Ventana") {
                NSApp.activate(ignoringOtherApps: true)
                if let win = NSApp.windows.first(where: {
                    $0.canBecomeMain && !($0 is NSPanel) && $0.level == .normal
                }) {
                    if win.isMiniaturized { win.deminiaturize(nil) }
                    win.makeKeyAndOrderFront(nil)
                } else {
                    openWindow(id: "main")
                }
            }
            Button(controller.isOnline ? "Reiniciar Motor" : "Iniciar Motor") {
                if controller.isOnline { controller.restartStack() } else { controller.startStack() }
            }
            if controller.isOnline {
                Button("Detener Motor") { controller.stopStack() }
            }
            Divider()
            Button("Salir") { NSApp.terminate(nil) }
        }
        .padding(8)
        .onAppear { lifecycle.controller = controller }
    }
}

@MainActor
final class StackLifecycleDelegate: NSObject, NSApplicationDelegate {
    weak var controller: StackController?

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard let controller else { return .terminateNow }
        Task {
            let stopped = await controller.stopOwnedStackBeforeQuitting()
            sender.reply(toApplicationShouldTerminate: stopped)
        }
        return .terminateLater
    }
}

struct MainControlShell: View {
    @ObservedObject var controller: StackController

    var body: some View {
        ZStack(alignment: .bottomTrailing) {
            HStack(spacing: 0) {
                navigationRail
                Divider().background(ApexTheme.hairline)
                Group {
                    switch controller.selectedTab {
                    case .chatStudio:
                        ChatStudioView(controller: controller)
                    case .swarm:
                        SwarmStudioView(swarm: controller.swarmCoordinator)
                    case .telemetry:
                        TelemetryDashboardView(telemetry: controller.telemetry)
                    case .harnesses:
                        HarnessesView(controller: controller)
                    case .settings:
                        SettingsView(controller: controller)
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
            .background(ApexTheme.surface0)

            if controller.showSetupWizard {
                SetupWizardView(controller: controller)
                    .transition(.opacity)
            }

            if let toast = controller.statusToast {
                Text(toast)
                    .font(.system(size: 12, weight: .medium))
                    .foregroundColor(ApexTheme.textPrimary)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 8)
                    .background(
                        Capsule()
                            .fill(ApexTheme.surface3)
                            .overlay(Capsule().stroke(ApexTheme.accentBorder, lineWidth: 1))
                            .shadow(color: Color.black.opacity(0.45), radius: 10)
                    )
                    .padding(18)
            }
        }
    }

    private var navigationRail: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 10) {
                ApexLogoMark(size: 30)
                VStack(alignment: .leading, spacing: 1) {
                    Text("ApexSwarm")
                        .font(.system(size: 14, weight: .bold))
                        .foregroundColor(ApexTheme.textPrimary)
                    Text("Control")
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundColor(ApexTheme.textMuted)
                }
            }
            .padding(.horizontal, 12)
            .padding(.top, 14)
            .padding(.bottom, 12)

            ForEach(ApexControlTab.allCases) { tab in
                Button(action: { controller.selectedTab = tab }) {
                    HStack(spacing: 9) {
                        Image(systemName: tab.icon)
                            .font(.system(size: 13))
                            .frame(width: 18)
                        Text(tab.rawValue)
                            .font(.system(size: 12.5, weight: controller.selectedTab == tab ? .semibold : .regular))
                        Spacer()
                        if tab == .swarm, controller.swarmCoordinator.activeWorkingAgentCount > 0 {
                            Text("\(controller.swarmCoordinator.activeWorkingAgentCount)")
                                .font(.system(size: 10, weight: .bold))
                                .foregroundColor(.white)
                                .padding(.horizontal, 6)
                                .padding(.vertical, 1.5)
                                .background(Capsule().fill(ApexTheme.accent))
                        }
                    }
                    .foregroundColor(controller.selectedTab == tab ? ApexTheme.accentBright : ApexTheme.textSecondary)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 9)
                    .background(
                        RoundedRectangle(cornerRadius: 8)
                            .fill(controller.selectedTab == tab ? ApexTheme.accentSoft : Color.clear)
                    )
                }
                .buttonStyle(.plain)
                .padding(.horizontal, 8)
            }

            Spacer()

            // Active Embedded Harness Card (always visible on every tab)
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Circle()
                        .fill(controller.effectiveHarnessBackend == .directApex ? ApexTheme.warn : ApexTheme.ok)
                        .frame(width: 6.5, height: 6.5)
                    Text("HARNESS ACTIVO")
                        .font(.system(size: 9.5, weight: .bold))
                        .foregroundColor(ApexTheme.textMuted)
                }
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
                    HStack(spacing: 5) {
                        Text(controller.effectiveHarnessBackend.shortBadge)
                            .font(.system(size: 12, weight: .bold))
                            .foregroundColor(ApexTheme.accentBright)
                            .lineLimit(1)
                        Spacer()
                        Image(systemName: "chevron.up.chevron.down")
                            .font(.system(size: 9.5, weight: .semibold))
                            .foregroundColor(ApexTheme.textMuted)
                    }
                }
                .menuStyle(.borderlessButton)
                .disabled(controller.isGenerating)

                Text(
                    controller.effectiveHarnessBackend == .directApex
                        ? "SSE directo sin tools"
                        : (controller.isApexMCPServerPresent ? "ACP + MCP (Web·QA·Img)" : "ACP activo")
                )
                .font(.system(size: 10, design: .monospaced))
                .foregroundColor(ApexTheme.textSecondary)
                .lineLimit(1)
            }
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: 10)
                    .fill(ApexTheme.accentSoft)
                    .overlay(RoundedRectangle(cornerRadius: 10).stroke(ApexTheme.accentBorder, lineWidth: 1))
            )
            .padding(.horizontal, 10)
            .padding(.bottom, 2)

            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Circle()
                        .fill(controller.isOnline ? ApexTheme.ok : ApexTheme.err)
                        .frame(width: 6.5, height: 6.5)
                    Text(controller.isOnline ? "Motor listo" : "Desconectado")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundColor(ApexTheme.textPrimary)
                }
                SidebarTelemetrySummary(telemetry: controller.telemetry)
                if !controller.isOnline {
                    Button("Iniciar") { controller.startStack() }
                        .buttonStyle(.borderedProminent)
                        .tint(ApexTheme.accent)
                        .controlSize(.small)
                }
            }
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: 10)
                    .fill(ApexTheme.surface2)
                    .overlay(RoundedRectangle(cornerRadius: 10).stroke(ApexTheme.hairline, lineWidth: 1))
            )
            .padding(10)
        }
        .frame(width: 184)
        .background(ApexTheme.surface1)
    }
}

private struct MenuTelemetrySummary: View {
    @ObservedObject var telemetry: ApexTelemetryFeed

    var body: some View {
        if let values = telemetry.snapshot?.unified {
            Text(values.status)
                .font(.system(size: 11))
            let rate = values.aggregate_tps > 0 ? values.aggregate_tps : values.last_aggregate_tps
            Text(String(format: "%.0f tok/s · %.1f GB RAM", rate, values.active_memory_gb))
                .font(.system(size: 11, design: .monospaced))
        }
    }
}

private struct SidebarTelemetrySummary: View {
    @ObservedObject var telemetry: ApexTelemetryFeed

    var body: some View {
        if let values = telemetry.snapshot?.unified {
            Text(String(format: "%.1f GB · %d activos", values.active_memory_gb, values.active_lanes))
                .font(.system(size: 10.5, design: .monospaced))
                .foregroundColor(ApexTheme.textMuted)
        }
    }
}

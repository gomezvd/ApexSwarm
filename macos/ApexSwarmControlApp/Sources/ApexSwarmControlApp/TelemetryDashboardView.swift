import Darwin
import SwiftUI

struct TelemetryDashboardView: View {
    @ObservedObject var telemetry: ApexTelemetryFeed
    @ObservedObject private var l10n = AppLocalization.shared
    @State private var showInternalDetail: Bool = false

    private static let processorName: String? = {
        let field = "machdep.cpu.brand_string"
        var size = 0
        guard sysctlbyname(field, nil, &size, nil, 0) == 0, size > 1 else { return nil }
        var buffer = [CChar](repeating: 0, count: size)
        guard sysctlbyname(field, &buffer, &size, nil, 0) == 0 else { return nil }
        return String(cString: buffer)
    }()

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                // LEVEL 1 — UNIFIED VIEW ("APEXSWARM COMO UN TODO")
                unifiedHeader
                unifiedKpiGrid
                unifiedSessionSummary
                recentRunsCard

                // LEVEL 2 — EXPANDABLE TECHNICAL DRILL-DOWN
                DisclosureGroup(
                    isExpanded: $showInternalDetail,
                    content: {
                        VStack(alignment: .leading, spacing: 14) {
                            gpuLaneHeatmapCard
                            memoryBreakdownCard
                            if let lanes = telemetry.snapshot?.detail.lanes, !lanes.isEmpty {
                                activeLanesTable(lanes)
                            }
                            proxyStatsCard
                        }
                        .padding(.top, 10)
                    },
                    label: {
                        HStack(spacing: 8) {
                            Image(systemName: "cpu")
                                .foregroundColor(ApexTheme.accent)
                            Text(L("Carriles GPU, memoria KV y prefijo compartido", "GPU lanes, KV memory & shared prefix"))
                                .font(.system(size: 12.5, weight: .semibold))
                                .foregroundColor(ApexTheme.textPrimary)
                        }
                    }
                )
                .padding(14)
                .background(
                    RoundedRectangle(cornerRadius: 12)
                        .fill(ApexTheme.surface2)
                        .overlay(RoundedRectangle(cornerRadius: 12).stroke(ApexTheme.hairlineStrong, lineWidth: 1))
                )
            }
            .padding(20)
        }
        .background(ApexTheme.surface0)
    }

    private var unifiedHeader: some View {
        HStack {
            VStack(alignment: .leading, spacing: 4) {
                Text(L("Telemetría del Sistema", "System Telemetry"))
                    .font(.system(size: 20, weight: .bold))
                    .foregroundColor(ApexTheme.textPrimary)
                Text(Self.processorName ?? L("Estado y rendimiento de ApexSwarm", "ApexSwarm status and performance"))
                    .font(.system(size: 12))
                    .foregroundColor(ApexTheme.textSecondary)
            }
            Spacer()
            StatusPill(
                text: telemetry.snapshot.map { localizeBackendStatus($0.unified.status) } ?? L("Sin conexión", "Offline"),
                dotColor: telemetry.snapshot?.backend_ok == true ? ApexTheme.ok : ApexTheme.err
            )
        }
    }

    private var unifiedKpiGrid: some View {
        let u = telemetry.snapshot?.unified
        return LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible()), GridItem(.flexible()), GridItem(.flexible())], spacing: 12) {
            ApexCard(highlight: true) {
                VStack(alignment: .leading, spacing: 8) {
                    Text(L("RENDIMIENTO GLOBAL", "GLOBAL THROUGHPUT"))
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundColor(ApexTheme.textMuted)
                    let tps = (u?.aggregate_tps ?? 0) > 0 ? (u?.aggregate_tps ?? 0) : (u?.last_aggregate_tps ?? 0)
                    Text(tps > 0 ? String(format: "%.1f tok/s", tps) : L("En reposo", "Idle"))
                        .font(.system(size: 21, weight: .bold, design: .monospaced))
                        .foregroundColor(ApexTheme.accentBright)
                    SparklineView(values: telemetry.tpsHistory, color: ApexTheme.accent)
                        .frame(height: 36)
                }
            }

            ApexCard {
                VStack(alignment: .leading, spacing: 8) {
                    Text(L("ACELERACIÓN", "ACCELERATION"))
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundColor(ApexTheme.textMuted)
                    let x = u?.dflash2_speedup_x ?? 0
                    Text(x > 0 ? String(format: "×%.2f", x) : L("Activa", "Active"))
                        .font(.system(size: 21, weight: .bold, design: .monospaced))
                        .foregroundColor(ApexTheme.textPrimary)
                    Text(L("Tokens verificados por paso de GPU", "Verified tokens per GPU step"))
                        .font(.system(size: 11))
                        .foregroundColor(ApexTheme.textSecondary)
                }
            }

            ApexCard {
                VStack(alignment: .leading, spacing: 8) {
                    Text(L("ÚLTIMA RESPUESTA", "LAST RESPONSE"))
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundColor(ApexTheme.textMuted)
                    Text(u?.last_wall_sec ?? 0 > 0 ? String(format: "%.1fs", u?.last_wall_sec ?? 0) : "—")
                        .font(.system(size: 21, weight: .bold, design: .monospaced))
                        .foregroundColor(ApexTheme.textPrimary)
                    Text(u.map { localizeBackendStatus($0.last_verified_badge) } ?? L("Listo para trabajar", "Ready to work"))
                        .font(.system(size: 11, weight: .medium))
                        .foregroundColor(ApexTheme.textSecondary)
                        .lineLimit(1)
                }
            }

            ApexCard {
                VStack(alignment: .leading, spacing: 8) {
                    Text(L("MEMORIA GPU", "GPU MEMORY"))
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundColor(ApexTheme.textMuted)
                    let mem = u?.active_memory_gb ?? 0
                    let fallback = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824
                    let tot = u.flatMap { $0.total_memory_gb > 0 ? $0.total_memory_gb : nil } ?? fallback
                    let usage = min(max(mem / max(1, tot), 0), 1)
                    let highUsage = usage >= 0.8
                    Text(String(format: "%.1f GB", mem))
                        .font(.system(size: 21, weight: .bold, design: .monospaced))
                        .foregroundColor(highUsage ? ApexTheme.warn : ApexTheme.textPrimary)
                    ProgressView(value: usage)
                        .tint(highUsage ? ApexTheme.warn : ApexTheme.accent)
                    Text(L("de \(Int(tot)) GB", "of \(Int(tot)) GB"))
                        .font(.system(size: 10.5))
                        .foregroundColor(ApexTheme.textMuted)
                }
            }
        }
    }

    private var unifiedSessionSummary: some View {
        let u = telemetry.snapshot?.unified
        return ApexCard {
            HStack(spacing: 28) {
                summaryItem(L("Solicitudes", "Requests"), "\(u?.total_requests ?? 0)", false)
                summaryItem(L("Tiempo medio", "Avg Time"), u?.avg_wall_sec ?? 0 > 0 ? String(format: "%.1fs", u?.avg_wall_sec ?? 0) : "—", true)
                summaryItem(L("Cierres rápidos", "Fast Hits"), String(format: "%.0f%%", u?.cascade_fast_hit_pct ?? 0), false)
                summaryItem(L("Verificadas", "Verified"), u.map { String(format: "%.0f%%", $0.verified_pct) } ?? "—", false)
                summaryItem(L("Carga actual", "Active Load"), u.map { "\($0.active_lanes) / \($0.max_lanes)" } ?? "—", (u?.active_lanes ?? 0) > 0)
                Spacer()
            }
        }
    }

    private func summaryItem(_ label: String, _ value: String, _ accent: Bool) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(label)
                .font(.system(size: 10.5))
                .foregroundColor(ApexTheme.textMuted)
            Text(value)
                .font(.system(size: 15, weight: .semibold, design: .monospaced))
                .foregroundColor(accent ? ApexTheme.accentBright : ApexTheme.textPrimary)
        }
    }

    private var recentRunsCard: some View {
        let runs = telemetry.snapshot?.detail.recent_runs ?? []
        return ApexCard {
            VStack(alignment: .leading, spacing: 10) {
                Text(L("Actividad reciente", "Recent Activity"))
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundColor(ApexTheme.textPrimary)
                if runs.isEmpty {
                    Text(L("Aún no se han completado turnos en esta sesión.", "No turns completed yet in this session."))
                        .font(.system(size: 12))
                        .foregroundColor(ApexTheme.textMuted)
                } else {
                    ForEach(runs.reversed()) { r in
                        HStack {
                            StatusPill(text: r.kind, dotColor: ApexTheme.accent, subtle: true)
                            Text("\(r.lanes) \(L("carriles", "lanes"))")
                                .font(.system(size: 11.5, design: .monospaced))
                                .foregroundColor(ApexTheme.textSecondary)
                            Spacer()
                            Text("\(r.tokens) tok")
                                .font(.system(size: 11.5, design: .monospaced))
                                .foregroundColor(ApexTheme.textMuted)
                            Text(String(format: "%.1fs", r.seconds))
                                .font(.system(size: 12, weight: .semibold, design: .monospaced))
                                .foregroundColor(ApexTheme.textPrimary)
                                .frame(width: 58, alignment: .trailing)
                        }
                        .padding(.vertical, 3)
                    }
                }
            }
        }
    }

    // MARK: - Level 2 Technical Drill-Down (Tonal Blues/Slates)

    private var gpuLaneHeatmapCard: some View {
        let lanesBySlot = Dictionary(
            (telemetry.snapshot?.detail.lanes ?? []).map { ($0.slot, $0) },
            uniquingKeysWith: { _, latest in latest }
        )
        let maxSlots = max(0, telemetry.snapshot?.unified.max_lanes ?? 0)
        let cols = Array(repeating: GridItem(.flexible(), spacing: 4), count: max(1, min(16, maxSlots)))
        return ApexCard {
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Text(maxSlots > 0 ? L("Mapa de \(maxSlots) carriles GPU", "\(maxSlots)-Lane GPU Map") : L("Sin datos de carriles GPU", "No GPU lane data"))
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundColor(ApexTheme.textPrimary)
                    Spacer()
                    legendDot(L("Libre", "Free"), ApexTheme.surface3)
                    legendDot("Prefill", ApexTheme.accentDeep)
                    legendDot("Thinking", ApexTheme.accent.opacity(0.65))
                    legendDot("Decode", ApexTheme.accentBright)
                }
                LazyVGrid(columns: cols, spacing: 4) {
                    ForEach(0..<maxSlots, id: \.self) { slot in
                        let lane = lanesBySlot[slot]
                        let col: Color = {
                            guard let ln = lane else { return ApexTheme.surface3 }
                            switch ln.state {
                            case "prefill": return ApexTheme.accentDeep
                            case "thinking": return ApexTheme.accent.opacity(0.68)
                            default: return ApexTheme.accentBright
                            }
                        }()
                        RoundedRectangle(cornerRadius: 4)
                            .fill(col)
                            .frame(height: 18)
                            .overlay(
                                Text("\(slot)")
                                    .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                                    .foregroundColor(lane == nil ? ApexTheme.textMuted : ApexTheme.surface0)
                            )
                    }
                }
            }
        }
    }

    private func legendDot(_ title: String, _ color: Color) -> some View {
        HStack(spacing: 4) {
            Circle().fill(color).frame(width: 7, height: 7)
            Text(title).font(.system(size: 10)).foregroundColor(ApexTheme.textMuted)
        }
    }

    private var memoryBreakdownCard: some View {
        let m = telemetry.snapshot?.detail.memory
        return ApexCard {
            VStack(alignment: .leading, spacing: 8) {
                Text(L("Desglose de Memoria GPU y Prefijo Zero-Copy", "GPU Memory & Zero-Copy Prefix Breakdown"))
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundColor(ApexTheme.textPrimary)
                HStack(spacing: 24) {
                    summaryItem(L("Pesos Modelo", "Model Weights"), String(format: "%.2f GB", m?.weights_gb ?? 0), false)
                    summaryItem(L("Pool KV", "KV Pool"), String(format: "%.2f GB", m?.pool_kv_gb ?? 0), true)
                    summaryItem(L("Pico Sesión", "Session Peak"), String(format: "%.2f GB", m?.peak_gb ?? 0), false)
                    summaryItem(L("Prefijo Compartido", "Shared Prefix"), "\(m?.prefix_cached_tokens ?? 0) tok", true)
                    summaryItem("Auto-Shrinks", "\(m?.idle_shrink_events ?? 0)", false)
                    Spacer()
                }
            }
        }
    }

    private func activeLanesTable(_ lanes: [LaneDetail]) -> some View {
        ApexCard {
            VStack(alignment: .leading, spacing: 6) {
                Text(L("Carriles activos (\(lanes.count))", "Active lanes (\(lanes.count))"))
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundColor(ApexTheme.textPrimary)
                ForEach(lanes.prefix(12)) { ln in
                    HStack {
                        Text("#\(ln.slot)").font(.system(size: 11, weight: .bold, design: .monospaced)).foregroundColor(ApexTheme.accentBright).frame(width: 34, alignment: .leading)
                        Text(ln.state.uppercased()).font(.system(size: 10, weight: .semibold, design: .monospaced)).foregroundColor(ApexTheme.textSecondary).frame(width: 72, alignment: .leading)
                        Text("\(ln.tokens) tok (think \(ln.think_tokens))").font(.system(size: 11, design: .monospaced)).foregroundColor(ApexTheme.textSecondary)
                        Spacer()
                        Text(String(format: "%.1f tok/s · %.2f/step", ln.tps, ln.tok_per_step)).font(.system(size: 11, design: .monospaced)).foregroundColor(ApexTheme.textPrimary)
                    }
                }
            }
        }
    }

    private var proxyStatsCard: some View {
        let p = telemetry.snapshot?.detail.proxy
        return ApexCard {
            HStack(spacing: 24) {
                summaryItem(L("Rápido (Tier 0)", "Fast (Tier 0)"), "\(p?.tier0_fast ?? 0)", false)
                summaryItem(L("Herramientas (Tier 1)", "Tools (Tier 1)"), "\(p?.tier1_tool_swarm ?? 0)", false)
                summaryItem(L("Profundo (Tier 2)", "Deep (Tier 2)"), "\(p?.tier2_apex_deep ?? 0)", true)
                summaryItem(L("Fast-Hits Cascada", "Cascade Fast-Hits"), "\(p?.cascade_fast_hits ?? 0)", true)
                summaryItem(L("Tool Calls filtrados", "Filtered Tool Calls"), "\(p?.invalid_tool_calls_rejected ?? 0)", false)
                Spacer()
            }
        }
    }
}

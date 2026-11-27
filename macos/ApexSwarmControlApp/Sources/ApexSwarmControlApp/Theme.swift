import SwiftUI

/// Cohesive tonal dark palette for ApexSwarm Control:
/// 4 neutral obsidian-graphite surface elevations + ONE signature Ice-Cobalt tonal accent ramp.
/// Semantic colors (ok / warn / err) are strictly reserved for live health & verification signals.
enum ApexTheme {
    // Neutral tonal elevation steps
    static let surface0 = Color(red: 0.043, green: 0.051, blue: 0.067) // #0B0D11 Canvas
    static let surface1 = Color(red: 0.067, green: 0.078, blue: 0.106) // #11141B Panels / Rail
    static let surface2 = Color(red: 0.094, green: 0.110, blue: 0.145) // #181C25 Cards
    static let surface3 = Color(red: 0.125, green: 0.145, blue: 0.192) // #202531 Inputs / Hover

    static let hairline = Color.white.opacity(0.075)
    static let hairlineStrong = Color.white.opacity(0.14)

    // Signature Ice-Cobalt tonal ramp (brand identity)
    static let accent = Color(red: 0.353, green: 0.663, blue: 1.000)      // #5AA9FF Primary
    static let accentBright = Color(red: 0.620, green: 0.816, blue: 1.000) // #9ED0FF Highlights
    static let accentDeep = Color(red: 0.220, green: 0.475, blue: 0.860)   // #3879DB Depth
    static let accentSoft = Color(red: 0.353, green: 0.663, blue: 1.000).opacity(0.13)
    static let accentBorder = Color(red: 0.353, green: 0.663, blue: 1.000).opacity(0.32)

    // Restrained semantic signals (status dots & pass/fail ONLY)
    static let ok = Color(red: 0.24, green: 0.82, blue: 0.56)
    static let warn = Color(red: 0.90, green: 0.67, blue: 0.24)
    static let err = Color(red: 0.94, green: 0.38, blue: 0.42)

    // Neutral typographic hierarchy
    static let textPrimary = Color(red: 0.94, green: 0.96, blue: 0.99)
    static let textSecondary = Color(red: 0.64, green: 0.69, blue: 0.78)
    static let textMuted = Color(red: 0.44, green: 0.49, blue: 0.58)
}

/// Native vector brand mark for ApexSwarm Control: converging geometric Apex prism.
struct ApexLogoMark: View {
    var size: CGFloat = 28

    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: size * 0.24, style: .continuous)
                .fill(
                    LinearGradient(
                        colors: [Color(red: 0.12, green: 0.16, blue: 0.24), Color(red: 0.06, green: 0.08, blue: 0.12)],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    )
                )
                .overlay(
                    RoundedRectangle(cornerRadius: size * 0.24, style: .continuous)
                        .stroke(ApexTheme.accentBorder, lineWidth: max(0.8, size * 0.032))
                )

            // Outer faceted delta chevron
            Path { p in
                let w = size
                let h = size
                p.move(to: CGPoint(x: w * 0.50, y: h * 0.18))
                p.addLine(to: CGPoint(x: w * 0.80, y: h * 0.78))
                p.addLine(to: CGPoint(x: w * 0.64, y: h * 0.78))
                p.addLine(to: CGPoint(x: w * 0.50, y: h * 0.47))
                p.addLine(to: CGPoint(x: w * 0.36, y: h * 0.78))
                p.addLine(to: CGPoint(x: w * 0.20, y: h * 0.78))
                p.closeSubpath()
            }
            .fill(
                LinearGradient(
                    colors: [ApexTheme.accentBright, ApexTheme.accent, ApexTheme.accentDeep],
                    startPoint: .top,
                    endPoint: .bottom
                )
            )

            // Inner converging core diamond
            Path { p in
                let w = size
                let h = size
                p.move(to: CGPoint(x: w * 0.50, y: h * 0.58))
                p.addLine(to: CGPoint(x: w * 0.59, y: h * 0.74))
                p.addLine(to: CGPoint(x: w * 0.50, y: h * 0.82))
                p.addLine(to: CGPoint(x: w * 0.41, y: h * 0.74))
                p.closeSubpath()
            }
            .fill(ApexTheme.textPrimary.opacity(0.92))
        }
        .frame(width: size, height: size)
        .shadow(color: ApexTheme.accent.opacity(0.22), radius: size * 0.16, y: size * 0.05)
    }
}

struct ApexCard<Content: View>: View {
    var padding: CGFloat = 14
    var highlight: Bool = false
    @ViewBuilder var content: () -> Content

    var body: some View {
        content()
            .padding(padding)
            .background(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .fill(ApexTheme.surface2)
                    .overlay(
                        RoundedRectangle(cornerRadius: 12, style: .continuous)
                            .stroke(highlight ? ApexTheme.accentBorder : ApexTheme.hairline, lineWidth: 1)
                    )
            )
    }
}

struct StatusPill: View {
    let text: String
    let dotColor: Color
    var subtle: Bool = false

    var body: some View {
        HStack(spacing: 6) {
            Circle()
                .fill(dotColor)
                .frame(width: 6.5, height: 6.5)
            Text(text)
                .font(.system(size: 11.5, weight: .semibold))
                .foregroundColor(subtle ? ApexTheme.textSecondary : ApexTheme.textPrimary)
                .lineLimit(1)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 4)
        .background(
            Capsule()
                .fill(subtle ? ApexTheme.surface3 : ApexTheme.surface2)
                .overlay(Capsule().stroke(ApexTheme.hairlineStrong, lineWidth: 1))
        )
    }
}

struct SparklineView: View {
    let values: [Double]
    var color: Color = ApexTheme.accent
    var maxOverride: Double? = nil

    var body: some View {
        GeometryReader { geo in
            let arr = Array(values.suffix(60))
            let hi = max(maxOverride ?? 1.0, (arr.max() ?? 1.0), 1.0)
            if arr.count >= 2 {
                ZStack {
                    Path { p in
                        for (idx, v) in arr.enumerated() {
                            let x = geo.size.width * CGFloat(idx) / CGFloat(max(1, arr.count - 1))
                            let y = geo.size.height * (1.0 - CGFloat(min(v, hi) / hi))
                            if idx == 0 {
                                p.move(to: CGPoint(x: x, y: geo.size.height))
                                p.addLine(to: CGPoint(x: x, y: y))
                            } else {
                                p.addLine(to: CGPoint(x: x, y: y))
                            }
                        }
                        p.addLine(to: CGPoint(x: geo.size.width, y: geo.size.height))
                        p.closeSubpath()
                    }
                    .fill(
                        LinearGradient(
                            colors: [color.opacity(0.24), color.opacity(0.01)],
                            startPoint: .top,
                            endPoint: .bottom
                        )
                    )

                    Path { p in
                        for (idx, v) in arr.enumerated() {
                            let x = geo.size.width * CGFloat(idx) / CGFloat(max(1, arr.count - 1))
                            let y = geo.size.height * (1.0 - CGFloat(min(v, hi) / hi))
                            if idx == 0 {
                                p.move(to: CGPoint(x: x, y: y))
                            } else {
                                p.addLine(to: CGPoint(x: x, y: y))
                            }
                        }
                    }
                    .stroke(color, style: StrokeStyle(lineWidth: 1.7, lineCap: .round, lineJoin: .round))
                }
            } else {
                Rectangle()
                    .fill(ApexTheme.hairline)
                    .frame(height: 1)
                    .frame(maxHeight: .infinity, alignment: .bottom)
            }
        }
    }
}

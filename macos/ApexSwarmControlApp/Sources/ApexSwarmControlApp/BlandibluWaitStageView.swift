import AppKit
import SwiftUI

// MARK: - AppKit-Anchored Multi-Pane Coordinate Bus (Works Across macOS HSplitView & ScrollView)

enum BlandibluAnchorSlot {
    case overlay
    case chatViewport
    case chatEmpty
    case previewEmpty
    case previewBusy
}

private final class BlandibluPassthroughNSView: NSView {
    weak var bus: BlandibluInteractionBus?
    var slot: BlandibluAnchorSlot = .overlay

    override func hitTest(_ point: NSPoint) -> NSView? { nil }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        if window != nil {
            bus?.register(self, for: slot)
        } else {
            bus?.unregister(self, for: slot)
        }
    }
}

struct BlandibluAnchorView: NSViewRepresentable {
    let slot: BlandibluAnchorSlot
    let bus: BlandibluInteractionBus

    func makeNSView(context: Context) -> NSView {
        let v = BlandibluPassthroughNSView(frame: .zero)
        v.wantsLayer = false
        v.bus = bus
        v.slot = slot
        bus.register(v, for: slot)
        return v
    }

    func updateNSView(_ nsView: NSView, context: Context) {
        if let pv = nsView as? BlandibluPassthroughNSView {
            pv.bus = bus
            pv.slot = slot
        }
        bus.register(nsView, for: slot)
    }

    static func dismantleNSView(_ nsView: NSView, coordinator: ()) {
        if let pv = nsView as? BlandibluPassthroughNSView {
            pv.bus?.unregister(pv, for: pv.slot)
        }
    }
}

/// Shared non-publishing bus holding weak AppKit NSView anchors for the overlay and
/// empty regions across both Chat and Preview panes. Computing rects via AppKit
/// `convert(_:to: nil)` works reliably across macOS `HSplitView` (`NSSplitView`) and
/// live `ScrollView` scrolling with zero SwiftUI view-tree invalidations.
@MainActor
final class BlandibluInteractionBus {
    private weak var overlayView: NSView?
    private weak var chatViewportView: NSView?
    private weak var chatEmptyView: NSView?
    private weak var previewEmptyView: NSView?
    private weak var previewBusyView: NSView?

    var hoverPoint: CGPoint? = nil
    var pendingPoke: CGPoint? = nil

    func register(_ view: NSView, for slot: BlandibluAnchorSlot) {
        switch slot {
        case .overlay: overlayView = view
        case .chatViewport: chatViewportView = view
        case .chatEmpty: chatEmptyView = view
        case .previewEmpty: previewEmptyView = view
        case .previewBusy: previewBusyView = view
        }
    }

    func unregister(_ view: NSView, for slot: BlandibluAnchorSlot) {
        switch slot {
        case .overlay: if overlayView === view { overlayView = nil }
        case .chatViewport: if chatViewportView === view { chatViewportView = nil }
        case .chatEmpty: if chatEmptyView === view { chatEmptyView = nil }
        case .previewEmpty: if previewEmptyView === view { previewEmptyView = nil }
        case .previewBusy: if previewBusyView === view { previewBusyView = nil }
        }
    }

    private func view(for slot: BlandibluAnchorSlot) -> NSView? {
        switch slot {
        case .overlay: return overlayView
        case .chatViewport: return chatViewportView
        case .chatEmpty: return chatEmptyView
        case .previewEmpty: return previewEmptyView
        case .previewBusy: return previewBusyView
        }
    }

    /// Converts a registered view's live bounds into top-left coordinates relative to
    /// the `StudioWaitOverlay` canvas, regardless of `NSSplitView` or `NSScrollView`.
    func rectInOverlay(for slot: BlandibluAnchorSlot) -> CGRect {
        guard let overlay = overlayView,
              let win = overlay.window,
              let target = view(for: slot),
              target.window === win,
              !target.isHiddenOrHasHiddenAncestor else { return .zero }

        let ow = overlay.convert(overlay.bounds, to: nil)
        let tw = target.convert(target.bounds, to: nil)
        guard ow.width > 1, ow.height > 1, tw.width > 1, tw.height > 1 else { return .zero }

        // Both ow and tw are in NSWindow bottom-left coordinates; flip Y to SwiftUI top-left.
        return CGRect(
            x: tw.minX - ow.minX,
            y: ow.maxY - tw.maxY,
            width: tw.width,
            height: tw.height
        )
    }
}

/// Transparent view placed strictly inside empty regions to anchor their live bounds
/// and forward pointer hover/taps to the single Blandiblú without blocking real controls.
struct StudioEmptySpaceSensor: View {
    enum Slot {
        case chatEmpty
        case previewEmpty
        case previewBusy

        var anchorSlot: BlandibluAnchorSlot {
            switch self {
            case .chatEmpty: return .chatEmpty
            case .previewEmpty: return .previewEmpty
            case .previewBusy: return .previewBusy
            }
        }
    }

    let slot: Slot
    let bus: BlandibluInteractionBus

    var body: some View {
        Color.clear
            .contentShape(Rectangle())
            .background(BlandibluAnchorView(slot: slot.anchorSlot, bus: bus))
            .onContinuousHover { phase in
                switch phase {
                case .active(let localPt):
                    let origin = bus.rectInOverlay(for: slot.anchorSlot).origin
                    bus.hoverPoint = CGPoint(x: origin.x + localPt.x, y: origin.y + localPt.y)
                case .ended:
                    bus.hoverPoint = nil
                }
            }
            .onTapGesture { localPt in
                let origin = bus.rectInOverlay(for: slot.anchorSlot).origin
                bus.pendingPoke = CGPoint(x: origin.x + localPt.x, y: origin.y + localPt.y)
            }
    }
}

/// Shows the normal welcome view when idle, and yields the entire space to the
/// unified stopwatch + Blandiblú overlay whenever the system is busy.
struct WelcomeEmptyOrWaitSpace<Content: View>: View {
    @ObservedObject var controller: StackController
    @ObservedObject var telemetry: ApexTelemetryFeed
    let bus: BlandibluInteractionBus
    @ViewBuilder var content: () -> Content

    private var isBusy: Bool {
        controller.isGenerating
            || controller.stackBusy
            || controller.isRunningSandbox
            || controller.isHarnessRunning
            || (telemetry.snapshot?.unified.active_lanes ?? 0) > 0
    }

    var body: some View {
        ZStack {
            if !isBusy {
                content()
                    .transition(.opacity)
            } else {
                StudioEmptySpaceSensor(slot: .chatEmpty, bus: bus)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .animation(.easeInOut(duration: 0.22), value: isBusy)
    }
}

// MARK: - Unified Studio Wait Overlay (Strictly 1 Stopwatch + 1 Minimalist Blandiblú)

struct StudioWaitOverlay: View {
    @ObservedObject var controller: StackController
    @ObservedObject var telemetry: ApexTelemetryFeed
    @ObservedObject private var l10n = AppLocalization.shared
    let bus: BlandibluInteractionBus

    @State private var sim = BlandibluMinimalSimulation()
    @State private var fallbackBusyStart: Date? = nil

    private var activeLanes: Int {
        telemetry.snapshot?.unified.active_lanes ?? 0
    }

    private var isSystemBusy: Bool {
        controller.isGenerating
            || controller.stackBusy
            || controller.isRunningSandbox
            || controller.isHarnessRunning
            || activeLanes > 0
    }

    private var effectiveStartTime: Date {
        controller.streamStartTime ?? fallbackBusyStart ?? Date()
    }

    private var statusBadgeText: String {
        if controller.isHarnessRunning {
            return controller.harnessStatusText ?? L("Puliendo artefacto…", "Polishing artifact…")
        }
        if controller.isRunningSandbox { return L("Ejecutando en sandbox…", "Running in sandbox…") }
        if controller.stackBusy { return L("Preparando motor…", "Preparing engine…") }
        if controller.isGenerating {
            if let lastStep = controller.currentSession.messages.last?.deliberation.last?.label,
               !lastStep.isEmpty {
                return lastStep
            }
            if let st = telemetry.snapshot?.unified.status, !st.isEmpty, st != "Listo" {
                return localizeBackendStatus(st)
            }
            return L("Razonando…", "Reasoning…")
        }
        if activeLanes > 0 {
            return telemetry.snapshot.map { localizeBackendStatus($0.unified.status) } ?? L("Procesando…", "Processing…")
        }
        return L("Trabajando…", "Working…")
    }

    private var metricsPillText: String? {
        guard let u = telemetry.snapshot?.unified else { return nil }
        var parts: [String] = []
        if u.active_lanes > 0 { parts.append("\(u.active_lanes)L") }
        if u.aggregate_tps > 0.5 { parts.append(String(format: "%.0f tok/s", u.aggregate_tps)) }
        return parts.isEmpty ? nil : parts.joined(separator: " · ")
    }

    var body: some View {
        ZStack {
            BlandibluAnchorView(slot: .overlay, bus: bus)

            if isSystemBusy {
                TimelineView(.animation(minimumInterval: 1.0 / 60.0)) { timeline in
                    Canvas { ctx, canvasSize in
                        let resolved = resolveEmptySpaces(canvasSize: canvasSize)
                        let clockRect = resolved.clockRect
                        let roams = resolved.roams
                        guard clockRect.width >= 120, clockRect.height >= 72, !roams.isEmpty else { return }

                        // Consume interactive hover / clicks from empty-space sensors
                        sim.hoverPoint = bus.hoverPoint
                        if let poke = bus.pendingPoke {
                            bus.pendingPoke = nil
                            sim.poke(at: poke, areas: roams)
                        }

                        // Compute stopwatch geometry inside the primary empty region
                        let elapsedSec = max(0.0, timeline.date.timeIntervalSince(effectiveStartTime))
                        let clockLayout = computeStopwatchLayout(in: clockRect, elapsedSeconds: elapsedSec)

                        sim.step(now: timeline.date, clockLayout: clockLayout, areas: roams)

                        // Clip drawing to the union of valid empty regions (+ bridge across split divider if both panes are empty)
                        var clipPath = Path()
                        for r in roams {
                            clipPath.addRoundedRect(in: r, cornerSize: CGSize(width: 8, height: 8))
                        }
                        if roams.count >= 2 {
                            let bridgeTop = min(roams[0].minY, roams[1].minY)
                            let bridgeBot = max(roams[0].maxY, roams[1].maxY)
                            let leftMax = min(roams[0].maxX, roams[1].maxX)
                            let rightMin = max(roams[0].minX, roams[1].minX)
                            if rightMin - leftMax < 56 {
                                clipPath.addRect(CGRect(x: leftMax - 8, y: bridgeTop, width: (rightMin - leftMax) + 16, height: bridgeBot - bridgeTop))
                            }
                        }

                        ctx.drawLayer { layer in
                            layer.clip(to: clipPath)
                            if let veil = resolved.previewBusyVeil {
                                layer.fill(Path(veil), with: .color(ApexTheme.surface0.opacity(0.88)))
                            }
                            let style = sim.activeStyle()
                            drawAmbientGlow(in: &layer, clockLayout: clockLayout, style: style)
                            drawMinimalStopwatch(in: &layer, layout: clockLayout, elapsedSeconds: elapsedSec, style: style)
                            drawMinimalBlandiblu(in: &layer, sim: sim, style: style)
                            drawMinimalStatusPill(in: &layer, clockRect: clockRect, text: statusBadgeText, metrics: metricsPillText)
                        }
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
                .transition(.opacity)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .allowsHitTesting(false)
        .animation(.easeInOut(duration: 0.25), value: isSystemBusy)
        .onChange(of: isSystemBusy) { _, nowBusy in
            if nowBusy {
                fallbackBusyStart = controller.streamStartTime ?? Date()
                sim.resetForNewTask()
            } else {
                fallbackBusyStart = nil
                bus.hoverPoint = nil
                bus.pendingPoke = nil
            }
        }
        .onAppear {
            if isSystemBusy && fallbackBusyStart == nil {
                fallbackBusyStart = controller.streamStartTime ?? Date()
            }
        }
    }

    private func resolveEmptySpaces(canvasSize: CGSize) -> (clockRect: CGRect, roams: [CGRect], previewBusyVeil: CGRect?) {
        let chatVP = bus.rectInOverlay(for: .chatViewport)
        let rawChatEmpty = bus.rectInOverlay(for: .chatEmpty)
        let rawPreviewEmpty = bus.rectInOverlay(for: .previewEmpty)
        let rawPreviewBusy = bus.rectInOverlay(for: .previewBusy)

        var visibleChatEmpty: CGRect = .zero
        if rawChatEmpty.width > 10 && rawChatEmpty.height > 10 {
            let clipped = chatVP.width > 10 ? rawChatEmpty.intersection(chatVP) : rawChatEmpty
            if !clipped.isNull && clipped.width >= 130 && clipped.height >= 80 {
                visibleChatEmpty = clipped
            }
        }

        var visiblePreviewEmpty: CGRect = .zero
        if controller.showStudioPane && controller.activeArtifact == nil && rawPreviewEmpty.width >= 130 && rawPreviewEmpty.height >= 80 {
            visiblePreviewEmpty = rawPreviewEmpty
        }

        var visiblePreviewBusy: CGRect = .zero
        if controller.showStudioPane && controller.activeArtifact != nil && (controller.isHarnessRunning || controller.isRunningSandbox) && rawPreviewBusy.width >= 130 && rawPreviewBusy.height >= 80 {
            visiblePreviewBusy = rawPreviewBusy
        }

        var roams: [CGRect] = []
        if visibleChatEmpty != .zero { roams.append(visibleChatEmpty) }
        if visiblePreviewEmpty != .zero { roams.append(visiblePreviewEmpty) }
        if visiblePreviewBusy != .zero { roams.append(visiblePreviewBusy) }

        // Safe fallback on initial layout frames before AppKit anchors report
        if roams.isEmpty && chatVP == .zero && rawChatEmpty == .zero && rawPreviewEmpty == .zero && canvasSize.width >= 200 && canvasSize.height >= 180 {
            let safeW = controller.showStudioPane ? canvasSize.width * 0.48 : canvasSize.width
            let fallbackH = max(140, min(canvasSize.height * 0.44, canvasSize.height - 110))
            let fb = CGRect(x: 0, y: max(0, canvasSize.height - fallbackH - 76), width: safeW, height: fallbackH)
            return (fb, [fb], nil)
        }

        let clockRect: CGRect
        if visiblePreviewBusy != .zero {
            clockRect = visiblePreviewBusy
        } else {
            let chatA = visibleChatEmpty.width * visibleChatEmpty.height
            let prevA = visiblePreviewEmpty.width * visiblePreviewEmpty.height
            if prevA > 0 && prevA >= chatA {
                clockRect = visiblePreviewEmpty
            } else if chatA > 0 {
                clockRect = visibleChatEmpty
            } else {
                clockRect = visiblePreviewEmpty
            }
        }

        return (clockRect, roams, visiblePreviewBusy != .zero ? visiblePreviewBusy : nil)
    }
}

private func drawMinimalStatusPill(in ctx: inout GraphicsContext, clockRect: CGRect, text: String, metrics: String?) {
    guard clockRect.height >= 135 && clockRect.width >= 220 else { return }
    let full = metrics.map { "\(text)  ·  \($0)" } ?? text
    let resolved = ctx.resolve(
        Text(full)
            .font(.system(size: 11, weight: .medium))
            .foregroundColor(ApexTheme.textSecondary)
    )
    let textSize = resolved.measure(in: CGSize(width: max(80, clockRect.width - 56), height: 20))
    let pillW = min(clockRect.width - 28, textSize.width + 30)
    let pillH: CGFloat = 22
    let pillRect = CGRect(x: clockRect.minX + 14, y: clockRect.minY + 10, width: pillW, height: pillH)
    let pillPath = Path(roundedRect: pillRect, cornerRadius: pillH * 0.5)
    ctx.fill(pillPath, with: .color(ApexTheme.surface1.opacity(0.84)))
    ctx.stroke(pillPath, with: .color(ApexTheme.hairline), lineWidth: 1)

    let dotRect = CGRect(x: pillRect.minX + 9, y: pillRect.midY - 2.75, width: 5.5, height: 5.5)
    ctx.fill(Path(ellipseIn: dotRect), with: .color(ApexTheme.accent))
    ctx.draw(resolved, in: CGRect(x: pillRect.minX + 20, y: pillRect.midY - textSize.height * 0.5, width: max(10, pillW - 28), height: textSize.height))
}

// MARK: - Minimalist Shapes, Styles, Accents & Eye Moods

private enum MinimalShapeKind: Int, CaseIterable {
    case blob
    case droplet
    case squircle
    case cloud
    case star
    case ghost
    case ears
    case capsule

    var aspect: CGSize {
        switch self {
        case .blob: return CGSize(width: 1.10, height: 0.94)
        case .droplet: return CGSize(width: 0.93, height: 1.12)
        case .squircle: return CGSize(width: 1.02, height: 0.98)
        case .cloud: return CGSize(width: 1.22, height: 0.85)
        case .star: return CGSize(width: 1.05, height: 1.05)
        case .ghost: return CGSize(width: 1.00, height: 1.06)
        case .ears: return CGSize(width: 1.05, height: 1.00)
        case .capsule: return CGSize(width: 1.26, height: 0.78)
        }
    }

    func radius(angle a: Double, phase t: Double) -> Double {
        switch self {
        case .blob:
            let w = 0.036 * sin(3.0 * a + t * 2.2) + 0.024 * cos(2.0 * a - t * 1.7)
            let base = sin(a) > 0 ? 0.08 * sin(a) * cos(2.0 * a) : 0.0
            return 0.98 + w - base
        case .droplet:
            let d = abs(normalizeAngle(a + .pi / 2.0 - 0.10 * sin(t * 2.0)))
            return 0.89 + 0.38 * exp(-d * d * 4.5) + 0.06 * max(0.0, sin(a))
        case .squircle:
            let c = abs(cos(a)), s = abs(sin(a))
            return min(1.14, pow(pow(c, 4.2) + pow(s, 4.2), -1.0 / 4.2) * 0.90) + 0.024 * sin(2.0 * a + t * 2.4)
        case .cloud:
            return 0.91 + 0.11 * abs(sin(3.5 * a + 0.15 * sin(t * 1.2)))
        case .star:
            return 0.90 + 0.21 * cos(5.0 * (a + t * 0.32))
        case .ghost:
            let mask = pow(max(0.0, sin(a)), 1.7)
            return 0.93 + mask * (0.17 * sin(6.0 * a + t * 3.6) + 0.06)
        case .ears:
            let le = abs(normalizeAngle(a + .pi / 2.0 + 0.56))
            let re = abs(normalizeAngle(a + .pi / 2.0 - 0.56))
            return 0.91 + 0.30 * exp(-le * le * 12.0) + 0.30 * exp(-re * re * 12.0) + 0.02 * sin(3.0 * a + t * 1.8)
        case .capsule:
            return 0.96 + 0.03 * cos(2.0 * a - t * 2.0)
        }
    }
}

private enum MinimalRenderMode {
    case matte
    case line
    case glass
    case dots
    case pixel
    case echo
}

private enum MinimalStyleKind: Int, CaseIterable {
    case matteCobalt
    case matteSnow
    case matteMint
    case matteCoral
    case outline
    case frosted
    case dotMatrix
    case pixelMin
    case echoRing

    var mode: MinimalRenderMode {
        switch self {
        case .matteCobalt, .matteSnow, .matteMint, .matteCoral: return .matte
        case .outline: return .line
        case .frosted: return .glass
        case .dotMatrix: return .dots
        case .pixelMin: return .pixel
        case .echoRing: return .echo
        }
    }

    var darkEyes: Bool {
        switch self {
        case .matteCobalt, .matteSnow, .matteMint, .matteCoral, .dotMatrix, .pixelMin: return true
        case .outline, .frosted, .echoRing: return false
        }
    }

    var rgb: RGB {
        switch self {
        case .matteCobalt: return RGB(0.353, 0.663, 1.000)
        case .matteSnow: return RGB(0.910, 0.933, 0.973)
        case .matteMint: return RGB(0.282, 0.839, 0.659)
        case .matteCoral: return RGB(0.957, 0.447, 0.573)
        case .outline: return RGB(0.620, 0.816, 1.000)
        case .frosted: return RGB(0.745, 0.863, 1.000)
        case .dotMatrix: return RGB(0.471, 0.765, 1.000)
        case .pixelMin: return RGB(0.886, 0.925, 0.973)
        case .echoRing: return RGB(0.655, 0.545, 0.980)
        }
    }
}

private enum MinimalAccentKind: Int, CaseIterable {
    case none
    case shades
    case halo
    case orbit
}

private enum MinimalEyeMood: Int, CaseIterable {
    case pill
    case happy
    case calm
    case quirky
    case spark
    case led
}

private enum TrajectoryBehavior {
    case rest
    case curvedGlide(start: CGPoint, control: CGPoint, end: CGPoint, duration: Double, elapsed: Double)
    case digitHopChain(targets: [CGPoint], index: Int)
    case orbitDrift(center: CGPoint, rx: CGFloat, ry: CGFloat, freqX: Double, freqY: Double, phase: Double, until: Double)
    case quickDash(target: CGPoint)
}

private struct RGB {
    var r: Double
    var g: Double
    var b: Double

    init(_ r: Double, _ g: Double, _ b: Double) {
        self.r = r
        self.g = g
        self.b = b
    }

    func mixed(with other: RGB, t: Double) -> RGB {
        let k = min(max(t, 0.0), 1.0)
        return RGB(r + (other.r - r) * k, g + (other.g - g) * k, b + (other.b - b) * k)
    }

    func color(opacity: Double = 1.0) -> Color {
        Color(red: r, green: g, blue: b, opacity: opacity)
    }
}

private struct ActiveMinimalStyle {
    var rgb: RGB
    var mode: MinimalRenderMode
    var darkEyes: Bool
}

private struct MiniBlob {
    var x: Double
    var y: Double
    var vx: Double
    var vy: Double
    var r: Double
    var rgb: RGB
    var mode: MinimalRenderMode
    var darkEyes: Bool
    var phase: Double
}

private struct MinimalSpark {
    var x: Double
    var y: Double
    var vx: Double
    var vy: Double
    var r: Double
    var life: Double
    var maxLife: Double
    var rgb: RGB
}

private struct StopwatchLayout {
    var container: CGRect
    var digitRects: [CGRect]
    var digitH: CGFloat
    var digitW: CGFloat
    var centerX: CGFloat
    var centerY: CGFloat
    var isSix: Bool
}

// MARK: - Unpredictable Organic Simulation Engine

private final class BlandibluMinimalSimulation {
    var lastTimestamp: TimeInterval? = nil
    var elapsed: Double = 0.0
    var hasPlacedInitialPos: Bool = false

    // Spatial state (in `"studioWorkspace"` coordinates)
    var pos: CGPoint = .zero
    var vel: CGPoint = .zero
    var targetPos: CGPoint = .zero
    var faceLag: CGPoint = .zero
    var currentRadius: CGFloat = 44

    // Vertical hop & jelly squash
    var hopHeight: Double = 0.0
    var hopVel: Double = 0.0
    var squash: Double = 0.0
    var squashVel: Double = 0.0
    var rippleAmp: Double = 0.0
    var ripplePhase: Double = 0.0

    // Morph & style transitions (independent & randomized speeds!)
    var currentShape: MinimalShapeKind = .blob
    var targetShape: MinimalShapeKind = .blob
    var morphProgress: Double = 1.0
    var morphSpeed: Double = 0.9

    var currentStyle: MinimalStyleKind = .matteCobalt
    var targetStyle: MinimalStyleKind = .matteCobalt
    var styleProgress: Double = 1.0
    var styleSpeed: Double = 0.7

    var accent: MinimalAccentKind = .none
    var eyeMood: MinimalEyeMood = .pill
    var gazeOffset: CGPoint = .zero
    var hoverPoint: CGPoint? = nil

    // Natural blinking & glancing
    var blinkProgress: Double = 0.0
    var nextBlinkTime: Double = 2.6
    var doubleBlinkPending: Bool = false
    var glanceTarget: CGPoint? = nil
    var glanceUntil: Double = 0.0

    // Long, unpredictable autonomous timers
    var behavior: TrajectoryBehavior = .rest
    var nextBehaviorTime: Double = 2.8
    var nextMorphTime: Double = 10.5
    var nextStyleTime: Double = 14.0
    var nextMoodTime: Double = 7.5
    var nextSplitTime: Double = 26.0
    var nextSpontaneousHopTime: Double = 8.5

    // Mitosis split/re-merge state
    var splitPhase: Int = 0 // 0: none, 1: scatter, 2: gather
    var splitTimer: Double = 0.0
    var gatherPoint: CGPoint = .zero
    var miniBlobs: [MiniBlob] = []
    var sparks: [MinimalSpark] = []

    init() {
        resetForNewTask()
    }

    func resetForNewTask() {
        hasPlacedInitialPos = false
        splitPhase = 0
        miniBlobs = []
        sparks = []
        behavior = .rest
        currentShape = MinimalShapeKind.allCases.randomElement() ?? .blob
        targetShape = currentShape
        morphProgress = 1.0
        currentStyle = MinimalStyleKind.allCases.randomElement() ?? .matteCobalt
        targetStyle = currentStyle
        styleProgress = 1.0
        accent = Double.random(in: 0...1) < 0.22 ? (MinimalAccentKind.allCases.randomElement() ?? .none) : .none
        eyeMood = .pill
        nextBehaviorTime = elapsed + Double.random(in: 1.8...5.5)
        nextMorphTime = elapsed + unpredictableInterval(min: 8.0, max: 25.0)
        nextStyleTime = elapsed + unpredictableInterval(min: 11.0, max: 32.0)
        nextMoodTime = elapsed + unpredictableInterval(min: 5.0, max: 16.0)
        nextSplitTime = elapsed + unpredictableInterval(min: 22.0, max: 52.0)
        nextSpontaneousHopTime = elapsed + unpredictableInterval(min: 6.0, max: 16.0)
    }

    /// Heavy-tailed unpredictable interval: mostly calm/long, occasionally surprising & quick.
    private func unpredictableInterval(min lo: Double, max hi: Double) -> Double {
        let roll = Double.random(in: 0...1)
        if roll < 0.12 {
            // Rare surprise quick change!
            return Double.random(in: max(2.2, lo * 0.35)...max(4.5, lo * 0.65))
        }
        // Skewed toward relaxed, non-metronomic durations
        let u = Double.random(in: 0...1)
        let curved = pow(u, 0.72)
        return lo + curved * (hi - lo)
    }

    func activeStyle() -> ActiveMinimalStyle {
        let k = smoothstep(styleProgress)
        let act = styleProgress > 0.5 ? targetStyle : currentStyle
        return ActiveMinimalStyle(
            rgb: currentStyle.rgb.mixed(with: targetStyle.rgb, t: k),
            mode: act.mode,
            darkEyes: act.darkEyes
        )
    }

    private func computeRadius(for areas: [CGRect], clockArea: CGRect) -> CGFloat {
        let ref = clockArea.width > 10 ? clockArea : (areas.first ?? CGRect(x: 0, y: 0, width: 480, height: 300))
        if ref.height < 205 {
            return min(max(min(ref.width * 0.09, ref.height * 0.24), 24), 44)
        }
        return min(max(min(ref.width * 0.105, ref.height * 0.19), 34), 64)
    }

    private func unionBounds(of areas: [CGRect], pad: CGFloat) -> CGRect {
        guard let first = areas.first else { return .zero }
        var u = first
        for a in areas.dropFirst() { u = u.union(a) }
        return u.insetBy(dx: min(pad, u.width * 0.35), dy: min(pad, u.height * 0.35))
    }

    private func randomPoint(in areas: [CGRect], pad: CGFloat) -> CGPoint {
        guard let chosen = areas.randomElement() else { return pos }
        let safe = chosen.insetBy(dx: min(pad, chosen.width * 0.38), dy: min(pad, chosen.height * 0.38))
        return CGPoint(
            x: CGFloat.random(in: safe.minX...max(safe.minX, safe.maxX)),
            y: CGFloat.random(in: safe.minY...max(safe.minY, safe.maxY))
        )
    }

    private func clampToAreas(_ pt: CGPoint, areas: [CGRect], pad: CGFloat) -> CGPoint {
        guard !areas.isEmpty else { return pt }
        // If multiple areas share a horizontal seam, allow seamless crossing inside their union
        let bounds = unionBounds(of: areas, pad: pad)
        return CGPoint(
            x: min(max(pt.x, bounds.minX), max(bounds.minX, bounds.maxX)),
            y: min(max(pt.y, bounds.minY), max(bounds.minY, bounds.maxY))
        )
    }

    func step(now: Date, clockLayout: StopwatchLayout, areas: [CGRect]) {
        guard !areas.isEmpty else { return }
        let ts = now.timeIntervalSinceReferenceDate
        let dt: Double
        if let prev = lastTimestamp {
            dt = min(max(ts - prev, 1.0 / 240.0), 0.05)
        } else {
            dt = 1.0 / 60.0
        }
        lastTimestamp = ts
        elapsed += dt

        let r = computeRadius(for: areas, clockArea: clockLayout.container)
        currentRadius = r
        let pad = max(r * 1.12, 32)

        if !hasPlacedInitialPos {
            hasPlacedInitialPos = true
            let home = clockLayout.container.insetBy(dx: min(pad, clockLayout.container.width * 0.35), dy: min(pad, clockLayout.container.height * 0.35))
            pos = CGPoint(x: home.midX + CGFloat.random(in: -home.width * 0.25...home.width * 0.25), y: max(home.minY, home.maxY - 8))
            targetPos = pos
        } else {
            pos = clampToAreas(pos, areas: areas, pad: pad)
        }

        // 1. Mitosis split/re-merge state machine
        if splitPhase != 0 {
            splitTimer += dt
            if splitTimer >= 1.75 { splitPhase = 2 }
            let bounds = unionBounds(of: areas, pad: r * 0.5)
            for i in miniBlobs.indices {
                if splitPhase == 1 {
                    miniBlobs[i].vy += 310.0 * dt
                    miniBlobs[i].x += miniBlobs[i].vx * dt
                    miniBlobs[i].y += miniBlobs[i].vy * dt
                    if miniBlobs[i].x < Double(bounds.minX) { miniBlobs[i].x = Double(bounds.minX); miniBlobs[i].vx = abs(miniBlobs[i].vx) * 0.8 }
                    if miniBlobs[i].x > Double(bounds.maxX) { miniBlobs[i].x = Double(bounds.maxX); miniBlobs[i].vx = -abs(miniBlobs[i].vx) * 0.8 }
                    if miniBlobs[i].y > Double(bounds.maxY) { miniBlobs[i].y = Double(bounds.maxY); miniBlobs[i].vy = -abs(miniBlobs[i].vy) * 0.78 - 35 }
                    if miniBlobs[i].y < Double(bounds.minY) { miniBlobs[i].y = Double(bounds.minY); miniBlobs[i].vy = abs(miniBlobs[i].vy) * 0.7 }
                } else {
                    let pull = min(1.0, dt * 6.5)
                    miniBlobs[i].x += (Double(gatherPoint.x) - miniBlobs[i].x) * pull
                    miniBlobs[i].y += (Double(gatherPoint.y) - miniBlobs[i].y) * pull
                }
            }
            if splitTimer >= 2.75 {
                splitPhase = 0
                pos = clampToAreas(gatherPoint, areas: areas, pad: pad)
                targetPos = pos
                vel = .zero
                squashVel = -6.4
                rippleAmp = 0.16
                startShapeMorph()
                if Bool.random() { startStyleTransition() }
                spawnSparks(count: 7)
            }
        } else {
            // 2. Autonomous unpredictable state & trajectory scheduler
            if elapsed >= nextBehaviorTime {
                chooseNextUnpredictableBehavior(clockLayout: clockLayout, areas: areas, pad: pad)
            }
            if elapsed >= nextMorphTime {
                startShapeMorph()
                nextMorphTime = elapsed + unpredictableInterval(min: 8.5, max: 26.0)
            }
            if elapsed >= nextStyleTime {
                startStyleTransition()
                nextStyleTime = elapsed + unpredictableInterval(min: 11.0, max: 34.0)
            }
            if elapsed >= nextMoodTime {
                pickRandomMood()
                nextMoodTime = elapsed + unpredictableInterval(min: 5.0, max: 18.0)
            }
            if elapsed >= nextSplitTime {
                triggerMitosisSplit(areas: areas, pad: pad)
                nextSplitTime = elapsed + unpredictableInterval(min: 24.0, max: 56.0)
            }
            if elapsed >= nextSpontaneousHopTime && hopHeight <= 0.5 {
                if Double.random(in: 0...1) < 0.65 {
                    hopVel = Double.random(in: 2.1...3.8) * max(55.0, Double(r) * 2.0)
                    squashVel = Double.random(in: 4.0...5.8)
                    rippleAmp = max(rippleAmp, 0.08)
                    if Double.random(in: 0...1) < 0.45 {
                        eyeMood = .happy
                        nextMoodTime = elapsed + Double.random(in: 1.4...2.8)
                    }
                }
                nextSpontaneousHopTime = elapsed + unpredictableInterval(min: 6.5, max: 17.5)
            }

            // Smooth morph & style progression
            if morphProgress < 1.0 {
                morphProgress = min(1.0, morphProgress + dt * morphSpeed)
                if morphProgress >= 1.0 { currentShape = targetShape }
            }
            if styleProgress < 1.0 {
                styleProgress = min(1.0, styleProgress + dt * styleSpeed)
                if styleProgress >= 1.0 { currentStyle = targetStyle }
            }

            // Step active trajectory behavior
            stepTrajectory(dt: dt, areas: areas, pad: pad, r: r)

            // Vertical hop gravity + elastic landing squish
            if hopHeight > 0.0 || hopVel > 0.0 {
                hopHeight += hopVel * dt
                hopVel -= 530.0 * dt
                if hopHeight <= 0.0 {
                    hopHeight = 0.0
                    if hopVel < -60.0 {
                        squashVel = -6.0
                        rippleAmp = max(rippleAmp, 0.12)
                        spawnSparks(count: 4)
                    }
                    hopVel = 0.0
                }
            }
            squashVel += (-squash * 52.0 - squashVel * 6.4) * dt
            squash = min(max(squash + squashVel * dt, -0.32), 0.32)
            ripplePhase += dt * 11.0
            rippleAmp = max(0.0, rippleAmp - dt * 0.24)
        }

        // Secondary face inertia
        let dlx = max(-7, min(7, vel.x * 0.032))
        let dly = max(-6, min(6, vel.y * 0.032 - CGFloat(hopVel) * 0.014))
        faceLag.x += (dlx - faceLag.x) * CGFloat(min(1.0, dt * 8.0))
        faceLag.y += (dly - faceLag.y) * CGFloat(min(1.0, dt * 8.0))

        // Expressive gaze (hover cursor -> curious glance -> movement direction -> calm wander)
        let desiredGaze: CGPoint
        if let hover = hoverPoint {
            let dx = hover.x - pos.x
            let dy = hover.y - (pos.y - CGFloat(hopHeight))
            let len = max(1.0, hypot(dx, dy))
            desiredGaze = CGPoint(x: (dx / len) * 4.5, y: (dy / len) * 3.8)
        } else if let glance = glanceTarget, elapsed < glanceUntil {
            let dx = glance.x - pos.x
            let dy = glance.y - (pos.y - CGFloat(hopHeight))
            let len = max(1.0, hypot(dx, dy))
            desiredGaze = CGPoint(x: (dx / len) * 3.8, y: (dy / len) * 3.2)
        } else if hypot(vel.x, vel.y) > 12 {
            let spd = hypot(vel.x, vel.y)
            desiredGaze = CGPoint(x: (vel.x / spd) * 3.6, y: (vel.y / spd) * 2.6)
        } else {
            desiredGaze = CGPoint(x: CGFloat(sin(elapsed * 0.65) * 2.2), y: CGFloat(cos(elapsed * 0.45) * 1.3))
        }
        gazeOffset.x += (desiredGaze.x - gazeOffset.x) * CGFloat(min(1.0, dt * 6.8))
        gazeOffset.y += (desiredGaze.y - gazeOffset.y) * CGFloat(min(1.0, dt * 6.8))

        // Natural non-uniform blinking
        if elapsed >= nextBlinkTime {
            blinkProgress += dt * 7.6
            if blinkProgress >= 2.0 {
                blinkProgress = 0.0
                if doubleBlinkPending {
                    doubleBlinkPending = false
                    nextBlinkTime = elapsed + 0.14
                } else {
                    doubleBlinkPending = Double.random(in: 0...1) < 0.24
                    nextBlinkTime = elapsed + Double.random(in: 2.4...6.5)
                }
            }
        }

        // Update minimal sparks
        for i in sparks.indices {
            sparks[i].x += sparks[i].vx * dt
            sparks[i].y += sparks[i].vy * dt
            sparks[i].life -= dt
        }
        sparks.removeAll { $0.life <= 0 }
    }

    private func chooseNextUnpredictableBehavior(clockLayout: StopwatchLayout, areas: [CGRect], pad: CGFloat) {
        let roll = Double.random(in: 0...1)
        let r = currentRadius

        if roll < 0.24 {
            // 1. Calm contemplative rest (stays still, breathes, glances around)
            behavior = .rest
            targetPos = pos
            let restDur = Double.random(in: 4.0...12.5)
            nextBehaviorTime = elapsed + restDur
            if Double.random(in: 0...1) < 0.6 {
                glanceTarget = CGPoint(
                    x: clockLayout.centerX + CGFloat.random(in: -clockLayout.digitW * 2...clockLayout.digitW * 2),
                    y: clockLayout.centerY + CGFloat.random(in: -clockLayout.digitH * 0.5...clockLayout.digitH * 0.5)
                )
                glanceUntil = elapsed + Double.random(in: 1.8...4.5)
            }
        } else if roll < 0.46 {
            // 2. Smooth curved Bezier arc glide (can cross cleanly between both panes!)
            let dest = randomPoint(in: areas, pad: pad)
            let midX = (pos.x + dest.x) * 0.5
            let midY = (pos.y + dest.y) * 0.5
            let perpX = -(dest.y - pos.y)
            let perpY = (dest.x - pos.x)
            let len = max(1.0, hypot(perpX, perpY))
            let curveMag = CGFloat.random(in: -0.45...0.45) * min(len, 240)
            let ctrl = clampToAreas(
                CGPoint(x: midX + (perpX / len) * curveMag, y: midY + (perpY / len) * curveMag),
                areas: areas, pad: pad * 0.7
            )
            let dur = Double.random(in: 2.0...4.8)
            behavior = .curvedGlide(start: pos, control: ctrl, end: dest, duration: dur, elapsed: 0)
            nextBehaviorTime = elapsed + dur + Double.random(in: 1.5...5.5)
        } else if roll < 0.68 && !clockLayout.digitRects.isEmpty {
            // 3. Climb & perch on top of 1 to 3 stopwatch digits!
            let hopCount = Int.random(in: 1...3)
            var targets: [CGPoint] = []
            for _ in 0..<hopCount {
                if let d = clockLayout.digitRects.randomElement() {
                    let perchPt = clampToAreas(
                        CGPoint(x: d.midX, y: d.minY - r * 0.44),
                        areas: areas, pad: pad * 0.65
                    )
                    targets.append(perchPt)
                }
            }
            if !targets.isEmpty {
                behavior = .digitHopChain(targets: targets, index: 0)
                targetPos = targets[0]
                hopVel = max(hopVel, Double.random(in: 185...250))
                squashVel = 5.0
                nextBehaviorTime = elapsed + Double(hopCount) * 2.2 + Double.random(in: 2.5...7.5)
            } else {
                behavior = .rest
                nextBehaviorTime = elapsed + 3.0
            }
        } else if roll < 0.85 {
            // 4. Lazy floating figure-8 / drift across the front of the clock
            let area = areas.randomElement() ?? clockLayout.container
            let center = CGPoint(x: area.midX, y: area.midY)
            let rx = max(30, min(area.width * 0.34, 210))
            let ry = max(20, min(area.height * 0.24, 95))
            let dur = Double.random(in: 5.5...12.0)
            behavior = .orbitDrift(
                center: center,
                rx: rx,
                ry: ry,
                freqX: Double.random(in: 0.42...0.85),
                freqY: Double.random(in: 0.65...1.25),
                phase: Double.random(in: 0...(2.0 * .pi)),
                until: elapsed + dur
            )
            nextBehaviorTime = elapsed + dur + Double.random(in: 1.5...4.5)
        } else {
            // 5. Energetic quick dash across the empty space (or across the split divider!)
            let dest: CGPoint
            if areas.count >= 2, let other = areas.first(where: { !$0.contains(pos) }) {
                let safe = other.insetBy(dx: min(pad, other.width * 0.35), dy: min(pad, other.height * 0.35))
                dest = CGPoint(x: CGFloat.random(in: safe.minX...max(safe.minX, safe.maxX)), y: CGFloat.random(in: safe.minY...max(safe.minY, safe.maxY)))
            } else {
                dest = randomPoint(in: areas, pad: pad)
            }
            behavior = .quickDash(target: dest)
            targetPos = dest
            hopVel = max(hopVel, 165.0)
            squashVel = 5.5
            nextBehaviorTime = elapsed + Double.random(in: 3.5...9.5)
        }
    }

    private func stepTrajectory(dt: Double, areas: [CGRect], pad: CGFloat, r: CGFloat) {
        switch behavior {
        case .rest:
            vel.x *= CGFloat(max(0.0, 1.0 - dt * 5.0))
            vel.y *= CGFloat(max(0.0, 1.0 - dt * 5.0))
            pos.x += vel.x * CGFloat(dt)
            pos.y += vel.y * CGFloat(dt)

        case .curvedGlide(let start, let control, let end, let duration, var tEl):
            tEl += dt
            let rawU = min(1.0, tEl / max(0.2, duration))
            let u = CGFloat(smoothstep(rawU))
            let omt = 1.0 - u
            let desired = CGPoint(
                x: omt * omt * start.x + 2 * omt * u * control.x + u * u * end.x,
                y: omt * omt * start.y + 2 * omt * u * control.y + u * u * end.y
            )
            vel.x = (desired.x - pos.x) / CGFloat(max(0.004, dt))
            vel.y = (desired.y - pos.y) / CGFloat(max(0.004, dt))
            pos = clampToAreas(desired, areas: areas, pad: pad)
            if rawU >= 1.0 {
                behavior = .rest
                squashVel = -3.6
            } else {
                behavior = .curvedGlide(start: start, control: control, end: end, duration: duration, elapsed: tEl)
            }

        case .digitHopChain(let targets, var idx):
            let dest = targets[min(idx, targets.count - 1)]
            let dx = dest.x - pos.x
            let dy = dest.y - pos.y
            vel.x += (dx * 4.2 - vel.x * 3.8) * CGFloat(dt)
            vel.y += (dy * 4.2 - vel.y * 3.8) * CGFloat(dt)
            pos = clampToAreas(CGPoint(x: pos.x + vel.x * CGFloat(dt), y: pos.y + vel.y * CGFloat(dt)), areas: areas, pad: pad * 0.65)
            if hypot(dx, dy) < 16 && hopHeight <= 1.0 {
                if idx + 1 < targets.count {
                    idx += 1
                    behavior = .digitHopChain(targets: targets, index: idx)
                    hopVel = Double.random(in: 195...260)
                    squashVel = 5.4
                    spawnSparks(count: 4)
                } else {
                    behavior = .rest
                    squashVel = -5.2
                }
            }

        case .orbitDrift(let center, let rx, let ry, let freqX, let freqY, let phase, let until):
            let ox = center.x + CGFloat(sin(elapsed * freqX + phase)) * rx
            let oy = center.y + CGFloat(sin(elapsed * freqY + phase * 1.4)) * ry
            let dest = clampToAreas(CGPoint(x: ox, y: oy), areas: areas, pad: pad)
            vel.x += ((dest.x - pos.x) * 2.4 - vel.x * 3.0) * CGFloat(dt)
            vel.y += ((dest.y - pos.y) * 2.4 - vel.y * 3.0) * CGFloat(dt)
            pos = clampToAreas(CGPoint(x: pos.x + vel.x * CGFloat(dt), y: pos.y + vel.y * CGFloat(dt)), areas: areas, pad: pad)
            if elapsed >= until {
                behavior = .rest
            }

        case .quickDash(let dest):
            let dx = dest.x - pos.x
            let dy = dest.y - pos.y
            vel.x += (dx * 7.8 - vel.x * 4.2) * CGFloat(dt)
            vel.y += (dy * 7.8 - vel.y * 4.2) * CGFloat(dt)
            pos = clampToAreas(CGPoint(x: pos.x + vel.x * CGFloat(dt), y: pos.y + vel.y * CGFloat(dt)), areas: areas, pad: pad)
            if hypot(dx, dy) < 12 && hypot(vel.x, vel.y) < 35 {
                behavior = .rest
                squashVel = -5.8
                rippleAmp = max(rippleAmp, 0.13)
            }
        }
    }

    func poke(at point: CGPoint, areas: [CGRect]) {
        guard splitPhase == 0 else { return }
        let pad = max(currentRadius * 1.05, 30)
        let dest = clampToAreas(point, areas: areas, pad: pad)
        behavior = .quickDash(target: dest)
        nextBehaviorTime = elapsed + Double.random(in: 4.5...10.0)
        hopVel = max(hopVel, 205.0)
        squashVel = 6.2
        rippleAmp = 0.16
        startShapeMorph()
        startStyleTransition()
        eyeMood = Bool.random() ? .happy : .spark
        nextMoodTime = elapsed + Double.random(in: 2.2...4.5)
        spawnSparks(count: 7)
    }

    private func startShapeMorph() {
        let cur = morphProgress > 0.5 ? targetShape : currentShape
        let others = MinimalShapeKind.allCases.filter { $0 != cur }
        currentShape = cur
        targetShape = others.randomElement() ?? .blob
        morphProgress = 0.0
        morphSpeed = Double.random(in: 0.45...1.65)
        rippleAmp = max(rippleAmp, 0.12)
        squashVel += Double.random(in: 2.2...3.8)
        if Double.random(in: 0...1) < 0.36 {
            let pool: [MinimalAccentKind] = [.none, .none, .none, .shades, .halo, .orbit]
            accent = pool.randomElement() ?? .none
        }
        spawnSparks(count: 5)
    }

    private func startStyleTransition() {
        let cur = styleProgress > 0.5 ? targetStyle : currentStyle
        let others = MinimalStyleKind.allCases.filter { $0 != cur }
        currentStyle = cur
        targetStyle = others.randomElement() ?? .matteCobalt
        styleProgress = 0.0
        styleSpeed = Double.random(in: 0.40...1.40)
    }

    private func pickRandomMood() {
        let pool: [MinimalEyeMood] = [.pill, .pill, .pill, .happy, .calm, .quirky, .spark, .led]
        eyeMood = pool.randomElement() ?? .pill
    }

    private func triggerMitosisSplit(areas: [CGRect], pad: CGFloat) {
        guard splitPhase == 0 else { return }
        let st = activeStyle()
        let r = Double(currentRadius)
        let cx = Double(pos.x), cy = Double(pos.y) - hopHeight
        let count = Int.random(in: 4...6)
        miniBlobs = (0..<count).map { i in
            let ang = (Double(i) / Double(count)) * 2.0 * .pi + Double.random(in: -0.3...0.3)
            let spd = Double.random(in: 115...215)
            let pick = i == 0 ? targetStyle : (MinimalStyleKind.allCases.randomElement() ?? .matteCobalt)
            return MiniBlob(
                x: cx, y: cy,
                vx: cos(ang) * spd, vy: sin(ang) * spd - 55,
                r: r * Double.random(in: 0.28...0.40),
                rgb: i == 0 ? st.rgb : pick.rgb,
                mode: pick.mode,
                darkEyes: pick.darkEyes,
                phase: Double.random(in: 0...(2.0 * .pi))
            )
        }
        gatherPoint = randomPoint(in: areas, pad: pad)
        splitPhase = 1
        splitTimer = 0.0
        spawnSparks(count: 8)
    }

    private func spawnSparks(count: Int) {
        let st = activeStyle()
        let ox = Double(pos.x), oy = Double(pos.y) - hopHeight
        for _ in 0..<count {
            let ang = Double.random(in: 0...(2.0 * .pi))
            let spd = Double.random(in: 35...95)
            let life = Double.random(in: 0.32...0.72)
            sparks.append(MinimalSpark(
                x: ox, y: oy, vx: cos(ang) * spd, vy: sin(ang) * spd,
                r: Double.random(in: 1.5...3.2), life: life, maxLife: life, rgb: st.rgb
            ))
        }
        if sparks.count > 36 { sparks.removeFirst(sparks.count - 36) }
    }
}

// MARK: - Ambient Glow & Giant Crisp 7-Segment Elapsed Stopwatch

private let minimalSevenSegMasks: [UInt8] = [
    0b0111111, // 0
    0b0000110, // 1
    0b1011011, // 2
    0b1001111, // 3
    0b1100110, // 4
    0b1101101, // 5
    0b1111101, // 6
    0b0000111, // 7
    0b1111111, // 8
    0b1101111  // 9
]

private func computeStopwatchLayout(in container: CGRect, elapsedSeconds: Double) -> StopwatchLayout {
    let totalSec = Int(elapsedSeconds)
    let isSix = totalSec >= 3600
    let digitAspect: CGFloat = 0.56
    let pairGap: CGFloat = 0.14
    let colonW: CGFloat = 0.22
    let colonPad: CGFloat = 0.09
    let totalUnits: CGFloat = isSix
        ? (6 * digitAspect + 3 * pairGap + 2 * colonW + 4 * colonPad)
        : (4 * digitAspect + 2 * pairGap + 1 * colonW + 2 * colonPad)

    let availW = container.width * 0.46
    let availH = container.height * (container.height < 210 ? 0.36 : 0.30)
    let digitH = min(max(min(availW / totalUnits, availH), 26), 108)
    let digitW = digitH * digitAspect
    let totalW = totalUnits * digitH
    let cx = container.midX
    let cy = container.midY + (container.height >= 180 ? 4 : 0)
    let startX = cx - totalW * 0.5
    let topY = cy - digitH * 0.5

    var rects: [CGRect] = []
    var x = startX
    let count = isSix ? 6 : 4
    for i in 0..<count {
        rects.append(CGRect(x: x, y: topY, width: digitW, height: digitH))
        x += digitW
        if i < count - 1 {
            x += (i % 2 == 1) ? (colonW + 2 * colonPad) * digitH : pairGap * digitH
        }
    }
    return StopwatchLayout(
        container: container,
        digitRects: rects,
        digitH: digitH,
        digitW: digitW,
        centerX: cx,
        centerY: cy,
        isSix: isSix
    )
}

private func drawAmbientGlow(in ctx: inout GraphicsContext, clockLayout: StopwatchLayout, style: ActiveMinimalStyle) {
    let r = max(clockLayout.container.width, clockLayout.container.height) * 0.52
    let grad = Gradient(stops: [
        .init(color: style.rgb.color(opacity: 0.085), location: 0.0),
        .init(color: Color.clear, location: 1.0)
    ])
    ctx.fill(
        Path(clockLayout.container),
        with: .radialGradient(grad, center: CGPoint(x: clockLayout.centerX, y: clockLayout.centerY), startRadius: 8, endRadius: r)
    )
}

private func drawMinimalStopwatch(
    in ctx: inout GraphicsContext,
    layout: StopwatchLayout,
    elapsedSeconds: Double,
    style: ActiveMinimalStyle
) {
    let totalSec = Int(elapsedSeconds)
    let subsec = elapsedSeconds - floor(elapsedSeconds)
    let h = (totalSec / 3600) % 100
    let m = (totalSec / 60) % 60
    let s = totalSec % 60
    let digits = layout.isSix
        ? [h / 10, h % 10, m / 10, m % 10, s / 10, s % 10]
        : [m / 10, m % 10, s / 10, s % 10]

    // Clean monochrome-ice digits subtly harmonized with Blandiblú
    let digitCol = RGB(0.878, 0.925, 0.980).mixed(with: style.rgb, t: 0.22)
    let pulse = 0.28 + 0.72 * pow(cos(subsec * .pi), 2.0)
    let segT = layout.digitH * 0.105

    var clockCtx = ctx
    let toO = CGAffineTransform(translationX: layout.centerX, y: layout.centerY)
    let skew = CGAffineTransform(a: 1, b: 0, c: -0.065, d: 1, tx: 0, ty: 0)
    let fromO = CGAffineTransform(translationX: -layout.centerX, y: -layout.centerY)
    clockCtx.concatenate(fromO.concatenating(skew).concatenating(toO))

    for i in 0..<digits.count {
        let dr = layout.digitRects[i]
        drawMinimalSevenSegDigit(in: &clockCtx, digit: digits[i], rect: dr, thickness: segT, color: digitCol)
        if i < digits.count - 1 && i % 2 == 1 {
            let nextDr = layout.digitRects[i + 1]
            let colX = (dr.maxX + nextDr.minX) * 0.5
            let ds = segT * 0.86
            for f in [0.31, 0.69] as [CGFloat] {
                let p = Path(roundedRect: CGRect(x: colX - ds * 0.5, y: dr.minY + dr.height * f - ds * 0.5, width: ds, height: ds), cornerRadius: ds * 0.28)
                clockCtx.fill(p, with: .color(digitCol.color(opacity: 0.88 * pulse)))
            }
        }
    }
}

private func drawMinimalSevenSegDigit(
    in ctx: inout GraphicsContext,
    digit: Int,
    rect: CGRect,
    thickness t: CGFloat,
    color: RGB
) {
    let mask = minimalSevenSegMasks[max(0, min(9, digit))]
    let gap = max(1.4, t * 0.22)
    let ht = t * 0.5
    let midY = rect.midY

    let segs: [Path] = [
        hexSegH(x1: rect.minX + ht + gap, x2: rect.maxX - ht - gap, y: rect.minY + ht, t: t),
        hexSegV(x: rect.maxX - ht, y1: rect.minY + ht + gap, y2: midY - gap, t: t),
        hexSegV(x: rect.maxX - ht, y1: midY + gap, y2: rect.maxY - ht - gap, t: t),
        hexSegH(x1: rect.minX + ht + gap, x2: rect.maxX - ht - gap, y: rect.maxY - ht, t: t),
        hexSegV(x: rect.minX + ht, y1: midY + gap, y2: rect.maxY - ht - gap, t: t),
        hexSegV(x: rect.minX + ht, y1: rect.minY + ht + gap, y2: midY - gap, t: t),
        hexSegH(x1: rect.minX + ht + gap, x2: rect.maxX - ht - gap, y: midY, t: t)
    ]

    let ghost = Color.white.opacity(0.032)
    for i in 0..<7 {
        if (mask & (1 << i)) != 0 {
            ctx.drawLayer { l in
                l.addFilter(.blur(radius: max(3.5, t * 0.52)))
                l.fill(segs[i], with: .color(color.color(opacity: 0.24)))
            }
            ctx.fill(segs[i], with: .color(color.color(opacity: 0.94)))
        } else {
            ctx.fill(segs[i], with: .color(ghost))
        }
    }
}

private func hexSegH(x1: CGFloat, x2: CGFloat, y: CGFloat, t: CGFloat) -> Path {
    let ht = t * 0.5, bv = min(ht, max(1.0, (x2 - x1) * 0.24))
    var p = Path()
    p.move(to: CGPoint(x: x1, y: y))
    p.addLine(to: CGPoint(x: x1 + bv, y: y - ht))
    p.addLine(to: CGPoint(x: x2 - bv, y: y - ht))
    p.addLine(to: CGPoint(x: x2, y: y))
    p.addLine(to: CGPoint(x: x2 - bv, y: y + ht))
    p.addLine(to: CGPoint(x: x1 + bv, y: y + ht))
    p.closeSubpath()
    return p
}

private func hexSegV(x: CGFloat, y1: CGFloat, y2: CGFloat, t: CGFloat) -> Path {
    let ht = t * 0.5, bv = min(ht, max(1.0, (y2 - y1) * 0.24))
    var p = Path()
    p.move(to: CGPoint(x: x, y: y1))
    p.addLine(to: CGPoint(x: x + ht, y: y1 + bv))
    p.addLine(to: CGPoint(x: x + ht, y: y2 - bv))
    p.addLine(to: CGPoint(x: x, y: y2))
    p.addLine(to: CGPoint(x: x - ht, y: y2 - bv))
    p.addLine(to: CGPoint(x: x - ht, y: y1 + bv))
    p.closeSubpath()
    return p
}

// MARK: - Minimalist Blandiblú Renderer (Eyes Only, Zero Clutter)

private func drawMinimalBlandiblu(in ctx: inout GraphicsContext, sim: BlandibluMinimalSimulation, style: ActiveMinimalStyle) {
    // Subtle minimalist sparks
    for sp in sim.sparks {
        let a = max(0.0, sp.life / sp.maxLife)
        let sr = CGFloat(sp.r * a)
        ctx.fill(
            Path(ellipseIn: CGRect(x: sp.x - Double(sr), y: sp.y - Double(sr), width: Double(sr * 2), height: Double(sr * 2))),
            with: .color(sp.rgb.color(opacity: 0.65 * a))
        )
    }

    // Mitosis mini-blobs
    if sim.splitPhase != 0 {
        for mb in sim.miniBlobs {
            let r = CGFloat(mb.r)
            let wob = CGFloat(0.06 * sin(sim.elapsed * 7.0 + mb.phase))
            let rect = CGRect(x: CGFloat(mb.x) - r * (1 - wob), y: CGFloat(mb.y) - r * (1 + wob), width: r * 2 * (1 - wob), height: r * 2 * (1 + wob))
            let p = Path(ellipseIn: rect)
            if mb.mode == .line {
                ctx.fill(p, with: .color(ApexTheme.surface0.opacity(0.55)))
                ctx.stroke(p, with: .color(mb.rgb.color(opacity: 0.92)), lineWidth: 1.7)
            } else {
                ctx.fill(p, with: .color(mb.rgb.color(opacity: 0.88)))
            }
            drawMinimalEyes(
                in: &ctx,
                center: CGPoint(x: mb.x, y: mb.y),
                radius: r * 0.9,
                darkEyes: mb.darkEyes,
                mood: .pill,
                gaze: CGPoint(x: mb.vx * 0.03, y: mb.vy * 0.03),
                blinkClose: 0,
                isPixel: false,
                elapsed: sim.elapsed
            )
        }
        return
    }

    let r = sim.currentRadius
    let hop = CGFloat(sim.hopHeight)
    let groundY = sim.pos.y + r * 0.90
    let center = CGPoint(x: sim.pos.x, y: sim.pos.y - hop)

    // Subtle minimal contact shadow
    let hf = max(0.24, 1.0 - Double(hop) / Double(r * 3.2))
    let sw = r * 1.44 * CGFloat(hf)
    let sh = r * 0.24 * CGFloat(hf)
    ctx.fill(
        Path(ellipseIn: CGRect(x: sim.pos.x - sw * 0.5, y: groundY - sh * 0.5, width: sw, height: sh)),
        with: .color(Color.black.opacity(0.32 * hf))
    )

    // Smooth morphing parameters
    let mt = smoothstep(sim.morphProgress)
    let a0 = sim.currentShape.aspect, a1 = sim.targetShape.aspect
    let ax = a0.width + (a1.width - a0.width) * CGFloat(mt)
    let ay = a0.height + (a1.height - a0.height) * CGFloat(mt)
    let breathe = 0.025 * sin(sim.elapsed * 2.7)
    let sy = CGFloat(1.0 + sim.squash + breathe) * ay
    let sx = CGFloat(1.0 - sim.squash * 0.75 - breathe * 0.5) * ax
    let tilt = max(-0.20, min(0.20, Double(sim.vel.x) * 0.0011))

    func evalRadius(_ ang: Double) -> Double {
        let r0 = sim.currentShape.radius(angle: ang, phase: sim.elapsed)
        let r1 = sim.targetShape.radius(angle: ang, phase: sim.elapsed)
        return (r0 + (r1 - r0) * mt + sim.rippleAmp * sin(6.0 * ang - sim.ripplePhase)) * Double(r)
    }

    func contourPath(scaleMult: Double = 1.0) -> Path {
        let count = 64
        var pts: [CGPoint] = []
        pts.reserveCapacity(count)
        let ct = cos(tilt), st = sin(tilt)
        for i in 0..<count {
            let ang = (Double(i) / Double(count)) * 2.0 * .pi
            let rad = evalRadius(ang) * scaleMult
            let lx = cos(ang) * rad * Double(sx)
            let ly = sin(ang) * rad * Double(sy)
            pts.append(CGPoint(x: center.x + CGFloat(lx * ct - ly * st), y: center.y + CGFloat(lx * st + ly * ct)))
        }
        return smoothClosedPath(through: pts)
    }

    let isPixel = (style.mode == .pixel)

    switch style.mode {
    case .pixel:
        let cell = max(5.0, round(Double(r) * 0.16))
        let span = Int(ceil((Double(r) * 1.35) / cell))
        var pxPath = Path()
        for gy in -span...span {
            for gx in -span...span {
                let lx = Double(gx) * cell / Double(sx)
                let ly = Double(gy) * cell / Double(sy)
                if hypot(lx, ly) <= evalRadius(atan2(ly, lx)) {
                    pxPath.addRect(CGRect(
                        x: round(Double(center.x) + Double(gx) * cell - cell * 0.5),
                        y: round(Double(center.y) + Double(gy) * cell - cell * 0.5),
                        width: cell - 1.0,
                        height: cell - 1.0
                    ))
                }
            }
        }
        ctx.fill(pxPath, with: .color(style.rgb.color(opacity: 0.90)))

    case .dots:
        let step = max(5.5, Double(r) * 0.175)
        let span = Int(ceil((Double(r) * 1.35) / step))
        let dotR = step * 0.34
        var dotsPath = Path()
        for gy in -span...span {
            for gx in -span...span {
                let lx = Double(gx) * step / Double(sx)
                let ly = Double(gy) * step / Double(sy)
                let dist = hypot(lx, ly)
                let maxD = evalRadius(atan2(ly, lx))
                if dist <= maxD {
                    let dr = dist > maxD - step * 0.45 ? dotR * 0.68 : dotR
                    dotsPath.addEllipse(in: CGRect(
                        x: Double(center.x) + Double(gx) * step - dr,
                        y: Double(center.y) + Double(gy) * step - dr,
                        width: dr * 2,
                        height: dr * 2
                    ))
                }
            }
        }
        ctx.fill(dotsPath, with: .color(style.rgb.color(opacity: 0.88)))

    case .line:
        let body = contourPath()
        ctx.fill(body, with: .color(ApexTheme.surface0.opacity(0.42)))
        ctx.stroke(body, with: .color(style.rgb.color(opacity: 0.95)), lineWidth: 2.0)

    case .glass:
        let body = contourPath()
        ctx.fill(
            body,
            with: .linearGradient(
                Gradient(colors: [style.rgb.color(opacity: 0.28), style.rgb.color(opacity: 0.08)]),
                startPoint: CGPoint(x: center.x - r, y: center.y - r),
                endPoint: CGPoint(x: center.x + r, y: center.y + r)
            )
        )
        ctx.stroke(body, with: .color(style.rgb.color(opacity: 0.68)), lineWidth: 1.4)

    case .echo:
        let outer = contourPath(scaleMult: 1.16)
        ctx.stroke(outer, with: .color(style.rgb.color(opacity: 0.28)), lineWidth: 1.2)
        let body = contourPath()
        ctx.fill(body, with: .color(style.rgb.color(opacity: 0.22)))
        ctx.stroke(body, with: .color(style.rgb.color(opacity: 0.90)), lineWidth: 1.8)

    case .matte:
        let body = contourPath()
        let deep = style.rgb.mixed(with: RGB(0.055, 0.070, 0.110), t: 0.22)
        ctx.fill(
            body,
            with: .linearGradient(
                Gradient(colors: [style.rgb.color(opacity: 0.90), deep.color(opacity: 0.88)]),
                startPoint: CGPoint(x: center.x, y: center.y - r),
                endPoint: CGPoint(x: center.x, y: center.y + r)
            )
        )
        ctx.stroke(body, with: .color(Color.white.opacity(0.16)), lineWidth: 1.0)
    }

    // Minimalist eyes ONLY (no mouth, no cheeks!) + optional geometric accent
    let faceCenter = CGPoint(x: center.x + sim.faceLag.x, y: center.y - r * 0.02 + sim.faceLag.y)
    let blinkClose: CGFloat = sim.blinkProgress > 0.0
        ? CGFloat(sim.blinkProgress <= 1.0 ? sim.blinkProgress : (2.0 - sim.blinkProgress))
        : 0.0

    if sim.accent != .shades {
        drawMinimalEyes(
            in: &ctx,
            center: faceCenter,
            radius: r,
            darkEyes: style.darkEyes,
            mood: sim.eyeMood,
            gaze: sim.gazeOffset,
            blinkClose: blinkClose,
            isPixel: isPixel,
            elapsed: sim.elapsed
        )
    }
    drawMinimalAccent(in: &ctx, center: faceCenter, radius: r, style: style, accent: sim.accent, tilt: tilt, elapsed: sim.elapsed)
}

private func drawMinimalEyes(
    in ctx: inout GraphicsContext,
    center: CGPoint,
    radius r: CGFloat,
    darkEyes: Bool,
    mood: MinimalEyeMood,
    gaze: CGPoint,
    blinkClose: CGFloat,
    isPixel: Bool,
    elapsed: Double
) {
    let es = r * 0.30
    let gx = max(-r * 0.14, min(r * 0.14, gaze.x * (r / 28.0)))
    let gy = max(-r * 0.12, min(r * 0.12, gaze.y * (r / 28.0)))
    let left = CGPoint(x: center.x - es + gx, y: center.y - r * 0.02 + gy)
    let right = CGPoint(x: center.x + es + gx, y: center.y - r * 0.02 + gy)
    let col = darkEyes ? ApexTheme.surface0 : Color(red: 0.96, green: 0.98, blue: 1.0)

    if isPixel {
        let px = max(4.0, round(r * 0.14))
        let h = blinkClose > 0.55 ? max(2.0, round(px * 0.5)) : round(px * 2.1)
        let w = round(px * 1.3)
        for pt in [left, right] {
            ctx.fill(Path(CGRect(x: round(pt.x - w * 0.5), y: round(pt.y - h * 0.5), width: w, height: h)), with: .color(col))
        }
        return
    }

    switch mood {
    case .happy:
        for pt in [left, right] {
            var arc = Path()
            arc.addArc(center: CGPoint(x: pt.x, y: pt.y + r * 0.07), radius: r * 0.145, startAngle: .degrees(202), endAngle: .degrees(338), clockwise: false)
            ctx.stroke(arc, with: .color(col), style: StrokeStyle(lineWidth: max(2.3, r * 0.082), lineCap: .round))
        }

    case .calm:
        for pt in [left, right] {
            var line = Path()
            line.move(to: CGPoint(x: pt.x - r * 0.13, y: pt.y))
            line.addLine(to: CGPoint(x: pt.x + r * 0.13, y: pt.y))
            ctx.stroke(line, with: .color(col), style: StrokeStyle(lineWidth: max(2.3, r * 0.08), lineCap: .round))
        }

    case .spark:
        let sr = max(2.0, r * CGFloat(0.17 + 0.025 * sin(elapsed * 6.0)) * (1.0 - blinkClose * 0.85))
        for pt in [left, right] {
            drawMinimalSpark4(in: &ctx, center: pt, radius: sr, color: col)
        }

    case .led:
        let lw = r * 0.25
        let lh = max(2.5, r * 0.11 * (1.0 - blinkClose * 0.85))
        for pt in [left, right] {
            let p = Path(roundedRect: CGRect(x: pt.x - lw * 0.5, y: pt.y - lh * 0.5, width: lw, height: lh), cornerRadius: lh * 0.5)
            ctx.fill(p, with: .color(col))
        }

    case .pill, .quirky:
        let openY = max(0.10, 1.0 - blinkClose * 0.90)
        let scales: [(CGPoint, CGFloat)] = [
            (left, mood == .quirky ? 1.24 : 1.0),
            (right, mood == .quirky ? 0.72 : 1.0)
        ]
        for (pt, sc) in scales {
            let ew = r * 0.125 * sc
            let eh = r * 0.215 * sc * openY
            let p = Path(roundedRect: CGRect(x: pt.x - ew, y: pt.y - eh, width: ew * 2, height: eh * 2), cornerRadius: min(ew, eh))
            ctx.fill(p, with: .color(col))
        }
    }
}

private func drawMinimalAccent(
    in ctx: inout GraphicsContext,
    center: CGPoint,
    radius r: CGFloat,
    style: ActiveMinimalStyle,
    accent: MinimalAccentKind,
    tilt: Double,
    elapsed: Double
) {
    guard accent != .none else { return }
    var aCtx = ctx
    aCtx.translateBy(x: center.x, y: center.y)
    aCtx.rotate(by: .radians(tilt))

    switch accent {
    case .none:
        break
    case .shades:
        let w = r * 0.92, h = r * 0.20, y = -r * 0.04
        let col = style.darkEyes ? ApexTheme.surface0 : Color(red: 0.96, green: 0.98, blue: 1.0).opacity(0.92)
        aCtx.fill(Path(roundedRect: CGRect(x: -w * 0.5, y: y - h * 0.5, width: w, height: h), cornerRadius: h * 0.35), with: .color(col))
    case .halo:
        let hy = -r * 1.18 - CGFloat(sin(elapsed * 3.0) * 3.0)
        aCtx.stroke(
            Path(ellipseIn: CGRect(x: -r * 0.42, y: hy - r * 0.11, width: r * 0.84, height: r * 0.22)),
            with: .color(style.rgb.color(opacity: 0.85)),
            lineWidth: 1.6
        )
    case .orbit:
        let a = elapsed * 2.4
        let ox = CGFloat(cos(a)) * r * 1.28
        let oy = CGFloat(sin(a)) * r * 0.38 - r * 0.25
        aCtx.stroke(
            Path(ellipseIn: CGRect(x: -r * 1.28, y: -r * 0.25 - r * 0.38, width: r * 2.56, height: r * 0.76)),
            with: .color(style.rgb.color(opacity: 0.22)),
            lineWidth: 1.0
        )
        let dr = max(3.0, r * 0.085)
        aCtx.fill(Path(ellipseIn: CGRect(x: ox - dr, y: oy - dr, width: dr * 2, height: dr * 2)), with: .color(style.rgb.color(opacity: 0.95)))
    }
}

// MARK: - Vector Helpers

private func smoothClosedPath(through points: [CGPoint]) -> Path {
    var path = Path()
    guard points.count >= 3 else { return path }
    let count = points.count
    let firstMid = CGPoint(x: (points[count - 1].x + points[0].x) * 0.5, y: (points[count - 1].y + points[0].y) * 0.5)
    path.move(to: firstMid)
    for i in 0..<count {
        let p = points[i]
        let next = points[(i + 1) % count]
        let mid = CGPoint(x: (p.x + next.x) * 0.5, y: (p.y + next.y) * 0.5)
        path.addQuadCurve(to: mid, control: p)
    }
    path.closeSubpath()
    return path
}

private func drawMinimalSpark4(in ctx: inout GraphicsContext, center: CGPoint, radius r: CGFloat, color: Color) {
    let inn = r * 0.22
    var p = Path()
    p.move(to: CGPoint(x: center.x, y: center.y - r))
    p.addLine(to: CGPoint(x: center.x + inn, y: center.y - inn))
    p.addLine(to: CGPoint(x: center.x + r, y: center.y))
    p.addLine(to: CGPoint(x: center.x + inn, y: center.y + inn))
    p.addLine(to: CGPoint(x: center.x, y: center.y + r))
    p.addLine(to: CGPoint(x: center.x - inn, y: center.y + inn))
    p.addLine(to: CGPoint(x: center.x - r, y: center.y))
    p.addLine(to: CGPoint(x: center.x - inn, y: center.y - inn))
    p.closeSubpath()
    ctx.fill(p, with: .color(color))
}

private func smoothstep(_ t: Double) -> Double {
    let x = min(max(t, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)
}

private func normalizeAngle(_ a: Double) -> Double {
    var v = a.truncatingRemainder(dividingBy: 2.0 * .pi)
    if v > .pi { v -= 2.0 * .pi }
    if v < -.pi { v += 2.0 * .pi }
    return v
}

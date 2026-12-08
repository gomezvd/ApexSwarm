import AppKit
import SwiftUI
import WebKit

// MARK: - WKWebView with Live JS Console, Runtime Error Capture (apexErrorBridge) & FPS Bridge

final class WebViewSnapshotBox: @unchecked Sendable {
    var captureJPEG: ((@escaping (String?) -> Void) -> Void)?
    var capturePNG: ((@escaping (String?) -> Void) -> Void)?
}

struct ApexWebView: NSViewRepresentable {
    let htmlContent: String
    let reloadToken: UUID
    @Binding var runtimeErrors: [String]
    let onConsole: (ConsoleEntry) -> Void
    let onFPS: (Int) -> Void
    let onDidFinishLoad: () -> Void
    var onRegisterSnapshot: ((@escaping (@escaping (String?) -> Void) -> Void) -> Void)? = nil
    var snapshotBox: WebViewSnapshotBox? = nil

    func makeCoordinator() -> Coordinator {
        Coordinator(
            onRuntimeError: { errMsg, line in
                let trimmed = errMsg.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmed.isEmpty else { return }
                let isNew = !runtimeErrors.contains(trimmed)
                if isNew && runtimeErrors.count < 40 {
                    runtimeErrors.append(trimmed)
                }
                if isNew {
                    onConsole(ConsoleEntry(level: "error", message: trimmed, line: (line ?? 0) > 0 ? line : nil))
                }
            },
            onConsole: onConsole,
            onFPS: onFPS,
            onDidFinishLoad: onDidFinishLoad
        )
    }

    func makeNSView(context: Context) -> WKWebView {
        let cfg = WKWebViewConfiguration()
        let ucc = WKUserContentController()
        ucc.add(context.coordinator, name: "apexErrorBridge")
        ucc.add(context.coordinator, name: "apexConsole")
        ucc.add(context.coordinator, name: "apexFps")
        ucc.addUserScript(
            WKUserScript(source: Self.errorBridgeScript, injectionTime: .atDocumentStart, forMainFrameOnly: true)
        )
        ucc.addUserScript(
            WKUserScript(source: Self.bridge, injectionTime: .atDocumentStart, forMainFrameOnly: true)
        )
        cfg.userContentController = ucc
        cfg.websiteDataStore = .nonPersistent()
        cfg.preferences.javaScriptCanOpenWindowsAutomatically = false

        let webView = WKWebView(frame: .zero, configuration: cfg)
        webView.setValue(false, forKey: "drawsBackground")
        webView.navigationDelegate = context.coordinator
        loadPreview(into: webView, coordinator: context.coordinator)
        registerSnapshotClosures(for: webView)
        return webView
    }

    func updateNSView(_ webView: WKWebView, context: Context) {
        if context.coordinator.lastToken != reloadToken || context.coordinator.lastHTML != htmlContent {
            loadPreview(into: webView, coordinator: context.coordinator)
        }
    }

    static func dismantleNSView(_ webView: WKWebView, coordinator: Coordinator) {
        coordinator.isActive = false
        webView.stopLoading()
        webView.navigationDelegate = nil
        let content = webView.configuration.userContentController
        content.removeAllScriptMessageHandlers()
        content.removeAllUserScripts()
    }

    private func loadPreview(into webView: WKWebView, coordinator: Coordinator) {
        let url = URL(string: "https://apex-preview.invalid/\(UUID().uuidString)")!
        let policy = [
            "default-src 'none'",
            "connect-src https://unpkg.com https://cdn.jsdelivr.net https://cdnjs.cloudflare.com https://esm.sh data: blob:",
            "script-src 'unsafe-inline' 'unsafe-eval' blob: data: https://unpkg.com https://cdn.jsdelivr.net https://cdnjs.cloudflare.com https://esm.sh",
            "style-src 'unsafe-inline' https://fonts.googleapis.com https://unpkg.com https://cdn.jsdelivr.net https://cdnjs.cloudflare.com",
            "img-src data: blob:",
            "media-src data: blob:",
            "font-src data: https://fonts.gstatic.com https://unpkg.com https://cdn.jsdelivr.net https://cdnjs.cloudflare.com",
            "worker-src blob: data:",
            "frame-src 'none'",
            "object-src 'none'",
            "base-uri 'none'",
            "form-action 'none'",
        ].joined(separator: "; ")
        guard let response = HTTPURLResponse(
            url: url, statusCode: 200, httpVersion: "HTTP/1.1",
            headerFields: ["Content-Type": "text/html; charset=utf-8", "Content-Security-Policy": policy]
        ) else { return }
        coordinator.lastToken = reloadToken
        coordinator.lastHTML = htmlContent
        coordinator.nextPreviewURL = url
        webView.loadSimulatedRequest(URLRequest(url: url), response: response, responseData: Data(htmlContent.utf8))
    }

    private func registerSnapshotClosures(for webView: WKWebView) {
        let jpegClosure: (@escaping (String?) -> Void) -> Void = { [weak webView] completion in
            DispatchQueue.main.async {
                guard let wv = webView else {
                    completion(nil)
                    return
                }
                let snapCfg = WKSnapshotConfiguration()
                wv.takeSnapshot(with: snapCfg) { image, _ in
                    if let img = image {
                        completion(StackController.encodeImageToJPEGDataURL(img, maxDimension: 1024))
                    } else {
                        completion(nil)
                    }
                }
            }
        }
        let pngClosure: (@escaping (String?) -> Void) -> Void = { [weak webView] completion in
            DispatchQueue.main.async {
                guard let wv = webView else {
                    completion(nil)
                    return
                }
                let snapCfg = WKSnapshotConfiguration()
                wv.takeSnapshot(with: snapCfg) { image, _ in
                    if let img = image {
                        completion(Self.encodeImageToPNGBase64(img, maxDimension: 1024))
                    } else {
                        completion(nil)
                    }
                }
            }
        }
        snapshotBox?.captureJPEG = jpegClosure
        snapshotBox?.capturePNG = pngClosure
        if let onRegisterSnapshot {
            DispatchQueue.main.async {
                onRegisterSnapshot(jpegClosure)
            }
        }
    }

    static func encodeImageToPNGBase64(_ image: NSImage, maxDimension: CGFloat = 1024) -> String? {
        var targetSize = image.size
        guard targetSize.width > 1, targetSize.height > 1 else { return nil }
        let maxSide = max(targetSize.width, targetSize.height)
        if maxSide > maxDimension {
            let scale = maxDimension / maxSide
            targetSize = NSSize(width: floor(targetSize.width * scale), height: floor(targetSize.height * scale))
        }
        guard let bitmap = NSBitmapImageRep(
            bitmapDataPlanes: nil,
            pixelsWide: Int(max(1, targetSize.width)),
            pixelsHigh: Int(max(1, targetSize.height)),
            bitsPerSample: 8,
            samplesPerPixel: 4,
            hasAlpha: true,
            isPlanar: false,
            colorSpaceName: .deviceRGB,
            bytesPerRow: 0,
            bitsPerPixel: 0
        ) else { return nil }
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: bitmap)
        image.draw(in: NSRect(origin: .zero, size: targetSize), from: .zero, operation: .copy, fraction: 1.0)
        NSGraphicsContext.restoreGraphicsState()
        guard let pngData = bitmap.representation(using: .png, properties: [:]) else { return nil }
        return pngData.base64EncodedString()
    }

    /// Dedicated Layer 4 runtime error telemetry bridge (`apexErrorBridge`) injected at `.atDocumentStart`.
    private static let errorBridgeScript = """
        (function(){
          if (window.__apexErrorBridgeInstalled) return;
          window.__apexErrorBridgeInstalled = true;
          var recentErrors = Object.create(null);
          function reportError(kind, msg, line, stack) {
            try {
              var full = String(msg || 'Runtime error');
              // Ignore benign W3C ResizeObserver loop notifications emitted by WebKit on responsive canvases
              if (/^ResizeObserver loop (completed with undelivered notifications|limit exceeded)/i.test(full)) {
                return;
              }
              if (line && line > 0) full += ' (line ' + line + ')';
              if (stack) {
                var frames = String(stack).split('\\n').slice(0, 6).join(' | ');
                if (frames && full.indexOf(frames.slice(0, 32)) === -1) full += ' :: ' + frames;
              }
              full = full.slice(0, 1200);
              var dedupKey = full.replace(/\\s+/g, ' ').trim();
              var now = Date.now();
              if (recentErrors[dedupKey] && (now - recentErrors[dedupKey]) < 800) {
                return;
              }
              recentErrors[dedupKey] = now;
              window.webkit.messageHandlers.apexErrorBridge.postMessage({
                kind: kind,
                message: full,
                line: line || 0
              });
            } catch (e) {}
          }
          var prevOnError = window.onerror;
          window.onerror = function(message, source, lineno, colno, error) {
            var txt = (error && error.message) ? error.message : String(message || 'Uncaught error');
            var stk = (error && error.stack) ? error.stack : '';
            reportError('onerror', txt, lineno || 0, stk);
            if (typeof prevOnError === 'function') {
              return prevOnError.apply(this, arguments);
            }
            return false;
          };
          window.addEventListener('error', function(ev) {
            var err = ev && ev.error;
            var txt = (ev && (ev.message || (err && err.message))) || 'Runtime error';
            reportError('error', txt, (ev && ev.lineno) || 0, err && err.stack ? err.stack : '');
          });
          window.addEventListener('unhandledrejection', function(ev) {
            var r = ev ? ev.reason : '';
            var txt = (r && r.message) ? r.message : String(r || 'Unhandled promise rejection');
            reportError('unhandledrejection', 'UnhandledRejection: ' + txt, 0, r && r.stack ? r.stack : '');
          });
          document.addEventListener('securitypolicyviolation', function(ev) {
            reportError('csp', 'CSP blocked ' + (ev.violatedDirective || '') + ': ' + (ev.blockedURI || 'inline'), ev.lineNumber || 0, '');
          });
          var origConsoleError = console.error;
          console.error = function() {
            var parts = Array.from(arguments).map(function(a) {
              try {
                return (typeof a === 'object' && a !== null) ? (a.stack || a.message || JSON.stringify(a)) : String(a);
              } catch (e) {
                return String(a);
              }
            });
            reportError('console.error', parts.join(' '), 0, '');
            if (origConsoleError) return origConsoleError.apply(console, arguments);
          };
        })();
        """

    private static let bridge = """
        (function(){
          if (window.__apexBridgeInstalled) return;
          window.__apexBridgeInstalled = true;
          // Observe the context chosen by the app without creating one on its canvas.
          const contexts = new WeakMap();
          const getContext = HTMLCanvasElement.prototype.getContext;
          HTMLCanvasElement.prototype.getContext = function(type, ...options) {
            const context = getContext.call(this, type, ...options);
            if (context) contexts.set(this, type);
            return context;
          };
          window.__apexCanvasSignature = function() {
            const canvas = document.querySelector('canvas');
            if (!canvas) return {has:false, blank:false};
            if (contexts.get(canvas) !== '2d' || canvas.width < 2 || canvas.height < 2) {
              return {has:true, blank:false};
            }
            try {
              const sample = document.createElement('canvas');
              sample.width = 64;
              sample.height = 36;
              const ctx = getContext.call(sample, '2d', {willReadFrequently:true});
              ctx.drawImage(canvas, 0, 0, sample.width, sample.height);
              const pixels = ctx.getImageData(0, 0, sample.width, sample.height).data;
              let nonZero = 0, hash = 0;
              for (let i = 0; i < pixels.length; i += 4) {
                if (pixels[i] + pixels[i+1] + pixels[i+2] > 24) nonZero++;
                for (let j = 0; j < 4; j++) hash = ((hash * 31) + pixels[i+j]) | 0;
              }
              return {has:true, blank:nonZero < 6, hash};
            } catch(e) {
              return {has:true, blank:false};
            }
          };
          function post(level, msg, line) {
            try { window.webkit.messageHandlers.apexConsole.postMessage({level: level, message: String(msg), line: line || 0}); } catch(e) {}
          }
          ['log','warn'].forEach(function(lv){
            const orig = console[lv];
            console[lv] = function(){
              const txt = Array.from(arguments).map(a => {
                try { return typeof a === 'object' ? JSON.stringify(a) : String(a); } catch(e) { return String(a); }
              }).join(' ');
              post(lv, txt, 0);
              if (orig) orig.apply(console, arguments);
            };
          });
          let frames = 0, last = performance.now();
          function tick(now){
            frames++;
            if (now - last >= 1000) {
              try { window.webkit.messageHandlers.apexFps.postMessage(Math.round(frames * 1000 / (now - last))); } catch(e) {}
              frames = 0; last = now;
            }
            requestAnimationFrame(tick);
          }
          requestAnimationFrame(tick);
        })();
        """

    final class Coordinator: NSObject, WKScriptMessageHandler, WKNavigationDelegate {
        let onRuntimeError: (String, Int?) -> Void
        let onConsole: (ConsoleEntry) -> Void
        let onFPS: (Int) -> Void
        let onDidFinishLoad: () -> Void
        var lastToken: UUID = UUID()
        var lastHTML: String = ""
        var nextPreviewURL: URL?
        var isActive = true

        init(
            onRuntimeError: @escaping (String, Int?) -> Void,
            onConsole: @escaping (ConsoleEntry) -> Void,
            onFPS: @escaping (Int) -> Void,
            onDidFinishLoad: @escaping () -> Void
        ) {
            self.onRuntimeError = onRuntimeError
            self.onConsole = onConsole
            self.onFPS = onFPS
            self.onDidFinishLoad = onDidFinishLoad
        }

        func webView(
            _ webView: WKWebView, decidePolicyFor navigationAction: WKNavigationAction,
            decisionHandler: @escaping (WKNavigationActionPolicy) -> Void
        ) {
            guard let url = nextPreviewURL,
                  navigationAction.targetFrame?.isMainFrame == true,
                  navigationAction.request.url == url else {
                decisionHandler(.cancel)
                return
            }
            nextPreviewURL = nil
            decisionHandler(.allow)
        }

        func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
            guard isActive else { return }
            DispatchQueue.main.async { [weak self] in
                if self?.isActive == true {
                    self?.onDidFinishLoad()
                }
            }
        }

        func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
            guard isActive, message.frameInfo.isMainFrame else { return }
            if message.name == "apexErrorBridge" {
                let text: String
                var line: Int? = nil
                if let dict = message.body as? [String: Any] {
                    text = String((dict["message"] as? String ?? "").prefix(1200))
                    line = dict["line"] as? Int
                } else if let str = message.body as? String {
                    text = String(str.prefix(1200))
                } else {
                    text = ""
                }
                if !text.isEmpty {
                    let capturedLine = line
                    DispatchQueue.main.async { [weak self] in
                        if self?.isActive == true { self?.onRuntimeError(text, capturedLine) }
                    }
                }
                return
            }
            if message.name == "apexFps", let fps = message.body as? Int {
                DispatchQueue.main.async { [weak self] in
                    if self?.isActive == true { self?.onFPS(fps) }
                }
                return
            }
            if message.name == "apexConsole", let dict = message.body as? [String: Any] {
                let lv = dict["level"] as? String ?? "log"
                let msg = String((dict["message"] as? String ?? "").prefix(2000))
                let ln = dict["line"] as? Int
                let entry = ConsoleEntry(level: lv, message: msg, line: (ln ?? 0) > 0 ? ln : nil)
                DispatchQueue.main.async { [weak self] in
                    if self?.isActive == true { self?.onConsole(entry) }
                }
            }
        }
    }
}

// MARK: - Live Studio Artifact Pane (Layer 4 Studio Harness UI)

struct LiveArtifactPane: View {
    @ObservedObject var controller: StackController
    @ObservedObject private var l10n = AppLocalization.shared
    var interactionBus: BlandibluInteractionBus = BlandibluInteractionBus()
    @State private var showCode: Bool = false
    @State private var showConsole: Bool = false
    @State private var viewportMode: String = "desktop"
    @State private var reloadToken: UUID = UUID()
    @State private var runtimeErrors: [String] = []
    @State private var isRunningHarness: Bool = false
    @State private var harnessModeInFlight: String = "polish"
    @State private var harnessBannerText: String? = nil
    @State private var harnessBannerOK: Bool = true
    @State private var reviewSteps: [StudioReviewStepEvent] = []
    @State private var showReviewTimeline: Bool = false
    @State private var autoFixedArtifactIds: Set<UUID> = []
    @State private var autoFixWatchTask: Task<Void, Never>? = nil
    @State private var harnessStepTask: Task<Void, Never>? = nil

    var body: some View {
        VStack(spacing: 0) {
            headerBar
            Divider().background(ApexTheme.hairline)
            if let art = controller.activeArtifact {
                if art.isWebPreviewable {
                    harnessToolbar(art)
                    if showReviewTimeline && !reviewSteps.isEmpty {
                        Divider().background(ApexTheme.hairline)
                        reviewTimelineDrawer
                    }
                    Divider().background(ApexTheme.hairline)
                }
                ZStack {
                    if art.isWebPreviewable && !showCode {
                        webPreviewBody(art)
                    } else {
                        codeAndSandboxBody(art)
                    }
                    if isRunningHarness || controller.isRunningSandbox {
                        StudioEmptySpaceSensor(slot: .previewBusy, bus: interactionBus)
                    }
                }
            } else {
                EmptyStudioPlaceholderWithSensor(
                    controller: controller,
                    telemetry: controller.telemetry,
                    bus: interactionBus
                )
            }
        }
        .background(ApexTheme.surface0)
        .onChange(of: controller.selectedArtifactId) { _, _ in
            autoFixWatchTask?.cancel()
            harnessStepTask?.cancel()
            harnessStepTask = nil
            runtimeErrors = []
            harnessBannerText = controller.activeArtifact?.harnessSummary
            harnessBannerOK = true
        }
        .onChange(of: controller.currentSessionId) { _, _ in
            autoFixWatchTask?.cancel()
            harnessStepTask?.cancel()
            harnessStepTask = nil
            runtimeErrors = []
            reviewSteps = []
            showReviewTimeline = false
        }
        .onDisappear {
            autoFixWatchTask?.cancel()
            harnessStepTask?.cancel()
            harnessStepTask = nil
            if isRunningHarness {
                isRunningHarness = false
                controller.isHarnessRunning = false
                controller.harnessStatusText = nil
            }
        }
    }

    private var headerBar: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 8) {
                headerTitleAndVersions
                Spacer(minLength: 4)
                headerActionControls
                closePreviewButton
            }
            VStack(spacing: 6) {
                HStack(spacing: 8) {
                    headerTitleAndVersions
                    Spacer(minLength: 4)
                    closePreviewButton
                }
                if controller.activeArtifact != nil {
                    HStack(spacing: 6) {
                        headerActionControls
                        Spacer(minLength: 0)
                    }
                }
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(ApexTheme.surface1)
    }

    @ViewBuilder
    private var headerTitleAndVersions: some View {
        HStack(spacing: 8) {
            Image(systemName: "play.rectangle.fill")
                .foregroundColor(ApexTheme.accent)
            Text(L("Vista Previa", "Preview"))
                .font(.system(size: 13, weight: .semibold))
                .foregroundColor(ApexTheme.textPrimary)
                .lineLimit(1)
                .fixedSize()
            if let art = controller.activeArtifact {
                versionPillSelector(active: art)
            }
        }
    }

    @ViewBuilder
    private var headerActionControls: some View {
        if let art = controller.activeArtifact {
            HStack(spacing: 6) {
                if art.isWebPreviewable {
                    Picker("", selection: $viewportMode) {
                        Image(systemName: "desktopcomputer").tag("desktop")
                        Image(systemName: "ipad").tag("tablet")
                        Image(systemName: "iphone").tag("mobile")
                    }
                    .pickerStyle(.segmented)
                    .frame(width: 90)

                    Button(action: {
                        runtimeErrors = []
                        controller.consoleEntries = []
                        reloadToken = UUID()
                    }) {
                        Image(systemName: "arrow.clockwise")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .help(L("Recargar vista previa", "Reload preview"))
                }

                if art.isSandboxRunnable {
                    Button(action: { controller.runActiveArtifactInSandbox() }) {
                        HStack(spacing: 4) {
                            Image(systemName: "play.fill")
                            Text(controller.isRunningSandbox ? L("Ejecutando...", "Running...") : L("Ejecutar", "Run"))
                        }
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(ApexTheme.accent)
                    .controlSize(.small)
                    .disabled(controller.isRunningSandbox)
                    .fixedSize()
                }

                Button(showCode ? L("Vista Previa", "Preview") : L("Código", "Code")) {
                    showCode.toggle()
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(!art.isWebPreviewable)
                .fixedSize()

                Menu {
                    Button(L("Guardar archivo", "Save file")) { controller.saveActiveArtifactToWorkspace() }
                    Button(L("Abrir en Navegador", "Open in Browser")) { controller.openActiveArtifactInBrowser() }
                    Button(L("Copiar Código", "Copy Code")) {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(art.code, forType: .string)
                        controller.showToast(L("Código copiado", "Code copied"))
                    }
                } label: {
                    Image(systemName: "square.and.arrow.up")
                }
                .menuStyle(.borderlessButton)
                .fixedSize()
            }
        }
    }

    private var closePreviewButton: some View {
        Button(action: { controller.showStudioPane = false }) {
            Image(systemName: "xmark")
                .foregroundColor(ApexTheme.textMuted)
        }
        .buttonStyle(.plain)
    }

    /// Compact clickable `v1 · v2 · v3` pill selector for instant A/B version comparison.
    @ViewBuilder
    private func versionPillSelector(active: ArtifactVersion) -> some View {
        let versions = controller.currentSession.artifacts
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 4) {
                ForEach(versions) { v in
                    let isSelected = v.id == active.id
                    Button(action: {
                        autoFixWatchTask?.cancel()
                        harnessStepTask?.cancel()
                        harnessStepTask = nil
                        controller.selectedArtifactId = v.id
                        runtimeErrors = []
                        controller.consoleEntries = []
                        harnessBannerText = v.harnessSummary
                        reloadToken = UUID()
                    }) {
                        Text("v\(v.version)")
                            .font(.system(size: 11, weight: .semibold, design: .monospaced))
                            .foregroundColor(isSelected ? ApexTheme.accentBright : ApexTheme.textSecondary)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3)
                            .background(
                                Capsule()
                                    .fill(isSelected ? ApexTheme.accentSoft : ApexTheme.surface2)
                                    .overlay(
                                        Capsule().stroke(
                                            isSelected ? ApexTheme.accent : ApexTheme.hairlineStrong,
                                            lineWidth: 1
                                        )
                                    )
                            )
                    }
                    .buttonStyle(.plain)
                    .help(v.harnessSummary ?? "v\(v.version) · \(v.kind.label) — \(v.title)")
                }
            }
        }
        .frame(maxWidth: 190)
    }

    /// Layer 4 Studio Harness Toolbar: Runtime Health Badge (`0 err` / `N err`), Auto-Fix toggle, and `⚡ Pulir / Reparar`.
    private func harnessToolbar(_ art: ArtifactVersion) -> some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 8) {
                harnessHealthLeading
                harnessBannerStatus
                Spacer(minLength: 4)
                harnessActionsTrailing(art)
            }
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    harnessHealthLeading
                    Spacer(minLength: 4)
                    harnessActionsTrailing(art)
                }
                if (harnessBannerText ?? controller.visualQABadge) != nil {
                    harnessBannerStatus
                }
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .background(ApexTheme.surface2.opacity(0.78))
    }

    @ViewBuilder
    private var harnessHealthLeading: some View {
        let errCount = runtimeErrors.count
        HStack(spacing: 8) {
            Button(action: { showConsole.toggle() }) {
                HStack(spacing: 5) {
                    Circle()
                        .fill(errCount == 0 ? ApexTheme.ok : ApexTheme.err)
                        .frame(width: 6.5, height: 6.5)
                    Text("\(errCount) err")
                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                        .foregroundColor(errCount == 0 ? ApexTheme.ok : ApexTheme.err)
                }
                .padding(.horizontal, 9)
                .padding(.vertical, 3.5)
                .background(
                    Capsule()
                        .fill(errCount == 0 ? ApexTheme.ok.opacity(0.11) : ApexTheme.err.opacity(0.14))
                        .overlay(
                            Capsule().stroke(
                                errCount == 0 ? ApexTheme.ok.opacity(0.38) : ApexTheme.err.opacity(0.45),
                                lineWidth: 1
                            )
                        )
                )
            }
            .buttonStyle(.plain)
            .fixedSize()
            .help(L("Estado de ejecución JS en vivo (clic para abrir consola)", "Live JS runtime status (click to toggle console)"))

            if controller.liveFPS > 0 && !showCode {
                Text("\(controller.liveFPS) FPS")
                    .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                    .foregroundColor(ApexTheme.textMuted)
                    .fixedSize()
            }

            if !reviewSteps.isEmpty {
                Button(action: { withAnimation(.easeInOut(duration: 0.16)) { showReviewTimeline.toggle() } }) {
                    HStack(spacing: 3) {
                        Text("\(reviewSteps.count) \(L("pasos", "steps"))")
                            .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                        Image(systemName: showReviewTimeline ? "chevron.up" : "chevron.down")
                            .font(.system(size: 8.5, weight: .bold))
                    }
                    .foregroundColor(ApexTheme.accentBright)
                    .padding(.horizontal, 7)
                    .padding(.vertical, 2.5)
                    .background(Capsule().fill(ApexTheme.accentSoft))
                }
                .buttonStyle(.plain)
                .fixedSize()
                .help(L("Ver timeline detallado de tools y verificaciones del Review Agent", "View detailed Review Agent tool calls and checks"))
            }
        }
    }

    @ViewBuilder
    private var harnessBannerStatus: some View {
        if let qaText = harnessBannerText ?? controller.visualQABadge {
            Text(qaText)
                .font(.system(size: 11))
                .foregroundColor(harnessBannerOK ? ApexTheme.textSecondary : ApexTheme.warn)
                .lineLimit(1)
                .truncationMode(.tail)
        }
    }

    private func harnessActionsTrailing(_ art: ArtifactVersion) -> some View {
        let errCount = runtimeErrors.count
        return HStack(spacing: 8) {
            Toggle("Auto-Fix", isOn: $controller.autoVisualQAEnabled)
                .toggleStyle(.checkbox)
                .font(.system(size: 11, weight: .medium))
                .foregroundColor(ApexTheme.textSecondary)
                .fixedSize()
                .help(L("Audita visualmente tras entrega y repara automáticamente errores JS de v1", "Visually audits after delivery and auto-fixes v1 JS runtime errors"))

            Button(action: {
                let targetMode = runtimeErrors.isEmpty ? "polish" : "auto_fix"
                startHarnessStep(for: art, mode: targetMode, isAuto: false)
            }) {
                HStack(spacing: 4) {
                    if isRunningHarness {
                        ProgressView().controlSize(.mini)
                    }
                    Text(
                        isRunningHarness
                            ? (harnessModeInFlight == "auto_fix" ? L("Reparando...", "Fixing...") : L("Puliendo...", "Polishing..."))
                            : L("⚡ Pulir / Reparar", "⚡ Polish / Fix")
                    )
                    .font(.system(size: 11.5, weight: .semibold))
                }
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.small)
            .tint(errCount > 0 ? ApexTheme.err : ApexTheme.accent)
            .disabled(isRunningHarness || controller.isGenerating)
            .fixedSize()
            .help(L("Ejecuta POST /v1/apex/review_session con Chromium + Vision Critic + 9 tools quirúrgicas", "Runs POST /v1/apex/review_session with Chromium + Vision Critic + 9 surgical tools"))
        }
    }

    private var reviewTimelineDrawer: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 4) {
                ForEach(Array(reviewSteps.enumerated()), id: \.offset) { _, step in
                    HStack(alignment: .top, spacing: 8) {
                        Text(String(format: "+%.1fs", step.ts))
                            .font(.system(size: 10, weight: .medium, design: .monospaced))
                            .foregroundColor(ApexTheme.textMuted)
                            .frame(width: 44, alignment: .trailing)
                        Text(step.label.isEmpty ? step.kind : step.label)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundColor(
                                (step.kind == "gate" || step.label.hasPrefix("⚠"))
                                    ? ApexTheme.warn
                                    : ((step.kind == "done" || step.kind == "patch") ? ApexTheme.ok : ApexTheme.textPrimary)
                            )
                            .textSelection(.enabled)
                        Spacer(minLength: 0)
                    }
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 6)
        }
        .frame(maxHeight: 120)
        .background(ApexTheme.surface1.opacity(0.95))
    }

    @ViewBuilder
    private func webPreviewBody(_ art: ArtifactVersion) -> some View {
        let sessionId = controller.currentSessionId
        let htmlDoc: String = art.kind == .svg
            ? "<!doctype html><html><body style='margin:0;background:#0b0d11;display:flex;align-items:center;justify-content:center;height:100vh'>\(art.code)</body></html>"
            : art.code

        VStack(spacing: 0) {
            GeometryReader { geo in
                let targetW: CGFloat = viewportMode == "mobile" ? 390 : (viewportMode == "tablet" ? 768 : geo.size.width)
                HStack {
                    Spacer(minLength: 0)
                    ApexWebView(
                        htmlContent: htmlDoc,
                        reloadToken: reloadToken,
                        runtimeErrors: $runtimeErrors,
                        onConsole: { entry in
                            guard controller.currentSessionId == sessionId,
                                  controller.activeArtifact?.id == art.id else { return }
                            controller.consoleEntries.append(entry)
                            if controller.consoleEntries.count > 100 {
                                controller.consoleEntries.removeFirst()
                            }
                            if entry.level == "error" { showConsole = true }
                        },
                        onFPS: { fps in
                            guard controller.currentSessionId == sessionId,
                                  controller.activeArtifact?.id == art.id else { return }
                            controller.liveFPS = fps
                        },
                        onDidFinishLoad: {
                            guard controller.currentSessionId == sessionId,
                                  controller.activeArtifact?.id == art.id else { return }
                            scheduleAutoFixCheckIfInitialV1(art, sessionId: sessionId)
                        },
                        onRegisterSnapshot: { handler in
                            guard controller.currentSessionId == sessionId,
                                  controller.activeArtifact?.id == art.id else { return }
                            controller.captureWebSnapshot = handler
                        }
                    )
                    .id(art.id)
                    .frame(width: min(targetW, geo.size.width), height: geo.size.height)
                    .clipShape(RoundedRectangle(cornerRadius: viewportMode == "desktop" ? 0 : 12))
                    Spacer(minLength: 0)
                }
            }

            if showConsole {
                Divider().background(ApexTheme.hairline)
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text(L("Consola y puente de errores (\(runtimeErrors.count) err · \(controller.consoleEntries.count) eventos)", "Console & Error Bridge (\(runtimeErrors.count) err · \(controller.consoleEntries.count) events)"))
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundColor(ApexTheme.textSecondary)
                        Spacer()
                        Button(L("Limpiar", "Clear")) {
                            runtimeErrors = []
                            controller.consoleEntries = []
                        }
                        .font(.system(size: 11))
                        .buttonStyle(.plain)
                        .foregroundColor(ApexTheme.accent)
                    }
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 3) {
                            ForEach(controller.consoleEntries) { e in
                                HStack(alignment: .top, spacing: 6) {
                                    Text(e.level == "error" ? "RUNTIME" : e.level.uppercased())
                                        .font(.system(size: 10, weight: .bold, design: .monospaced))
                                        .foregroundColor(e.level == "error" ? ApexTheme.err : (e.level == "warn" ? ApexTheme.warn : ApexTheme.accent))
                                    Text(e.message)
                                        .font(.system(size: 11, design: .monospaced))
                                        .foregroundColor(ApexTheme.textPrimary)
                                        .textSelection(.enabled)
                                }
                            }
                        }
                    }
                    .frame(height: 110)
                }
                .padding(10)
                .background(ApexTheme.surface1)
            }
        }
    }

    /// Watches the first 1.2s after initial load of `v1` (un-reviewed artifact); triggers ONE unified
    /// `/v1/apex/review_session` pass (`auto_fix` ONLY when Auto-Fix is checked and JS errors occurred,
    /// or `auto_verify` when Auto-Visual-QA is enabled and 0 JS errors occurred).
    private func scheduleAutoFixCheckIfInitialV1(_ art: ArtifactVersion, sessionId: UUID) {
        autoFixWatchTask?.cancel()
        guard controller.autoVisualQAEnabled,
              art.isWebPreviewable,
              art.version == 1 || art.harnessAction == nil,
              !autoFixedArtifactIds.contains(art.id) else { return }

        let targetId = art.id
        autoFixWatchTask = Task { @MainActor in
            try? await Task.sleep(nanoseconds: 1_200_000_000)
            guard !Task.isCancelled else { return }
            guard controller.currentSessionId == sessionId,
                  controller.activeArtifact?.id == targetId,
                  controller.autoVisualQAEnabled,
                  !isRunningHarness,
                  !controller.isGenerating,
                  !autoFixedArtifactIds.contains(targetId) else { return }
            let targetMode = runtimeErrors.isEmpty ? "auto_verify" : "auto_fix"
            autoFixedArtifactIds.insert(targetId)
            startHarnessStep(for: art, mode: targetMode, isAuto: true)
        }
    }

    private func startHarnessStep(for art: ArtifactVersion, mode: String, isAuto: Bool) {
        harnessStepTask?.cancel()
        harnessStepTask = Task { @MainActor in
            await runHarnessStep(for: art, mode: mode, isAuto: isAuto)
        }
    }

    @MainActor
    private func runHarnessStep(for art: ArtifactVersion, mode: String, isAuto: Bool) async {
        guard !isRunningHarness else { return }
        let sessionId = controller.currentSessionId
        isRunningHarness = true
        harnessModeInFlight = mode
        harnessBannerOK = true
        let statusMsg: String
        if mode == "auto_verify" {
            statusMsg = L("Verificando v\(art.version) en Chromium + Vision Critic...", "Verifying v\(art.version) in Chromium + Vision Critic...")
        } else if mode == "auto_fix" {
            statusMsg = isAuto
                ? L("Auto-Fix (\(runtimeErrors.count) err) · depurando con tools...", "Auto-Fix (\(runtimeErrors.count) err) · debugging with tools...")
                : L("Depurando errores de ejecución con tools...", "Debugging runtime errors with tools...")
        } else {
            statusMsg = L("Inspeccionando y puliendo con tools + Vision Critic...", "Inspecting and polishing with tools + Vision Critic...")
        }
        harnessBannerText = statusMsg
        reviewSteps = []
        controller.isHarnessRunning = true
        controller.harnessStatusText = statusMsg

        defer {
            isRunningHarness = false
            controller.isHarnessRunning = false
            controller.harnessStatusText = nil
        }

        let reqBody = StudioReviewSessionRequest(
            code: art.code,
            prompt: art.sourcePrompt.isEmpty ? art.title : art.sourcePrompt,
            instruction: "",
            mode: mode,
            client_errors: Array(runtimeErrors.prefix(25)),
            profile: art.kind == .svg ? "svg" : "auto",
            csp_mode: "studio_strict",
            stream: true
        )

        guard let url = URL(string: "http://127.0.0.1:\(controller.proxyPort)/v1/apex/review_session") else { return }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.timeoutInterval = 300
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("text/event-stream", forHTTPHeaderField: "Accept")

        do {
            req.httpBody = try JSONEncoder().encode(reqBody)
            let (bytes, httpResp) = try await URLSession.shared.bytes(for: req)
            if let http = httpResp as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
                harnessBannerOK = false
                harnessBannerText = "Review Agent HTTP \(http.statusCode)"
                return
            }

            var finalResult: StudioReviewSessionResponse? = nil
            var streamErr: String? = nil

            for try await rawLine in bytes.lines {
                if Task.isCancelled { break }
                let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
                guard line.hasPrefix("data:") else { continue }
                let raw = String(line.dropFirst(5)).trimmingCharacters(in: .whitespaces)
                if raw.isEmpty || raw == "[DONE]" { break }
                guard let data = raw.data(using: .utf8),
                      let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { continue }
                let evType = (obj["event"] as? String) ?? (obj["type"] as? String) ?? ""
                if evType == "step",
                   let ev = (obj["step"] as? [String: Any]) ?? (obj["event"] as? [String: Any]),
                   let lbl = ev["label"] as? String, !lbl.isEmpty {
                    let stepEv = StudioReviewStepEvent(
                        ts: (ev["ts"] as? Double) ?? 0,
                        kind: (ev["kind"] as? String) ?? "step",
                        label: lbl
                    )
                    reviewSteps.append(stepEv)
                    harnessBannerText = lbl
                    controller.harnessStatusText = lbl
                } else if evType == "result", let resObj = obj["result"],
                          let resData = try? JSONSerialization.data(withJSONObject: resObj),
                          let decoded = try? JSONDecoder().decode(StudioReviewSessionResponse.self, from: resData) {
                    finalResult = decoded
                } else if evType == "error", let msg = obj["error"] as? String {
                    streamErr = msg
                }
            }

            guard !Task.isCancelled,
                  controller.currentSessionId == sessionId,
                  controller.activeArtifact?.id == art.id else { return }

            if let streamErr {
                harnessBannerOK = false
                harnessBannerText = L("Error en Review Agent: \(streamErr.prefix(90))", "Review Agent error: \(streamErr.prefix(90))")
                return
            }
            guard let decoded = finalResult else {
                harnessBannerOK = false
                harnessBannerText = L("Review Agent finalizó sin resultado", "Review Agent finished without a result")
                return
            }

            let scoreTag = decoded.score.map { " (\($0)/10)" } ?? ""
            let summary = (decoded.summary ?? decoded.action ?? L("Verificación completada", "Verification complete")) + (decoded.summary?.contains("/10") == true ? "" : scoreTag)

            // Anti-destruction guard before promoting
            let safeSize = (art.code.count < 4000) || ((decoded.code?.count ?? 0) >= art.code.count / 2)
            if decoded.changed, let updatedCode = decoded.code, !updatedCode.isEmpty, safeSize,
               let sIdx = controller.sessions.firstIndex(where: { $0.id == sessionId }) {
                let nextVer = controller.sessions[sIdx].artifacts.count + 1
                if let wsPath = art.workspacePath {
                    try? updatedCode.write(to: URL(fileURLWithPath: wsPath), atomically: true, encoding: .utf8)
                }
                let promoted = ArtifactVersion(
                    version: nextVer,
                    title: art.title,
                    kind: art.kind,
                    code: updatedCode,
                    sourcePrompt: art.sourcePrompt,
                    harnessAction: decoded.action ?? mode,
                    harnessSummary: summary,
                    workspacePath: art.workspacePath
                )
                autoFixedArtifactIds.insert(promoted.id)
                controller.sessions[sIdx].artifacts.append(promoted)
                if let mIdx = controller.sessions[sIdx].messages.lastIndex(where: { $0.artifactId == art.id }) {
                    controller.sessions[sIdx].messages[mIdx].artifactId = promoted.id
                }
                controller.sessions[sIdx].updatedAt = Date()
                controller.saveSession(controller.sessions[sIdx])

                if controller.currentSessionId == sessionId {
                    runtimeErrors = []
                    controller.consoleEntries = []
                    controller.selectedArtifactId = promoted.id
                    reloadToken = UUID()
                }
                harnessBannerOK = decoded.ok
                harnessBannerText = "v\(promoted.version): \(summary)"
                controller.visualQABadge = decoded.score.map { "✓ Visual \($0)/10" }
                controller.showToast(L("Promovido a v\(promoted.version) (\(decoded.edits_applied ?? 1) parches)", "Promoted to v\(promoted.version) (\(decoded.edits_applied ?? 1) patches)"))
            } else {
                harnessBannerOK = decoded.ok
                harnessBannerText = summary
                if let sc = decoded.score {
                    controller.visualQABadge = decoded.ok ? "✓ Visual \(sc)/10" : "Visual \(sc)/10"
                }
            }
        } catch {
            if !Task.isCancelled && controller.currentSessionId == sessionId && controller.activeArtifact?.id == art.id {
                harnessBannerOK = false
                harnessBannerText = L("Error en Studio Review Agent: \(error.localizedDescription)", "Studio Review Agent error: \(error.localizedDescription)")
            }
        }
    }

    private func codeAndSandboxBody(_ art: ArtifactVersion) -> some View {
        VStack(spacing: 0) {
            ScrollView([.vertical, .horizontal]) {
                Text(art.code)
                    .font(.system(size: 12, design: .monospaced))
                    .foregroundColor(ApexTheme.textPrimary)
                    .textSelection(.enabled)
                    .padding(14)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            if let res = controller.sandboxResult {
                Divider().background(ApexTheme.hairline)
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        StatusPill(
                            text: res.ok
                                ? L("Ejecución correcta (\(String(format: "%.2fs", res.seconds)))", "Run succeeded (\(String(format: "%.2fs", res.seconds)))")
                                : L("Error de ejecución (rc=\(res.returncode))", "Execution error (rc=\(res.returncode))"),
                            dotColor: res.ok ? ApexTheme.ok : ApexTheme.err
                        )
                        Spacer()
                    }
                    ScrollView([.vertical, .horizontal]) {
                        VStack(alignment: .leading, spacing: 6) {
                            if !res.stdout.isEmpty {
                                Text(res.stdout)
                                    .font(.system(size: 11.5, design: .monospaced))
                                    .foregroundColor(ApexTheme.textPrimary)
                                    .textSelection(.enabled)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                            }
                            if !res.stderr.isEmpty {
                                Text(res.stderr)
                                    .font(.system(size: 11.5, design: .monospaced))
                                    .foregroundColor(ApexTheme.err)
                                    .textSelection(.enabled)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                            }
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .frame(maxHeight: 180)
                }
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(ApexTheme.surface1)
            }
        }
    }
}

private struct EmptyStudioPlaceholderWithSensor: View {
    @ObservedObject var controller: StackController
    @ObservedObject var telemetry: ApexTelemetryFeed
    @ObservedObject private var l10n = AppLocalization.shared
    let bus: BlandibluInteractionBus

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
                VStack(spacing: 12) {
                    ApexLogoMark(size: 40)
                    Text(L("Panel de Vista Previa", "Live Preview Pane"))
                        .font(.system(size: 15, weight: .semibold))
                        .foregroundColor(ApexTheme.textPrimary)
                    Text(L(
                        "Cuando generes un juego, una aplicación HTML, un gráfico SVG o código Python/JS, se abrirá aquí listo para jugar o ejecutar.",
                        "When you generate a game, HTML app, SVG graphic, or Python/JS code, it will open here ready to play or run."
                    ))
                        .font(.system(size: 12.5))
                        .foregroundColor(ApexTheme.textSecondary)
                        .multilineTextAlignment(.center)
                        .frame(maxWidth: 320)
                }
                .transition(.opacity)
            }
            StudioEmptySpaceSensor(slot: .previewEmpty, bus: bus)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .animation(.easeInOut(duration: 0.22), value: isBusy)
    }
}


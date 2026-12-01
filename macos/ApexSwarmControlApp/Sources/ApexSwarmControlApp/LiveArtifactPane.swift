import AppKit
import SwiftUI
import WebKit

// MARK: - WKWebView with Live JS Console, Runtime Error Capture (apexErrorBridge) & FPS Bridge

struct ApexWebView: NSViewRepresentable {
    let htmlContent: String
    let reloadToken: UUID
    @Binding var runtimeErrors: [String]
    let onConsole: (ConsoleEntry) -> Void
    let onFPS: (Int) -> Void
    let onDidFinishLoad: () -> Void
    let onRegisterSnapshot: (@escaping (@escaping (String?) -> Void) -> Void) -> Void
    let onRegisterPNGSnapshot: (@escaping (@escaping (String?) -> Void) -> Void) -> Void
    let onRegisterInteractProbe: (@escaping (@escaping ([String: Any]) -> Void) -> Void) -> Void

    func makeCoordinator() -> Coordinator {
        Coordinator(
            onRuntimeError: { errMsg in
                let trimmed = errMsg.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmed.isEmpty else { return }
                if !runtimeErrors.contains(trimmed) && runtimeErrors.count < 40 {
                    runtimeErrors.append(trimmed)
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
        registerSnapshotClosure(for: webView)
        registerPNGSnapshotClosure(for: webView)
        registerInteractProbeClosure(for: webView)
        return webView
    }

    func updateNSView(_ webView: WKWebView, context: Context) {
        registerSnapshotClosure(for: webView)
        registerPNGSnapshotClosure(for: webView)
        registerInteractProbeClosure(for: webView)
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
            "default-src 'none'", "connect-src 'none'", "script-src 'unsafe-inline' blob:",
            "style-src 'unsafe-inline'", "img-src data: blob:", "media-src data: blob:", "font-src data:",
            "worker-src blob:", "frame-src 'none'", "object-src 'none'", "base-uri 'none'", "form-action 'none'",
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

    private func registerInteractProbeClosure(for webView: WKWebView) {
        onRegisterInteractProbe { [weak webView] completion in
            DispatchQueue.main.async {
                guard let wv = webView else {
                    completion([:])
                    return
                }
                let startJS = """
                (function(){
                  function isVis(el){
                    if(!el) return false;
                    const st = getComputedStyle(el);
                    if(st.display==='none' || st.visibility==='hidden' || parseFloat(st.opacity||'1')<0.05) return false;
                    const r = el.getBoundingClientRect();
                    return r.width > 4 && r.height > 4;
                  }
                  const before = window.__apexCanvasSignature();
                  const btns = Array.from(document.querySelectorAll('button, [role="button"], a.btn, input[type="button"]')).filter(b => isVis(b) && !b.closest('.hud-root, .hud-zone-controls, .hud-actions, [data-ctrl-id]'));
                  const startRe = /\\b(jugar|play|start|comenzar|iniciar|empezar|begin|new game|nueva partida|go)\\b/i;
                  let btn = btns.find(b => startRe.test((b.innerText||b.value||'').trim()) && b.closest('.overlay, #overlay, [class*="overlay"]:not(#overlayCanvas):not(#fxOverlayCanvas), [id*="overlay"], [class*="modal"], [class*="start"], [role="dialog"]'));
                  let overlay = btn ? btn.closest('.overlay, #overlay, [class*="overlay"]:not(#overlayCanvas):not(#fxOverlayCanvas), [id*="overlay"], [class*="modal"], [class*="start"], [role="dialog"]') : null;
                  if(!btn){
                    overlay = document.querySelector('.overlay, #overlay, [class*="overlay"]:not(#overlayCanvas):not(#fxOverlayCanvas), [id*="overlay"]');
                    if(overlay && isVis(overlay)) btn = Array.from(overlay.querySelectorAll('button')).find(isVis);
                    else overlay = null;
                  }
                  window.__apexProbeBtn = btn || null;
                  window.__apexProbeOverlay = overlay || null;
                  window.__apexProbeBefore = before;
                  let clicked = false;
                  if(btn){ try{ btn.click(); clicked = true; }catch(e){} }
                  try{
                    window.dispatchEvent(new KeyboardEvent('keydown', {key:'Enter', code:'Enter', bubbles:true}));
                    window.dispatchEvent(new KeyboardEvent('keydown', {key:'ArrowRight', code:'ArrowRight', bubbles:true}));
                  }catch(e){}
                  return { hasCanvas: before.has, clickedStart: clicked, startText: btn ? (btn.innerText||'').trim().slice(0,40) : '' };
                })();
                """
                wv.evaluateJavaScript(startJS) { res1, _ in
                    let d1 = res1 as? [String: Any] ?? [:]
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.65) {
                        let checkJS = """
                        (function(){
                          function isVis(el){
                            if(!el) return false;
                            const st = getComputedStyle(el);
                            if(st.display==='none' || st.visibility==='hidden' || parseFloat(st.opacity||'1')<0.05) return false;
                            const r = el.getBoundingClientRect();
                            return r.width > 4 && r.height > 4;
                          }
                          const after = window.__apexCanvasSignature();
                          const before = window.__apexProbeBefore || {};
                          const ov = window.__apexProbeOverlay;
                          const ovStill = ov ? isVis(ov) : false;
                          const result = {
                            hasCanvas: after.has,
                            canvasBlank: after.blank,
                            overlayStillVisible: ovStill,
                          };
                          if (typeof before.hash === 'number' && typeof after.hash === 'number') {
                            result.canvasChanged = before.hash !== after.hash;
                          }
                          return result;
                        })();
                        """
                        wv.evaluateJavaScript(checkJS) { res2, _ in
                            var merged = d1
                            if let d2 = res2 as? [String: Any] {
                                for (k, v) in d2 { merged[k] = v }
                            }
                            completion(merged)
                        }
                    }
                }
            }
        }
    }

    private func registerSnapshotClosure(for webView: WKWebView) {
        onRegisterSnapshot { [weak webView] completion in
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
    }

    private func registerPNGSnapshotClosure(for webView: WKWebView) {
        onRegisterPNGSnapshot { [weak webView] completion in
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
          function reportError(kind, msg, line) {
            try {
              var full = String(msg || 'Runtime error').slice(0, 1200);
              if (line && line > 0) full += ' (line ' + line + ')';
              window.webkit.messageHandlers.apexErrorBridge.postMessage({
                kind: kind,
                message: full,
                line: line || 0
              });
            } catch (e) {}
          }
          var prevOnError = window.onerror;
          window.onerror = function(message, source, lineno, colno, error) {
            var txt = (error && error.stack) ? String(error.stack) : ((error && error.message) ? error.message : String(message || 'Uncaught error'));
            reportError('onerror', txt, lineno || 0);
            if (typeof prevOnError === 'function') {
              return prevOnError.apply(this, arguments);
            }
            return false;
          };
          window.addEventListener('error', function(ev) {
            var txt = (ev && ev.error && ev.error.stack) ? String(ev.error.stack) : ((ev && (ev.message || (ev.error && ev.error.message))) || 'Runtime error');
            reportError('error', txt, (ev && ev.lineno) || 0);
          });
          window.addEventListener('unhandledrejection', function(ev) {
            var r = ev ? ev.reason : '';
            var txt = (r && r.stack) ? String(r.stack) : ((r && r.message) ? r.message : String(r || 'Unhandled promise rejection'));
            reportError('unhandledrejection', 'UnhandledRejection: ' + txt, 0);
          });
          document.addEventListener('securitypolicyviolation', function(ev) {
            var txt = 'CSP blocked ' + (ev.violatedDirective || 'directive') + ': ' + (ev.blockedURI || 'inline');
            reportError('csp', txt, ev.lineNumber || 0);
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
            reportError('console.error', parts.join(' '), 0);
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
          ['log','warn','error'].forEach(function(lv){
            const orig = console[lv];
            console[lv] = function(){
              const txt = Array.from(arguments).map(a => {
                try { return typeof a === 'object' ? JSON.stringify(a) : String(a); } catch(e) { return String(a); }
              }).join(' ');
              post(lv, txt, 0);
              if (orig) orig.apply(console, arguments);
            };
          });
          window.addEventListener('error', function(ev){ post('error', ev.message || 'Runtime error', ev.lineno || 0); });
          window.addEventListener('unhandledrejection', function(ev){ post('error', 'Unhandled promise: ' + (ev.reason && ev.reason.message ? ev.reason.message : String(ev.reason)), 0); });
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
        let onRuntimeError: (String) -> Void
        let onConsole: (ConsoleEntry) -> Void
        let onFPS: (Int) -> Void
        let onDidFinishLoad: () -> Void
        var lastToken: UUID = UUID()
        var lastHTML: String = ""
        var nextPreviewURL: URL?
        var isActive = true

        init(
            onRuntimeError: @escaping (String) -> Void,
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
                if let dict = message.body as? [String: Any] {
                    text = String((dict["message"] as? String ?? "").prefix(1200))
                } else if let str = message.body as? String {
                    text = String(str.prefix(1200))
                } else {
                    text = ""
                }
                if !text.isEmpty {
                    DispatchQueue.main.async { [weak self] in
                        if self?.isActive == true { self?.onRuntimeError(text) }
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
    @AppStorage("apex_studio_auto_fix") private var autoFixHarnessEnabled: Bool = true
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
    @State private var capturePNGSnapshotHandler: ((@escaping (String?) -> Void) -> Void)? = nil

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
                if art.isWebPreviewable && !showCode {
                    webPreviewBody(art)
                } else {
                    codeAndSandboxBody(art)
                }
            } else {
                emptyStudioPlaceholder
            }
        }
        .background(ApexTheme.surface0)
        .onChange(of: controller.selectedArtifactId) { _, _ in
            autoFixWatchTask?.cancel()
            runtimeErrors = []
            harnessBannerText = controller.activeArtifact?.harnessSummary
            harnessBannerOK = true
        }
        .onDisappear {
            autoFixWatchTask?.cancel()
        }
    }

    private var headerBar: some View {
        HStack(spacing: 8) {
            Image(systemName: "play.rectangle.fill")
                .foregroundColor(ApexTheme.accent)
            Text("Vista Previa")
                .font(.system(size: 13, weight: .semibold))
                .foregroundColor(ApexTheme.textPrimary)

            if let art = controller.activeArtifact {
                versionPillSelector(active: art)

                Spacer(minLength: 4)

                if art.isWebPreviewable {
                    Picker("", selection: $viewportMode) {
                        Image(systemName: "desktopcomputer").tag("desktop")
                        Image(systemName: "ipad").tag("tablet")
                        Image(systemName: "iphone").tag("mobile")
                    }
                    .pickerStyle(.segmented)
                    .frame(width: 92)

                    Button(action: {
                        runtimeErrors = []
                        controller.consoleEntries = []
                        reloadToken = UUID()
                    }) {
                        Image(systemName: "arrow.clockwise")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .help("Recargar vista previa")
                }

                if art.isSandboxRunnable {
                    Button(action: { controller.runActiveArtifactInSandbox() }) {
                        HStack(spacing: 4) {
                            Image(systemName: "play.fill")
                            Text(controller.isRunningSandbox ? "Ejecutando..." : "Ejecutar")
                        }
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(ApexTheme.accent)
                    .disabled(controller.isRunningSandbox)
                }

                Button(showCode ? "Vista Previa" : "Código") {
                    showCode.toggle()
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(!art.isWebPreviewable)

                Menu {
                    if art.isWebPreviewable {
                        Button("Revisión visual (Splash)") { controller.visualReviewActiveArtifact() }
                        Divider()
                    }
                    Button("Guardar archivo") { controller.saveActiveArtifactToWorkspace() }
                    Button("Abrir en Navegador") { controller.openActiveArtifactInBrowser() }
                    Button("Copiar Código") {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(art.code, forType: .string)
                        controller.showToast("Código copiado")
                    }
                } label: {
                    Image(systemName: "square.and.arrow.up")
                }
                .menuStyle(.borderlessButton)
                .fixedSize()
            } else {
                Spacer()
            }

            Button(action: { controller.showStudioPane = false }) {
                Image(systemName: "xmark")
                    .foregroundColor(ApexTheme.textMuted)
            }
            .buttonStyle(.plain)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(ApexTheme.surface1)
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
        let errCount = runtimeErrors.count
        return HStack(spacing: 8) {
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
            .help("Estado de ejecución JS en vivo (clic para abrir consola)")

            if controller.liveFPS > 0 && !showCode {
                Text("\(controller.liveFPS) FPS")
                    .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                    .foregroundColor(ApexTheme.textMuted)
            }

            if let qaText = harnessBannerText ?? controller.visualQABadge {
                Text(qaText)
                    .font(.system(size: 11))
                    .foregroundColor(harnessBannerOK ? ApexTheme.textSecondary : ApexTheme.warn)
                    .lineLimit(1)
                    .truncationMode(.tail)
            }

            if !reviewSteps.isEmpty {
                Button(action: { withAnimation(.easeInOut(duration: 0.16)) { showReviewTimeline.toggle() } }) {
                    HStack(spacing: 3) {
                        Text("\(reviewSteps.count) pasos")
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
                .help("Ver timeline detallado de tools y verificaciones del Review Agent")
            }

            Spacer(minLength: 4)

            Toggle("Auto-Fix", isOn: $autoFixHarnessEnabled)
                .toggleStyle(.checkbox)
                .font(.system(size: 11, weight: .medium))
                .foregroundColor(ApexTheme.textSecondary)
                .help("Si v1 reporta errores JS o defectos visuales, verifica/repara automáticamente y promueve a v2")

            Button(action: {
                let targetMode = runtimeErrors.isEmpty ? "polish" : "auto_fix"
                Task { await runHarnessStep(for: art, mode: targetMode, isAuto: false) }
            }) {
                HStack(spacing: 4) {
                    if isRunningHarness {
                        ProgressView().controlSize(.mini)
                    }
                    Text(
                        isRunningHarness
                            ? (harnessModeInFlight == "auto_fix" ? "Reparando..." : "Puliendo...")
                            : "⚡ Pulir / Reparar"
                    )
                    .font(.system(size: 11.5, weight: .semibold))
                }
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.small)
            .tint(errCount > 0 ? ApexTheme.err : ApexTheme.accent)
            .disabled(isRunningHarness || controller.isGenerating)
            .help("Ejecuta POST /v1/apex/review_session con Chromium + Vision Critic + 9 tools quirúrgicas")
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .background(ApexTheme.surface2.opacity(0.78))
    }

    private var reviewTimelineDrawer: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 4) {
                ForEach(Array(reviewSteps.enumerated()), id: \.offset) { _, step in
                    HStack(alignment: .top, spacing: 8) {
                        Text(String(format: "+%.1fs", step.ts ?? 0))
                            .font(.system(size: 10, weight: .medium, design: .monospaced))
                            .foregroundColor(ApexTheme.textMuted)
                            .frame(width: 44, alignment: .trailing)
                        Text(step.label ?? step.kind ?? "")
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundColor(
                                (step.kind == "gate" || (step.label ?? "").hasPrefix("⚠"))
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
                        },
                        onRegisterPNGSnapshot: { handler in
                            guard controller.currentSessionId == sessionId,
                                  controller.activeArtifact?.id == art.id else { return }
                            capturePNGSnapshotHandler = handler
                        },
                        onRegisterInteractProbe: { handler in
                            guard controller.currentSessionId == sessionId,
                                  controller.activeArtifact?.id == art.id else { return }
                            controller.runWebInteractProbe = handler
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
                        Text("Consola y puente de errores (\(runtimeErrors.count) err · \(controller.consoleEntries.count) logs)")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundColor(ApexTheme.textSecondary)
                        Spacer()
                        Button("Limpiar") {
                            runtimeErrors = []
                            controller.consoleEntries = []
                        }
                        .font(.system(size: 11))
                        .buttonStyle(.plain)
                        .foregroundColor(ApexTheme.accent)
                    }
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 3) {
                            ForEach(Array(runtimeErrors.enumerated()), id: \.offset) { _, errText in
                                HStack(alignment: .top, spacing: 6) {
                                    Text("RUNTIME")
                                        .font(.system(size: 10, weight: .bold, design: .monospaced))
                                        .foregroundColor(ApexTheme.err)
                                    Text(errText)
                                        .font(.system(size: 11, design: .monospaced))
                                        .foregroundColor(ApexTheme.textPrimary)
                                        .textSelection(.enabled)
                                }
                            }
                            ForEach(controller.consoleEntries) { e in
                                HStack(alignment: .top, spacing: 6) {
                                    Text(e.level.uppercased())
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

    /// Unified post-delivery Review Harness watch: runs 1 live BrowserLab + Vision Critic verification
    /// (`auto_fix` if WKWebView reported JS errors, else `auto_verify` with 0 Fixer tokens when healthy).
    private func scheduleAutoFixCheckIfInitialV1(_ art: ArtifactVersion, sessionId: UUID) {
        autoFixWatchTask?.cancel()
        guard autoFixHarnessEnabled,
              art.kind == .html || art.kind == .svg,
              art.version == 1 || art.harnessAction == nil,
              !autoFixedArtifactIds.contains(art.id) else { return }

        let targetId = art.id
        autoFixWatchTask = Task { @MainActor in
            try? await Task.sleep(nanoseconds: 1_500_000_000)
            guard !Task.isCancelled else { return }
            guard autoFixHarnessEnabled,
                  controller.currentSessionId == sessionId,
                  controller.activeArtifact?.id == targetId,
                  !isRunningHarness,
                  !autoFixedArtifactIds.contains(targetId) else { return }
            autoFixedArtifactIds.insert(targetId)
            let chosenMode = runtimeErrors.isEmpty ? "auto_verify" : "auto_fix"
            await runHarnessStep(for: art, mode: chosenMode, isAuto: true)
        }
    }

    @MainActor
    private func captureOptionalPNGBase64() async -> String? {
        guard let handler = capturePNGSnapshotHandler else { return nil }
        return await withCheckedContinuation { continuation in
            var resumed = false
            let lock = NSLock()
            func finish(_ val: String?) {
                lock.lock()
                defer { lock.unlock() }
                guard !resumed else { return }
                resumed = true
                continuation.resume(returning: val)
            }
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.65) {
                finish(nil)
            }
            handler { b64 in
                finish(b64)
            }
        }
    }

    @MainActor
    private func runHarnessStep(for art: ArtifactVersion, mode: String, isAuto: Bool) async {
        guard !isRunningHarness else { return }
        let sessionId = controller.currentSessionId
        isRunningHarness = true
        harnessModeInFlight = mode
        harnessBannerOK = true
        harnessBannerText = isAuto
            ? (runtimeErrors.isEmpty
                ? "Verificando v\(art.version) en BrowserLab + Vision Critic..."
                : "Auto-Fix detectó \(runtimeErrors.count) err · reparando v\(art.version)...")
            : (mode == "auto_fix" ? "Reparando errores con Review Agent..." : "Ejecutando pulido visual y playtest...")
        reviewSteps = []

        defer {
            isRunningHarness = false
        }

        let normMode = (mode == "auto_polish") ? "polish" : mode
        let reqBody = StudioReviewSessionRequest(
            code: art.code,
            prompt: art.sourcePrompt.isEmpty ? art.title : art.sourcePrompt,
            instruction: "",
            client_errors: Array(runtimeErrors.prefix(25)),
            mode: normMode,
            profile: art.kind == .svg ? "svg" : "auto",
            csp_mode: "studio_strict",
            stream: true
        )

        guard let url = URL(string: "http://127.0.0.1:\(controller.proxyPort)/v1/apex/review_session") else { return }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.timeoutInterval = 240
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("text/event-stream", forHTTPHeaderField: "Accept")

        do {
            req.httpBody = try JSONEncoder().encode(reqBody)
            let (bytes, httpResp) = try await URLSession.shared.bytes(for: req)
            if let http = httpResp as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
                harnessBannerOK = false
                harnessBannerText = "Review Harness HTTP \(http.statusCode)"
                return
            }

            var finalResult: StudioReviewSessionResponse? = nil
            for try await rawLine in bytes.lines {
                let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
                guard line.hasPrefix("data:") else { continue }
                let payload = String(line.dropFirst(5)).trimmingCharacters(in: .whitespaces)
                if payload.isEmpty || payload == "[DONE]" { break }
                guard let lineData = payload.data(using: .utf8),
                      let obj = try? JSONSerialization.jsonObject(with: lineData) as? [String: Any] else { continue }
                let evType = (obj["event"] as? String) ?? (obj["type"] as? String) ?? ""
                if evType == "step",
                   let step = (obj["step"] as? [String: Any]) ?? (obj["event"] as? [String: Any]),
                   let lbl = step["label"] as? String, !lbl.isEmpty {
                    reviewSteps.append(StudioReviewStepEvent(ts: step["ts"] as? Double, kind: step["kind"] as? String, label: lbl))
                    harnessBannerText = lbl
                } else if evType == "result", let resObj = obj["result"],
                          let resData = try? JSONSerialization.data(withJSONObject: resObj),
                          let decoded = try? JSONDecoder().decode(StudioReviewSessionResponse.self, from: resData) {
                    finalResult = decoded
                }
            }

            guard let decoded = finalResult else {
                harnessBannerOK = false
                harnessBannerText = "Sesión de revisión finalizó sin resultado."
                return
            }
            let summary = decoded.summary ?? decoded.action ?? "Revisión completada"

            if decoded.changed, let updatedCode = decoded.code, !updatedCode.isEmpty,
               let sIdx = controller.sessions.firstIndex(where: { $0.id == sessionId }) {
                // Anti-destruction guard: never replace a valid large HTML artifact with a drastically truncated stub
                if art.kind == .html && art.code.count > 4000 && updatedCode.count < Int(Double(art.code.count) * 0.55) {
                    harnessBannerOK = false
                    harnessBannerText = "Bloqueado parche truncado (\(updatedCode.count) vs \(art.code.count) chars)"
                    return
                }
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
                    harnessAction: decoded.action ?? normMode,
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
                controller.showToast("Promovido a v\(promoted.version)")
            } else {
                harnessBannerOK = decoded.ok
                harnessBannerText = summary
            }
        } catch {
            harnessBannerOK = false
            harnessBannerText = "Error en Studio Review Harness: \(error.localizedDescription)"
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
                            text: res.ok ? "Ejecución correcta (\(String(format: "%.2fs", res.seconds)))" : "Error de ejecución (rc=\(res.returncode))",
                            dotColor: res.ok ? ApexTheme.ok : ApexTheme.err
                        )
                        Spacer()
                    }
                    if !res.stdout.isEmpty {
                        Text(res.stdout)
                            .font(.system(size: 11.5, design: .monospaced))
                            .foregroundColor(ApexTheme.textPrimary)
                            .textSelection(.enabled)
                    }
                    if !res.stderr.isEmpty {
                        Text(res.stderr)
                            .font(.system(size: 11.5, design: .monospaced))
                            .foregroundColor(ApexTheme.err)
                            .textSelection(.enabled)
                    }
                }
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(ApexTheme.surface1)
            }
        }
    }

    private var emptyStudioPlaceholder: some View {
        VStack(spacing: 12) {
            ApexLogoMark(size: 40)
            Text("Panel de Vista Previa")
                .font(.system(size: 15, weight: .semibold))
                .foregroundColor(ApexTheme.textPrimary)
            Text("Cuando generes un juego, una aplicación HTML, un gráfico SVG o código Python/JS, se abrirá aquí listo para jugar o ejecutar.")
                .font(.system(size: 12.5))
                .foregroundColor(ApexTheme.textSecondary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 320)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

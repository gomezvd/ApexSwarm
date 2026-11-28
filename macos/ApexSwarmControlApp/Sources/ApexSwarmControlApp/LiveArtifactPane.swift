import AppKit
import SwiftUI
import WebKit

// MARK: - WKWebView with Live JS Console, Runtime Error Capture & FPS Bridge

struct ApexWebView: NSViewRepresentable {
    let htmlContent: String
    let reloadToken: UUID
    let onConsole: (ConsoleEntry) -> Void
    let onFPS: (Int) -> Void
    let onRegisterSnapshot: (@escaping (@escaping (String?) -> Void) -> Void) -> Void
    let onRegisterInteractProbe: (@escaping (@escaping ([String: Any]) -> Void) -> Void) -> Void

    func makeCoordinator() -> Coordinator {
        Coordinator(onConsole: onConsole, onFPS: onFPS)
    }

    func makeNSView(context: Context) -> WKWebView {
        let cfg = WKWebViewConfiguration()
        let ucc = WKUserContentController()
        ucc.add(context.coordinator, name: "apexConsole")
        ucc.add(context.coordinator, name: "apexFps")
        ucc.addUserScript(WKUserScript(source: Self.bridge, injectionTime: .atDocumentStart, forMainFrameOnly: true))
        cfg.userContentController = ucc
        cfg.websiteDataStore = .nonPersistent()
        cfg.preferences.javaScriptCanOpenWindowsAutomatically = false

        let webView = WKWebView(frame: .zero, configuration: cfg)
        webView.setValue(false, forKey: "drawsBackground")
        webView.navigationDelegate = context.coordinator
        loadPreview(into: webView, coordinator: context.coordinator)
        registerSnapshotClosure(for: webView)
        registerInteractProbeClosure(for: webView)
        return webView
    }

    func updateNSView(_ webView: WKWebView, context: Context) {
        registerSnapshotClosure(for: webView)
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
                  const btns = Array.from(document.querySelectorAll('button, [role="button"], a.btn, input[type="button"]')).filter(isVis);
                  const startRe = /\\b(jugar|play|start|comenzar|iniciar|empezar|begin|new game|nueva partida|go)\\b/i;
                  let btn = btns.find(b => startRe.test((b.innerText||b.value||'').trim()));
                  let overlay = btn ? btn.closest('.overlay, #overlay, [class*="overlay"], [id*="overlay"], [class*="modal"], [class*="start"]') : null;
                  if(!btn){
                    overlay = document.querySelector('.overlay, #overlay, [class*="overlay"], [id*="overlay"]');
                    if(overlay && isVis(overlay)) btn = Array.from(overlay.querySelectorAll('button')).find(isVis);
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
                          const btn = window.__apexProbeBtn;
                          const ovStill = ov ? isVis(ov) : (btn ? isVis(btn) : false);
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
        let onConsole: (ConsoleEntry) -> Void
        let onFPS: (Int) -> Void
        var lastToken: UUID = UUID()
        var lastHTML: String = ""
        var nextPreviewURL: URL?
        var isActive = true

        init(onConsole: @escaping (ConsoleEntry) -> Void, onFPS: @escaping (Int) -> Void) {
            self.onConsole = onConsole
            self.onFPS = onFPS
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

        func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
            guard isActive, message.frameInfo.isMainFrame else { return }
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

// MARK: - Live Studio Artifact Pane

struct LiveArtifactPane: View {
    @ObservedObject var controller: StackController
    @State private var showCode: Bool = false
    @State private var showConsole: Bool = false
    @State private var viewportMode: String = "desktop"
    @State private var reloadToken: UUID = UUID()

    var body: some View {
        VStack(spacing: 0) {
            headerBar
            Divider().background(ApexTheme.hairline)
            if let art = controller.activeArtifact {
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
    }

    private var headerBar: some View {
        HStack(spacing: 8) {
            Image(systemName: "play.rectangle.fill")
                .foregroundColor(ApexTheme.accent)
            Text("Vista Previa")
                .font(.system(size: 13, weight: .semibold))
                .foregroundColor(ApexTheme.textPrimary)

            if let art = controller.activeArtifact {
                Menu {
                    ForEach(controller.currentSession.artifacts) { v in
                        Button("v\(v.version) · \(v.kind.label) — \(v.title)") {
                            controller.selectedArtifactId = v.id
                            controller.consoleEntries = []
                            reloadToken = UUID()
                        }
                    }
                } label: {
                    StatusPill(text: "v\(art.version) · \(art.kind.label)", dotColor: ApexTheme.accent, subtle: true)
                }
                .menuStyle(.borderlessButton)
                .fixedSize()

                Spacer()

                if art.isWebPreviewable {
                    if controller.liveFPS > 0 && !showCode {
                        Text("\(controller.liveFPS) FPS")
                            .font(.system(size: 11, weight: .medium, design: .monospaced))
                            .foregroundColor(ApexTheme.textSecondary)
                    }
                    Picker("", selection: $viewportMode) {
                        Image(systemName: "desktopcomputer").tag("desktop")
                        Image(systemName: "ipad").tag("tablet")
                        Image(systemName: "iphone").tag("mobile")
                    }
                    .pickerStyle(.segmented)
                    .frame(width: 96)

                    Button(action: {
                        controller.consoleEntries = []
                        reloadToken = UUID()
                    }) {
                        Image(systemName: "arrow.clockwise")
                    }
                    .buttonStyle(.bordered)
                    .help("Recargar vista previa")

                    let errCount = controller.consoleEntries.filter { $0.level == "error" }.count
                    Button(action: { showConsole.toggle() }) {
                        HStack(spacing: 4) {
                            Image(systemName: "ladybug")
                            if errCount > 0 {
                                Text("\(errCount)").font(.system(size: 10, weight: .bold))
                            }
                        }
                        .foregroundColor(errCount > 0 ? ApexTheme.err : ApexTheme.textSecondary)
                    }
                    .buttonStyle(.bordered)
                    .help("Consola de ejecución")

                    if errCount > 0 {
                        Button("Auto-Corregir") {
                            controller.autoFixActiveWebError()
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(ApexTheme.err)
                    }

                    if let qaText = controller.visualQABadge {
                        StatusPill(
                            text: qaText,
                            dotColor: controller.isVisualAuditing ? ApexTheme.accent : (controller.visualQAOK ? ApexTheme.ok : ApexTheme.warn),
                            subtle: true
                        )
                    }

                    Button(action: { controller.visualReviewActiveArtifact() }) {
                        HStack(spacing: 4) {
                            Image(systemName: "eye")
                            Text(controller.isCapturingSnapshot ? "Capturando..." : (controller.isVisualAuditing ? "Auditando..." : "Revisión visual"))
                        }
                        .font(.system(size: 11.5, weight: .semibold))
                    }
                    .buttonStyle(.bordered)
                    .tint(ApexTheme.accent)
                    .disabled(controller.isGenerating || controller.isCapturingSnapshot || controller.isVisualAuditing || showCode)
                    .help("Captura la vista previa actual y usa Visión de Splash 1.7.3 para detectar y corregir fallos visuales")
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
                .disabled(!art.isWebPreviewable)

                Menu {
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
        .padding(.vertical, 9)
        .background(ApexTheme.surface1)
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
                        onRegisterSnapshot: { handler in
                            guard controller.currentSessionId == sessionId,
                                  controller.activeArtifact?.id == art.id else { return }
                            controller.captureWebSnapshot = handler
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
                        Text("Consola de ejecución (\(controller.consoleEntries.count))")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundColor(ApexTheme.textSecondary)
                        Spacer()
                        Button("Limpiar") { controller.consoleEntries = [] }
                            .font(.system(size: 11))
                            .buttonStyle(.plain)
                            .foregroundColor(ApexTheme.accent)
                    }
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 3) {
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

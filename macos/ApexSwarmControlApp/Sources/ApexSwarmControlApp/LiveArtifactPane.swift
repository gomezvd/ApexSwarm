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
        cfg.userContentController = ucc
        cfg.preferences.setValue(true, forKey: "developerExtrasEnabled")

        let webView = WKWebView(frame: .zero, configuration: cfg)
        webView.setValue(false, forKey: "drawsBackground")
        context.coordinator.lastToken = reloadToken
        context.coordinator.lastHTML = htmlContent
        webView.loadHTMLString(Self.injectBridge(into: htmlContent), baseURL: URL(string: "http://127.0.0.1/"))
        registerSnapshotClosure(for: webView)
        registerInteractProbeClosure(for: webView)
        return webView
    }

    func updateNSView(_ webView: WKWebView, context: Context) {
        registerSnapshotClosure(for: webView)
        registerInteractProbeClosure(for: webView)
        if context.coordinator.lastToken != reloadToken || context.coordinator.lastHTML != htmlContent {
            context.coordinator.lastToken = reloadToken
            context.coordinator.lastHTML = htmlContent
            webView.loadHTMLString(Self.injectBridge(into: htmlContent), baseURL: URL(string: "http://127.0.0.1/"))
        }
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
                  function canvasSig(){
                    const c = document.querySelector('canvas');
                    if(!c) return {has:false, blank:false, hash:''};
                    try{
                      const ctx = c.getContext('2d');
                      if(!ctx || c.width<2 || c.height<2) return {has:true, blank:false, hash:'webgl'};
                      const d = ctx.getImageData(0,0,c.width,c.height).data;
                      let nonZero=0, h=0;
                      const step = Math.max(4, Math.floor(d.length/2400)*4);
                      for(let i=0;i<d.length;i+=step){
                        const v = d[i]+d[i+1]+d[i+2];
                        if(v>24) nonZero++;
                        h = ((h*31) + v + d[i+3]) | 0;
                      }
                      return {has:true, blank: nonZero < 6, hash: String(h)};
                    }catch(e){ return {has:true, blank:false, hash:'err'}; }
                  }
                  const before = canvasSig();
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
                          function canvasSig(){
                            const c = document.querySelector('canvas');
                            if(!c) return {has:false, blank:false, hash:''};
                            try{
                              const ctx = c.getContext('2d');
                              if(!ctx || c.width<2 || c.height<2) return {has:true, blank:false, hash:'webgl'};
                              const d = ctx.getImageData(0,0,c.width,c.height).data;
                              let nonZero=0, h=0;
                              const step = Math.max(4, Math.floor(d.length/2400)*4);
                              for(let i=0;i<d.length;i+=step){
                                const v = d[i]+d[i+1]+d[i+2];
                                if(v>24) nonZero++;
                                h = ((h*31) + v + d[i+3]) | 0;
                              }
                              return {has:true, blank: nonZero < 6, hash: String(h)};
                            }catch(e){ return {has:true, blank:false, hash:'err'}; }
                          }
                          const after = canvasSig();
                          const before = window.__apexProbeBefore || {};
                          const ov = window.__apexProbeOverlay;
                          const btn = window.__apexProbeBtn;
                          const ovStill = ov ? isVis(ov) : (btn ? isVis(btn) : false);
                          return {
                            hasCanvas: after.has,
                            canvasBlank: after.blank,
                            overlayStillVisible: ovStill,
                            canvasChanged: (before.hash && after.hash) ? (before.hash !== after.hash) : true
                          };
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

    static func injectBridge(into raw: String) -> String {
        let hook = """
        <script>
        (function(){
          if (window.__apexBridgeInstalled) return;
          window.__apexBridgeInstalled = true;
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
        </script>
        """
        if let range = raw.range(of: "<head>", options: .caseInsensitive) {
            var s = raw
            s.insert(contentsOf: "\n" + hook + "\n", at: range.upperBound)
            return s
        }
        return hook + "\n" + raw
    }

    final class Coordinator: NSObject, WKScriptMessageHandler {
        let onConsole: (ConsoleEntry) -> Void
        let onFPS: (Int) -> Void
        var lastToken: UUID = UUID()
        var lastHTML: String = ""

        init(onConsole: @escaping (ConsoleEntry) -> Void, onFPS: @escaping (Int) -> Void) {
            self.onConsole = onConsole
            self.onFPS = onFPS
        }

        func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
            if message.name == "apexFps", let fps = message.body as? Int {
                DispatchQueue.main.async { self.onFPS(fps) }
                return
            }
            if message.name == "apexConsole", let dict = message.body as? [String: Any] {
                let lv = dict["level"] as? String ?? "log"
                let msg = dict["message"] as? String ?? ""
                let ln = dict["line"] as? Int
                let entry = ConsoleEntry(level: lv, message: msg, line: (ln ?? 0) > 0 ? ln : nil)
                DispatchQueue.main.async { self.onConsole(entry) }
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
                            controller.consoleEntries.append(entry)
                            if controller.consoleEntries.count > 100 {
                                controller.consoleEntries.removeFirst()
                            }
                            if entry.level == "error" { showConsole = true }
                        },
                        onFPS: { fps in controller.liveFPS = fps },
                        onRegisterSnapshot: { handler in
                            controller.captureWebSnapshot = handler
                        },
                        onRegisterInteractProbe: { handler in
                            controller.runWebInteractProbe = handler
                        }
                    )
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

import Cocoa
import WebKit

final class AppDelegate: NSObject, NSApplicationDelegate, WKUIDelegate, WKNavigationDelegate {
    private var window: NSWindow!
    private var webView: WKWebView!
    private var serverProcess: Process?
    private var serverPort: Int = 8780
    private var startedServerByApp = false

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.appearance = NSAppearance(named: .darkAqua)
        setupMainMenu()
        setupWindow()
        startOrAttachServer()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        return true
    }

    func applicationWillTerminate(_ notification: Notification) {
        if startedServerByApp, let proc = serverProcess, proc.isRunning {
            proc.terminate()
        }
    }

    // MARK: - Menu bar (avec Copier/Coller natifs pour le Chat)
    private func setupMainMenu() {
        let mainMenu = NSMenu()

        // App Menu
        let appMenuItem = NSMenuItem()
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "À propos d’App LoRA vivante", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Masquer App LoRA vivante", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Quitter App LoRA vivante", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appMenuItem.submenu = appMenu
        mainMenu.addItem(appMenuItem)

        // Edit Menu (indispensable pour ⌘C / ⌘V / ⌘A dans WKWebView)
        let editMenuItem = NSMenuItem()
        let editMenu = NSMenu(title: "Édition")
        editMenu.addItem(withTitle: "Annuler", action: Selector(("undo:")), keyEquivalent: "z")
        editMenu.addItem(withTitle: "Rétablir", action: Selector(("redo:")), keyEquivalent: "Z")
        editMenu.addItem(.separator())
        editMenu.addItem(withTitle: "Couper", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "Copier", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Coller", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "Tout sélectionner", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editMenuItem.submenu = editMenu
        mainMenu.addItem(editMenuItem)

        // View Menu
        let viewMenuItem = NSMenuItem()
        let viewMenu = NSMenu(title: "Affichage")
        viewMenu.addItem(withTitle: "Recharger", action: #selector(reloadPage), keyEquivalent: "r")
        viewMenu.addItem(withTitle: "Ouvrir dans le navigateur", action: #selector(openInBrowser), keyEquivalent: "b")
        viewMenu.addItem(.separator())
        viewMenu.addItem(withTitle: "Plein écran", action: #selector(NSWindow.toggleFullScreen(_:)), keyEquivalent: "f")
        viewMenuItem.submenu = viewMenu
        mainMenu.addItem(viewMenuItem)

        NSApp.mainMenu = mainMenu
    }

    @objc private func reloadPage() {
        webView?.reloadFromOrigin()
    }

    @objc private func openInBrowser() {
        if let url = URL(string: "http://127.0.0.1:\(serverPort)/") {
            NSWorkspace.shared.open(url)
        }
    }

    // MARK: - Window & WKWebView
    private func setupWindow() {
        let obsidian = NSColor(srgbRed: 7.0 / 255.0, green: 8.0 / 255.0, blue: 13.0 / 255.0, alpha: 1.0)
        let frame = NSRect(x: 0, y: 0, width: 1280, height: 820)
        window = NSWindow(
            contentRect: frame,
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        window.title = "App LoRA vivante"
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.backgroundColor = obsidian
        window.isOpaque = true
        window.minSize = NSSize(width: 900, height: 600)
        window.center()

        let config = WKWebViewConfiguration()
        config.preferences.setValue(true, forKey: "developerExtrasEnabled")
        webView = WKWebView(frame: frame, configuration: config)
        webView.uiDelegate = self
        webView.navigationDelegate = self
        webView.setValue(false, forKey: "drawsBackground")
        webView.autoresizingMask = [.width, .height]

        let bootHTML = """
        <!doctype html>
        <html lang="fr"><head><meta charset="utf-8"><style>
        html,body{margin:0;height:100%;background:#07080d;color:#e8e6e3;font-family:-apple-system,sans-serif;display:flex;align-items:center;justify-content:center;flex-direction:column;gap:12px}
        .dot{width:8px;height:8px;border-radius:50%;background:#e8c7bc;animation:p 1.2s infinite ease-in-out}
        @keyframes p{0%,100%{opacity:.25;transform:scale(.85)}50%{opacity:1;transform:scale(1.15)}}
        .t{font-size:13px;letter-spacing:.04em;opacity:.85}
        </style></head><body><div class="dot"></div><div class="t">Démarrage d’App LoRA vivante…</div></body></html>
        """
        webView.loadHTMLString(bootHTML, baseURL: nil)

        window.contentView = webView
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    // MARK: - Local Server Lifecycle
    private func resolveProjectRoot() -> URL? {
        let fm = FileManager.default
        let bundleParent = Bundle.main.bundleURL.deletingLastPathComponent()
        let candidates: [URL] = [
            bundleParent,
            URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("app-lora-vivante"),
        ]
        for dir in candidates {
            let srv = dir.appendingPathComponent("studio/server.py").path
            let py = dir.appendingPathComponent(".venv/bin/python").path
            if fm.fileExists(atPath: srv) && fm.fileExists(atPath: py) {
                return dir
            }
        }
        return nil
    }

    private func isServerHealthy(port: Int, completion: @escaping (Bool) -> Void) {
        guard let url = URL(string: "http://127.0.0.1:\(port)/api/runs") else {
            completion(false)
            return
        }
        var req = URLRequest(url: url, timeoutInterval: 0.6)
        req.cachePolicy = .reloadIgnoringLocalCacheData
        URLSession.shared.dataTask(with: req) { _, resp, err in
            let ok = (err == nil) && ((resp as? HTTPURLResponse)?.statusCode == 200)
            DispatchQueue.main.async { completion(ok) }
        }.resume()
    }

    private func startOrAttachServer() {
        isServerHealthy(port: serverPort) { [weak self] healthy in
            guard let self = self else { return }
            if healthy {
                self.startedServerByApp = false
                self.loadStudioURL()
                return
            }
            self.launchPythonServer()
        }
    }

    private func launchPythonServer() {
        guard let root = resolveProjectRoot() else {
            showErrorHTML("Dossier ~/app-lora-vivante introuvable (ou .venv absent).")
            return
        }

        let proc = Process()
        proc.currentDirectoryURL = root
        proc.executableURL = root.appendingPathComponent(".venv/bin/python")
        proc.arguments = ["studio/server.py", "--host", "0.0.0.0", "--port", "\(serverPort)", "--no-browser"]

        var env = ProcessInfo.processInfo.environment
        let extraPath = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
        env["PATH"] = extraPath + ":" + (env["PATH"] ?? "")
        proc.environment = env

        do {
            try proc.run()
            self.serverProcess = proc
            self.startedServerByApp = true
            self.waitForServer(attemptsLeft: 60)
        } catch {
            showErrorHTML("Impossible de lancer studio/server.py : \(error.localizedDescription)")
        }
    }

    private func waitForServer(attemptsLeft: Int) {
        if attemptsLeft <= 0 {
            showErrorHTML("Le serveur local n’a pas répondu sur http://127.0.0.1:\(serverPort)/.")
            return
        }
        isServerHealthy(port: serverPort) { [weak self] ok in
            guard let self = self else { return }
            if ok {
                self.loadStudioURL()
            } else {
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.2) {
                    self.waitForServer(attemptsLeft: attemptsLeft - 1)
                }
            }
        }
    }

    private func loadStudioURL() {
        guard let url = URL(string: "http://127.0.0.1:\(serverPort)/") else { return }
        webView.load(URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData))
    }

    private func showErrorHTML(_ message: String) {
        let escaped = message
            .replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;")
        let html = """
        <!doctype html><html lang="fr"><head><meta charset="utf-8"><style>
        body{margin:0;height:100vh;background:#07080d;color:#fda4af;font-family:-apple-system,sans-serif;display:flex;align-items:center;justify-content:center;padding:32px;text-align:center}
        </style></head><body><div>\(escaped)</div></body></html>
        """
        webView.loadHTMLString(html, baseURL: nil)
    }

    // MARK: - Liens externes & téléchargement ZIP
    func webView(
        _ webView: WKWebView,
        createWebViewWith configuration: WKWebViewConfiguration,
        for navigationAction: WKNavigationAction,
        windowFeatures: WKWindowFeatures
    ) -> WKWebView? {
        if let url = navigationAction.request.url {
            NSWorkspace.shared.open(url)
        }
        return nil
    }

    func webView(
        _ webView: WKWebView,
        decidePolicyFor navigationAction: WKNavigationAction,
        decisionHandler: @escaping (WKNavigationActionPolicy) -> Void
    ) {
        if let url = navigationAction.request.url {
            if url.path.contains("/api/adapter/export") {
                NSWorkspace.shared.open(url)
                decisionHandler(.cancel)
                return
            }
            if let host = url.host, host != "127.0.0.1" && host != "localhost" {
                NSWorkspace.shared.open(url)
                decisionHandler(.cancel)
                return
            }
        }
        decisionHandler(.allow)
    }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()

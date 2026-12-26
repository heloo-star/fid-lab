// FID Lab — native macOS shell around the local FID Lab server.
// Starts the Python server if needed (restarting it when the code is newer),
// shows the UI in a WKWebView window, and stops the server it started on quit.
import Cocoa
import WebKit

let port = 8765
let baseURL = URL(string: "http://127.0.0.1:\(port)")!

/// Where the project lives. Checked in order: next to this app (app kept inside the project folder, or beside
/// it on a drive), then a known project folder on any mounted drive. There is deliberately no home-folder
/// fallback, so the app only runs while the storage drive is plugged in.
func findProject() -> URL? {
    let fm = FileManager.default
    let isProject = { (u: URL) in fm.fileExists(atPath: u.appendingPathComponent("app.py").path) }
    let beside = Bundle.main.bundleURL.deletingLastPathComponent()
    var candidates = [beside, beside.deletingLastPathComponent(), beside.appendingPathComponent("fid-tester")]
    // Project folder locations to look for on each mounted drive (top-level name, or inside a personal folder).
    let driveSubpaths = ["fid-tester", "Rishan's Stuff/fid lab"]
    let volumes = (try? fm.contentsOfDirectory(at: URL(fileURLWithPath: "/Volumes"), includingPropertiesForKeys: nil)) ?? []
    for vol in volumes {
        candidates += driveSubpaths.map { vol.appendingPathComponent($0) }
    }
    return candidates.first(where: isProject)
}

let foundProject = findProject()
let projectDir = foundProject ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("fid-tester")
let pidFile = projectDir.appendingPathComponent("data/server.pid")
let logFile = projectDir.appendingPathComponent("data/server.log")

// MARK: - Server management

/// Synchronous GET used for quick health checks (short timeout).
func fetch(_ path: String, timeout: TimeInterval = 1.0) -> Data? {
    var result: Data?
    let sem = DispatchSemaphore(value: 0)
    var req = URLRequest(url: baseURL.appendingPathComponent(path))
    req.timeoutInterval = timeout
    URLSession.shared.dataTask(with: req) { data, resp, _ in
        if let http = resp as? HTTPURLResponse, http.statusCode == 200 { result = data }
        sem.signal()
    }.resume()
    _ = sem.wait(timeout: .now() + timeout + 0.5)
    return result
}

func serverUp() -> Bool { fetch("api/runs") != nil }

func modDate(_ url: URL) -> Date? {
    (try? FileManager.default.attributesOfItem(atPath: url.path))?[.modificationDate] as? Date
}

/// True when any server-side Python file changed after the running server started.
func serverIsStale() -> Bool {
    guard let started = modDate(pidFile),
          let files = try? FileManager.default.contentsOfDirectory(at: projectDir, includingPropertiesForKeys: nil)
    else { return false }
    return files.contains { $0.pathExtension == "py" && (modDate($0) ?? .distantPast) > started }
}

func stopRunningServer() {
    guard let text = try? String(contentsOf: pidFile, encoding: .utf8),
          let pid = Int32(text.trimmingCharacters(in: .whitespacesAndNewlines)) else { return }
    kill(pid, SIGTERM)
    for _ in 0..<40 where serverUp() { usleep(250_000) }
}

final class ServerController {
    private(set) var process: Process?

    func start() throws {
        let python = projectDir.appendingPathComponent(".venv/bin/python")
        guard FileManager.default.isExecutableFile(atPath: python.path) else {
            throw NSError(domain: "FIDLab", code: 1, userInfo: [NSLocalizedDescriptionKey:
                "Python environment not found at \(python.path)"])
        }
        if !FileManager.default.fileExists(atPath: logFile.path) {
            FileManager.default.createFile(atPath: logFile.path, contents: nil)
        }
        let log = try FileHandle(forWritingTo: logFile)
        log.seekToEndOfFile()
        let p = Process()
        p.executableURL = python
        p.arguments = ["app.py", "--port", "\(port)"]
        p.currentDirectoryURL = projectDir
        p.standardOutput = log
        p.standardError = log
        try p.run()
        process = p
    }

    func stop() {
        guard let p = process, p.isRunning else { return }
        p.terminate()
        p.waitUntilExit()
    }
}

// MARK: - App

final class AppDelegate: NSObject, NSApplicationDelegate, WKUIDelegate, WKNavigationDelegate {
    var window: NSWindow!
    var webView: WKWebView!
    let server = ServerController()
    var screenCheck: ScreenCheck!

    func applicationDidFinishLaunching(_ note: Notification) {
        buildMenu()
        screenCheck = ScreenCheck { [weak self] id in self?.showAICheck(id) }
        let config = WKWebViewConfiguration()
        config.mediaTypesRequiringUserActionForPlayback = []  // live camera preview on the Recognize tab
        config.preferences.setValue(true, forKey: "developerExtrasEnabled")  // right-click > Inspect
        webView = WKWebView(frame: .zero, configuration: config)
        webView.uiDelegate = self
        webView.navigationDelegate = self
        webView.setValue(false, forKey: "drawsBackground")

        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1360, height: 900),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable],
                          backing: .buffered, defer: false)
        window.title = "FID Lab"
        window.minSize = NSSize(width: 720, height: 520)
        window.contentView = webView
        window.setFrameAutosaveName("FIDLabMain")
        if window.frame.origin == .zero { window.center() }
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)

        showMessage("Starting FID Lab…", detail: "Loading the image model. This takes a few seconds.")
        DispatchQueue.global().async { self.bootServer() }
    }

    private func bootServer() {
        guard foundProject != nil else {
            DispatchQueue.main.async {
                self.showMessage("Connect your FID Lab drive",
                                 detail: "The FID Lab project folder wasn't found on any connected drive. Plug in your storage drive, then reopen FID Lab.")
            }
            return
        }
        do {
            if serverUp() && serverIsStale() { stopRunningServer() }  // pick up code changes
            if !serverUp() { try server.start() }
            for _ in 0..<120 {
                if serverUp() {
                    DispatchQueue.main.async { self.webView.load(URLRequest(url: baseURL)) }
                    return
                }
                if let p = server.process, !p.isRunning { break }
                usleep(500_000)
            }
            throw NSError(domain: "FIDLab", code: 2, userInfo: [NSLocalizedDescriptionKey:
                "The server did not start. See \(logFile.path)"])
        } catch {
            DispatchQueue.main.async {
                self.showMessage("FID Lab couldn't start", detail: error.localizedDescription)
            }
        }
    }

    private func showMessage(_ title: String, detail: String) {
        let esc = { (s: String) in s.replacingOccurrences(of: "&", with: "&amp;").replacingOccurrences(of: "<", with: "&lt;") }
        webView.loadHTMLString("""
            <html><body style="margin:0;height:100vh;display:grid;place-items:center;background:#121316;color:#e8e8e6;
            font:15px -apple-system,system-ui;text-align:center"><div><div style="font-size:22px;font-weight:600;
            margin-bottom:8px">\(esc(title))</div><div style="color:#9298a2">\(esc(detail))</div></div></body></html>
            """, baseURL: nil)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ app: NSApplication) -> Bool { true }

    func applicationShouldTerminate(_ app: NSApplication) -> NSApplication.TerminateReply {
        guard server.process?.isRunning == true,
              let data = fetch("api/busy"),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              json["busy"] as? Bool == true else { return .terminateNow }
        let alert = NSAlert()
        alert.messageText = "An evaluation is still running"
        alert.informativeText = ((json["jobs"] as? [String]) ?? []).joined(separator: "\n") +
            "\n\nQuitting FID Lab will stop it."
        alert.addButton(withTitle: "Keep Running")
        alert.addButton(withTitle: "Quit Anyway")
        return alert.runModal() == .alertSecondButtonReturn ? .terminateNow : .terminateCancel
    }

    func applicationWillTerminate(_ note: Notification) { server.stop() }

    // MARK: Web UI hooks: file pickers, alert/confirm, external links

    func webView(_ webView: WKWebView, runOpenPanelWith parameters: WKOpenPanelParameters,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping ([URL]?) -> Void) {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = parameters.allowsMultipleSelection
        panel.canChooseDirectories = parameters.allowsDirectories
        panel.canChooseFiles = !parameters.allowsDirectories
        panel.prompt = parameters.allowsDirectories ? "Choose Folder" : "Choose"
        panel.beginSheetModal(for: window) { completionHandler($0 == .OK ? panel.urls : nil) }
    }

    func webView(_ webView: WKWebView, runJavaScriptAlertPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping () -> Void) {
        let alert = NSAlert()
        alert.messageText = message
        alert.beginSheetModal(for: window) { _ in completionHandler() }
    }

    func webView(_ webView: WKWebView, runJavaScriptConfirmPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping (Bool) -> Void) {
        let alert = NSAlert()
        alert.messageText = message
        alert.addButton(withTitle: "OK")
        alert.addButton(withTitle: "Cancel")
        alert.beginSheetModal(for: window) { completionHandler($0 == .alertFirstButtonReturn) }
    }

    // Camera access for the Recognize tab: allow it for the local UI only (macOS still asks once via TCC).
    @available(macOS 12.0, *)
    func webView(_ webView: WKWebView, requestMediaCapturePermissionFor origin: WKSecurityOrigin,
                 initiatedByFrame frame: WKFrameInfo, type: WKMediaCaptureType,
                 decisionHandler: @escaping (WKPermissionDecision) -> Void) {
        decisionHandler(origin.host == baseURL.host && type == .camera ? .grant : .deny)
    }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        // Keep the app on the local server; open anything else in the default browser.
        if let url = action.request.url, action.navigationType == .linkActivated, url.host != baseURL.host {
            NSWorkspace.shared.open(url)
            return decisionHandler(.cancel)
        }
        decisionHandler(.allow)
    }

    // MARK: Menu (Edit items are required for ⌘C / ⌘V / ⌘A to work in the web view)

    @objc func reload() { webView.load(URLRequest(url: baseURL)) }
    @objc func goHistory() { webView.evaluateJavaScript("location.hash='#/'") }
    @objc func goNew() { webView.evaluateJavaScript("location.hash='#/new'") }
    @objc func goCompare() { webView.evaluateJavaScript("location.hash='#/compare'") }
    @objc func goResults() { webView.evaluateJavaScript("location.hash='#/results'") }
    @objc func goRecognize() { webView.evaluateJavaScript("location.hash='#/recognize'") }
    @objc func goAICheck() { showAICheck(nil) }
    @objc func checkScreen() { screenCheck.toggle() }
    @objc func pickScreenArea() { screenCheck.startPicking() }

    /// Bring the window forward on the AI check page (a screen-check result's details, when given an id).
    func showAICheck(_ id: String?) {
        let hash = id.map { "#/aicheck?id=\($0)" } ?? "#/aicheck"
        webView.evaluateJavaScript("location.hash='\(hash)'")
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }
    @objc func openLog() { NSWorkspace.shared.open(logFile) }
    @objc func openFolder() { NSWorkspace.shared.open(projectDir) }

    private func buildMenu() {
        let main = NSMenu()
        func add(_ title: String, _ items: [NSMenuItem]) {
            let item = NSMenuItem()
            let menu = NSMenu(title: title)
            items.forEach(menu.addItem)
            item.submenu = menu
            main.addItem(item)
        }
        func mi(_ t: String, _ a: Selector?, _ k: String = "", _ mods: NSEvent.ModifierFlags = .command) -> NSMenuItem {
            let i = NSMenuItem(title: t, action: a, keyEquivalent: k)
            i.keyEquivalentModifierMask = mods
            return i
        }
        add("FID Lab", [mi("About FID Lab", #selector(NSApplication.orderFrontStandardAboutPanel(_:))), .separator(),
                        mi("Hide FID Lab", #selector(NSApplication.hide(_:)), "h"),
                        mi("Hide Others", #selector(NSApplication.hideOtherApplications(_:)), "h", [.command, .option]),
                        .separator(), mi("Quit FID Lab", #selector(NSApplication.terminate(_:)), "q")])
        add("File", [mi("New Run", #selector(goNew), "n"), mi("Compare Images", #selector(goCompare), "k"), .separator(),
                     mi("Show Data Folder", #selector(openFolder)), mi("Show Server Log", #selector(openLog)), .separator(),
                     mi("Close Window", #selector(NSWindow.performClose(_:)), "w")])
        add("Edit", [mi("Undo", Selector(("undo:")), "z"), mi("Redo", Selector(("redo:")), "z", [.command, .shift]), .separator(),
                     mi("Cut", #selector(NSText.cut(_:)), "x"), mi("Copy", #selector(NSText.copy(_:)), "c"),
                     mi("Paste", #selector(NSText.paste(_:)), "v"), mi("Select All", #selector(NSText.selectAll(_:)), "a")])
        add("View", [mi("History", #selector(goHistory), "1"), mi("New Run", #selector(goNew), "2"),
                     mi("Compare Images", #selector(goCompare), "3"), mi("Results", #selector(goResults), "4"),
                     mi("Recognize", #selector(goRecognize), "5"), mi("AI Check", #selector(goAICheck), "6"), .separator(),
                     // shortcuts are global hotkeys (overlay.swift), so they're only named here, not bound twice
                     mi("Check Screen for AI   ⌃⌥F", #selector(checkScreen)),
                     mi("Pick Area and Check…   ⌃⌥⇧F", #selector(pickScreenArea)),
                     .separator(), mi("Reload", #selector(reload), "r"),
                     .separator(), mi("Enter Full Screen", #selector(NSWindow.toggleFullScreen(_:)), "f", [.command, .control])])
        add("Window", [mi("Minimize", #selector(NSWindow.performMiniaturize(_:)), "m"), mi("Zoom", #selector(NSWindow.performZoom(_:)))])
        NSApp.mainMenu = main
    }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()

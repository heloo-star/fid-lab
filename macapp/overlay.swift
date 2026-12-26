// Screen AI check: a hidden overlay that appears only on a global hotkey and scores what's on screen.
//   ⌃⌥F   start checking the video / image under the pointer (the area you last picked, if the pointer is
//         inside it, otherwise the window under the pointer); press again to stop
//   ⌃⌥⇧F  drag to pick the area first (it is reused by ⌃⌥F while the pointer stays inside it)
//   Esc   stop and close the overlay
// Live: the first check grabs a few frames over ~1.2 s; after that one frame is re-checked about once a second,
// following the window if it moves or resizes, so boxes track scrolling and new posts / Reels. Frames are
// captured with ScreenCaptureKit (FID Lab's own windows excluded) and sent to the local server's
// /api/aicheck/check; they never leave this Mac.
//
// Debug hooks (only while data/overlay.debug exists): distributed notifications local.fidlab.overlay.check
// (userInfo: x, y in AppKit screen points, or owner = app name), .stop and .snapshot (saves the screen *with*
// the overlay to data/overlay_snapshot.png); every step is logged to data/overlay.log.
import Carbon.HIToolbox
import Cocoa
import ScreenCaptureKit

private let kFrames = 4
private let kFrameGap: TimeInterval = 0.4
private let kMaxSide: CGFloat = 1280  // captured frames are scaled to this longest side (pixels)
private let kAreaMemory: TimeInterval = 15 * 60
private let kLiveGap: TimeInterval = 0.3        // pause between live re-checks (each takes ~0.5 s)
private let kLiveMax: TimeInterval = 10 * 60    // live checking stops by itself after this
private let debugFlag = projectDir.appendingPathComponent("data/overlay.debug")
private let overlayLog = projectDir.appendingPathComponent("data/overlay.log")

/// Keep data/overlay.log small: when it passes 1 MB, keep its last 200 KB.
func trimOverlayLog() {
    guard let d = try? Data(contentsOf: overlayLog), d.count > 1_000_000 else { return }
    try? d.suffix(200_000).write(to: overlayLog)
}

/// One line per overlay step in data/overlay.log.
func overlayLogLine(_ msg: String) {
    let line = "\(ISO8601DateFormatter().string(from: Date())) \(msg)\n"
    if let h = try? FileHandle(forWritingTo: overlayLog) {
        h.seekToEndOfFile()
        h.write(line.data(using: .utf8)!)
        try? h.close()
    } else {
        try? line.write(to: overlayLog, atomically: true, encoding: .utf8)
    }
}

// MARK: - Global hotkeys (Carbon: works without Accessibility permission)

final class HotKeys {
    private var refs: [UInt32: EventHotKeyRef] = [:]
    private var actions: [UInt32: () -> Void] = [:]
    private static var shared: HotKeys?

    init() {
        HotKeys.shared = self
        var spec = EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed))
        InstallEventHandler(GetApplicationEventTarget(), { _, event, _ in
            var id = EventHotKeyID()
            GetEventParameter(event, EventParamName(kEventParamDirectObject), EventParamType(typeEventHotKeyID),
                              nil, MemoryLayout<EventHotKeyID>.size, nil, &id)
            DispatchQueue.main.async { HotKeys.shared?.actions[id.id]?() }
            return noErr
        }, 1, &spec, nil, nil)
    }

    func register(_ id: UInt32, key: Int, mods: Int, _ action: @escaping () -> Void) {
        unregister(id)
        var ref: EventHotKeyRef?
        let hk = EventHotKeyID(signature: OSType(0x4649_444C), id: id)  // 'FIDL'
        if RegisterEventHotKey(UInt32(key), UInt32(mods), hk, GetApplicationEventTarget(), 0, &ref) == noErr, let ref {
            refs[id] = ref
            actions[id] = action
        }
    }

    func unregister(_ id: UInt32) {
        if let ref = refs.removeValue(forKey: id) { UnregisterEventHotKey(ref) }
        actions[id] = nil
    }
}

// MARK: - Geometry: AppKit (bottom-left origin) <-> CoreGraphics / ScreenCaptureKit (top-left origin)

private var primaryHeight: CGFloat { NSScreen.screens.first?.frame.height ?? 0 }
private func toCG(_ r: NSRect) -> CGRect { CGRect(x: r.minX, y: primaryHeight - r.maxY, width: r.width, height: r.height) }
private func toNS(_ r: CGRect) -> NSRect { NSRect(x: r.minX, y: primaryHeight - r.maxY, width: r.width, height: r.height) }

struct ScreenWindow { let id: CGWindowID; let rect: NSRect; let owner: String; let title: String }

/// Normal on-screen windows of other apps, front to back.
private func otherWindows() -> [ScreenWindow] {
    let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] ?? []
    let me = ProcessInfo.processInfo.processIdentifier
    return list.compactMap { w in
        guard (w[kCGWindowLayer as String] as? Int) == 0,
              (w[kCGWindowOwnerPID as String] as? Int32) != me,
              let id = w[kCGWindowNumber as String] as? CGWindowID,
              let b = w[kCGWindowBounds as String] as? [String: CGFloat],
              let rect = CGRect(dictionaryRepresentation: b as CFDictionary),
              rect.width > 80, rect.height > 80 else { return nil }
        return ScreenWindow(id: id, rect: toNS(rect), owner: w[kCGWindowOwnerName as String] as? String ?? "",
                            title: w[kCGWindowName as String] as? String ?? "")
    }
}

/// Frontmost window under a point (AppKit coordinates), excluding FID Lab's own windows.
private func windowUnder(_ p: NSPoint) -> ScreenWindow? { otherWindows().first { NSMouseInRect(p, $0.rect, false) } }

/// Where a window is now (nil when it closed, minimised or moved to another Space).
private func windowRect(_ id: CGWindowID) -> NSRect? {
    let list = CGWindowListCopyWindowInfo([.optionIncludingWindow], id) as? [[String: Any]] ?? []
    guard let w = list.first, (w[kCGWindowIsOnscreen as String] as? Bool) == true,
          let b = w[kCGWindowBounds as String] as? [String: CGFloat],
          let rect = CGRect(dictionaryRepresentation: b as CFDictionary) else { return nil }
    return toNS(rect)
}

// MARK: - Overlay drawing

private func verdictColor(_ p: Double) -> NSColor {
    p >= 0.7 ? NSColor(srgbRed: 0.94, green: 0.33, blue: 0.30, alpha: 1)
        : p < 0.3 ? NSColor(srgbRed: 0.25, green: 0.75, blue: 0.50, alpha: 1)
        : NSColor(srgbRed: 0.93, green: 0.65, blue: 0.22, alpha: 1)
}

final class OverlayView: NSView {
    enum Mode { case idle, picking, checking, result, message }
    var mode: Mode = .idle { didSet { needsDisplay = true } }
    var region: NSRect?          // in this view's coordinates
    var grid: [[Double]] = []
    var boxes: [(box: [Double], p: Double)] = []  // pictures found on screen: (x0, y0, x1, y1) fractions, top-left origin
    var dragStart: NSPoint?
    var onPicked: ((NSRect) -> Void)?

    override var isFlipped: Bool { false }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func draw(_ dirty: NSRect) {
        NSColor.clear.set()
        dirty.fill()
        if mode == .picking {
            NSColor.black.withAlphaComponent(0.25).setFill()
            bounds.fill()
            let hint = "Drag over the video or image to check  ·  Esc to cancel" as NSString
            let attrs: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: 15, weight: .medium), .foregroundColor: NSColor.white]
            let sz = hint.size(withAttributes: attrs)
            hint.draw(at: NSPoint(x: bounds.midX - sz.width / 2, y: bounds.maxY - 90), withAttributes: attrs)
        }
        guard let r = region else { return }
        if mode == .picking {
            NSColor.clear.setFill()
            r.fill(using: .copy)
        }
        if mode == .result, grid.count == 3 {
            // 3x3 overlapping crops drawn as a 3x3 tint: red = scores as AI-made, green = real
            let cw = r.width / 3, ch = r.height / 3
            for (ri, row) in grid.enumerated() {
                for (ci, g) in row.enumerated() where row.count == 3 {
                    let cell = NSRect(x: r.minX + CGFloat(ci) * cw, y: r.maxY - CGFloat(ri + 1) * ch, width: cw, height: ch)
                    verdictColor(g).withAlphaComponent(0.06 + 0.32 * abs(g - 0.5)).setFill()
                    cell.fill(using: .sourceOver)
                }
            }
        }
        let path = NSBezierPath(roundedRect: r.insetBy(dx: -2, dy: -2), xRadius: 6, yRadius: 6)
        let showBoxes = mode == .result && !boxes.isEmpty
        path.lineWidth = showBoxes ? 1.5 : 3
        (mode == .checking || showBoxes ? NSColor.white.withAlphaComponent(0.8) : NSColor.controlAccentColor).setStroke()
        if mode == .checking || showBoxes { path.setLineDash([8, 6], count: 2, phase: 0) }
        path.stroke()
        if showBoxes { drawBoxes(in: r) }
    }

    /// One box per picture on screen, labelled with its own score: the part being marked as AI.
    private func drawBoxes(in r: NSRect) {
        for (b, p) in boxes where b.count == 4 {
            let rect = NSRect(x: r.minX + CGFloat(b[0]) * r.width, y: r.maxY - CGFloat(b[3]) * r.height,
                              width: CGFloat(b[2] - b[0]) * r.width, height: CGFloat(b[3] - b[1]) * r.height)
            let color = verdictColor(p)
            color.withAlphaComponent(p >= 0.7 ? 0.16 : 0.06).setFill()
            rect.fill(using: .sourceOver)
            let edge = NSBezierPath(rect: rect.insetBy(dx: 1.5, dy: 1.5))
            edge.lineWidth = p >= 0.7 ? 4 : 2.5
            color.setStroke()
            edge.stroke()
            let word = p >= 0.7 ? "AI" : p < 0.3 ? "Real" : "Unsure"
            let text = "\(word) \(Int((p * 100).rounded()))%" as NSString
            let attrs: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: 14, weight: .bold), .foregroundColor: NSColor.white]
            let sz = text.size(withAttributes: attrs)
            let pill = NSRect(x: rect.minX + 6, y: rect.maxY - sz.height - 12, width: sz.width + 14, height: sz.height + 6)
            color.setFill()
            NSBezierPath(roundedRect: pill, xRadius: 6, yRadius: 6).fill()
            text.draw(at: NSPoint(x: pill.minX + 7, y: pill.minY + 3), withAttributes: attrs)
        }
    }

    override func mouseDown(with e: NSEvent) {
        guard mode == .picking else { return }
        dragStart = convert(e.locationInWindow, from: nil)
        region = nil
    }

    override func mouseDragged(with e: NSEvent) {
        guard mode == .picking, let s = dragStart else { return }
        let p = convert(e.locationInWindow, from: nil)
        region = NSRect(x: min(s.x, p.x), y: min(s.y, p.y), width: abs(p.x - s.x), height: abs(p.y - s.y))
        needsDisplay = true
    }

    override func mouseUp(with e: NSEvent) {
        guard mode == .picking, let r = region, r.width > 40, r.height > 40 else { return }
        onPicked?(r)
    }
}

/// The small floating card with the score; a non-activating panel, so clicking it doesn't take focus from the app being checked.
final class BadgeView: NSView {
    let title = NSTextField(labelWithString: "")
    let detail = NSTextField(labelWithString: "")
    let score = NSTextField(labelWithString: "")
    let details = NSButton(title: "Details", target: nil, action: nil)
    let close = NSButton(title: "✕", target: nil, action: nil)
    let spinner = NSProgressIndicator()

    override init(frame: NSRect) {
        super.init(frame: frame)
        wantsLayer = true
        layer?.cornerRadius = 12
        layer?.backgroundColor = NSColor(white: 0.08, alpha: 0.92).cgColor
        score.font = .monospacedDigitSystemFont(ofSize: 30, weight: .semibold)
        title.font = .systemFont(ofSize: 14, weight: .semibold)
        detail.font = .systemFont(ofSize: 11)
        for t in [title, detail, score] { t.textColor = .white; t.lineBreakMode = .byTruncatingTail }
        detail.textColor = NSColor(white: 0.75, alpha: 1)
        detail.maximumNumberOfLines = 3
        detail.lineBreakMode = .byWordWrapping
        details.bezelStyle = .rounded
        details.controlSize = .small
        close.isBordered = false
        close.contentTintColor = NSColor(white: 0.8, alpha: 1)
        spinner.style = .spinning
        spinner.controlSize = .small
        spinner.appearance = NSAppearance(named: .darkAqua)
        for v in [title, detail, score, details, close, spinner] { v.translatesAutoresizingMaskIntoConstraints = false; addSubview(v) }
        NSLayoutConstraint.activate([
            score.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 14),
            score.centerYAnchor.constraint(equalTo: centerYAnchor),
            spinner.centerXAnchor.constraint(equalTo: score.centerXAnchor),
            spinner.centerYAnchor.constraint(equalTo: centerYAnchor),
            title.leadingAnchor.constraint(equalTo: score.trailingAnchor, constant: 12),
            title.topAnchor.constraint(equalTo: topAnchor, constant: 12),
            title.trailingAnchor.constraint(lessThanOrEqualTo: close.leadingAnchor, constant: -6),
            detail.leadingAnchor.constraint(equalTo: title.leadingAnchor),
            detail.topAnchor.constraint(equalTo: title.bottomAnchor, constant: 2),
            detail.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -12),
            details.leadingAnchor.constraint(equalTo: title.leadingAnchor),
            details.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -10),
            close.topAnchor.constraint(equalTo: topAnchor, constant: 8),
            close.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -8),
            score.widthAnchor.constraint(greaterThanOrEqualToConstant: 70),
        ])
    }

    required init?(coder: NSCoder) { fatalError() }
}

// MARK: - Controller

final class ScreenCheck {
    /// What is being watched: a window (followed when it moves / resizes) or a fixed picked area.
    private enum Target { case window(CGWindowID), area(NSRect) }

    private let hotKeys = HotKeys()
    private var overlayPanel: NSPanel!
    private var overlay: OverlayView!
    private var badgePanel: NSPanel!
    private var badge: BadgeView!
    private var pickedArea: (rect: NSRect, at: Date)?
    private var hideTimer: Timer?
    private var lastResultID: String?
    private var live: Task<Void, Never>?
    private var liveGen = 0  // bumped on every start / stop, so a finished request from an old run is ignored
    private let openDetails: (String?) -> Void

    init(openDetails: @escaping (String?) -> Void) {
        self.openDetails = openDetails
        let ctrlOpt = controlKey | optionKey
        hotKeys.register(1, key: kVK_ANSI_F, mods: ctrlOpt) { [weak self] in self?.toggle() }
        hotKeys.register(2, key: kVK_ANSI_F, mods: ctrlOpt | shiftKey) { [weak self] in self?.startPicking() }
        installDebugHooks()
        trimOverlayLog()
    }

    private func panel(_ rect: NSRect, mouse: Bool) -> NSPanel {
        let p = NSPanel(contentRect: rect, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        p.isOpaque = false
        p.backgroundColor = .clear
        p.hasShadow = false
        p.level = .screenSaver
        p.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        p.ignoresMouseEvents = !mouse
        p.isReleasedWhenClosed = false
        p.hidesOnDeactivate = false
        p.becomesKeyOnlyIfNeeded = true
        return p
    }

    private func ensurePanels(on screen: NSScreen) {
        if overlayPanel == nil {
            overlayPanel = panel(screen.frame, mouse: false)
            overlay = OverlayView(frame: NSRect(origin: .zero, size: screen.frame.size))
            overlay.autoresizingMask = [.width, .height]
            overlayPanel.contentView = overlay
            badgePanel = panel(NSRect(x: 0, y: 0, width: 330, height: 92), mouse: true)
            badge = BadgeView(frame: NSRect(x: 0, y: 0, width: 330, height: 92))
            badgePanel.contentView = badge
            badge.details.target = self
            badge.details.action = #selector(detailsClicked)
            badge.close.target = self
            badge.close.action = #selector(closeClicked)
        }
        if overlayPanel.frame != screen.frame { overlayPanel.setFrame(screen.frame, display: true) }
    }

    private func screen(containing p: NSPoint) -> NSScreen {
        NSScreen.screens.first { NSMouseInRect(p, $0.frame, false) } ?? NSScreen.main ?? NSScreen.screens[0]
    }

    private func screen(for rect: NSRect) -> NSScreen {
        NSScreen.screens.max { $0.frame.intersection(rect).width * $0.frame.intersection(rect).height <
                               $1.frame.intersection(rect).width * $1.frame.intersection(rect).height } ?? NSScreen.screens[0]
    }

    // MARK: Entry points

    /// ⌃⌥F: start watching what's under the pointer, or stop if already watching.
    func toggle() {
        if live != nil { return hide() }
        checkAt(NSEvent.mouseLocation)
    }

    func checkUnderPointer() { if live == nil { checkAt(NSEvent.mouseLocation) } }

    private func checkAt(_ point: NSPoint) {
        if let pa = pickedArea, Date().timeIntervalSince(pa.at) < kAreaMemory, pa.rect.contains(point) {
            return start(.area(pa.rect), label: "Picked area")
        }
        guard let w = windowUnder(point) else {
            return show(message: "Nothing to check here", detail: "Point at a video or image, or press ⌃⌥⇧F and drag over it.")
        }
        start(.window(w.id), label: [w.owner, w.title].filter { !$0.isEmpty }.joined(separator: " — "))
    }

    func startPicking() {
        stopLive()
        let scr = screen(containing: NSEvent.mouseLocation)
        ensurePanels(on: scr)
        hideTimer?.invalidate()
        badgePanel.orderOut(nil)
        overlay.region = nil
        overlay.mode = .picking
        overlay.onPicked = { [weak self] r in
            guard let self else { return }
            NSCursor.pop()
            let global = r.offsetBy(dx: scr.frame.minX, dy: scr.frame.minY)
            self.pickedArea = (global, Date())
            self.start(.area(global), label: "Picked area")
        }
        overlayPanel.ignoresMouseEvents = false
        overlayPanel.orderFrontRegardless()
        NSCursor.crosshair.push()
        registerEsc()
    }

    @objc private func detailsClicked() {
        hide()
        openDetails(lastResultID)
    }

    @objc private func closeClicked() { hide() }

    private func registerEsc() {
        hotKeys.register(3, key: kVK_Escape, mods: 0) { [weak self] in self?.hide() }
    }

    private func stopLive() {
        liveGen += 1
        live?.cancel()
        live = nil
    }

    func hide() {
        if live != nil { overlayLogLine("stop") }
        stopLive()
        if overlay?.mode == .picking { NSCursor.pop() }
        hideTimer?.invalidate()
        hotKeys.unregister(3)  // give Esc back to other apps
        overlay?.mode = .idle
        overlay?.boxes = []
        overlayPanel?.ignoresMouseEvents = true
        overlayPanel?.orderOut(nil)
        badgePanel?.orderOut(nil)
    }

    // MARK: Showing state

    private func placeBadge(near rect: NSRect, screen scr: NSScreen) {
        let size = badgePanel.frame.size
        var origin = NSPoint(x: rect.minX + 10, y: rect.maxY - size.height - 10)
        origin.x = min(max(origin.x, scr.visibleFrame.minX + 8), scr.visibleFrame.maxX - size.width - 8)
        origin.y = min(max(origin.y, scr.visibleFrame.minY + 8), scr.visibleFrame.maxY - size.height - 8)
        if badgePanel.frame.origin != origin { badgePanel.setFrameOrigin(origin) }
        badgePanel.orderFrontRegardless()
    }

    private func show(message: String, detail: String, near rect: NSRect? = nil) {
        stopLive()
        let scr = rect.map { screen(for: $0) } ?? screen(containing: NSEvent.mouseLocation)
        ensurePanels(on: scr)
        overlay.mode = rect == nil ? .idle : .message
        badge.spinner.stopAnimation(nil)
        badge.score.stringValue = "!"
        badge.score.textColor = .systemYellow
        badge.title.stringValue = message
        badge.detail.stringValue = detail
        badge.details.isHidden = true
        placeBadge(near: rect ?? NSRect(x: scr.visibleFrame.midX - 165, y: scr.visibleFrame.maxY - 40, width: 330, height: 1), screen: scr)
        if rect != nil { overlayPanel.orderFrontRegardless() }
        registerEsc()
        scheduleHide(8)
        overlayLogLine("message: \(message) — \(detail)")
    }

    private func scheduleHide(_ s: TimeInterval) {
        hideTimer?.invalidate()
        hideTimer = Timer.scheduledTimer(withTimeInterval: s, repeats: false) { [weak self] _ in self?.hide() }
    }

    /// Move the overlay to wherever the target is now (the window may have moved, resized or changed screen).
    private func place(_ rect: NSRect) {
        let scr = screen(for: rect)
        ensurePanels(on: scr)
        overlay.region = rect.offsetBy(dx: -scr.frame.minX, dy: -scr.frame.minY)
        overlay.needsDisplay = true
        placeBadge(near: rect, screen: scr)
    }

    private func currentRect(_ t: Target) -> NSRect? {
        switch t {
        case .area(let r): return r
        case .window(let id):
            guard let r = windowRect(id) else { return nil }
            let scr = screen(for: r)
            let vis = r.intersection(scr.frame)
            return vis.width > 40 && vis.height > 40 ? vis : nil
        }
    }

    // MARK: Live capture + check

    private func start(_ target: Target, label: String) {
        guard #available(macOS 14.0, *) else {
            return show(message: "Needs macOS 14 or later", detail: "Screen capture for the AI check uses ScreenCaptureKit.")
        }
        stopLive()
        hideTimer?.invalidate()
        guard let rect = currentRect(target) else {
            return show(message: "Nothing to check here", detail: "That window isn't visible on screen.")
        }
        let session = "live-" + UUID().uuidString.prefix(8).lowercased()
        overlayLogLine("start \(session) target=\(target) label=\"\(label)\" rect=\(rect)")
        place(rect)
        overlay.grid = []
        overlay.boxes = []
        overlay.mode = .checking
        overlayPanel.ignoresMouseEvents = true
        overlayPanel.orderFrontRegardless()
        badge.score.stringValue = ""
        badge.spinner.startAnimation(nil)
        badge.title.stringValue = "Checking…"
        badge.detail.stringValue = label
        badge.details.isHidden = true
        registerEsc()
        liveGen += 1
        let gen = liveGen
        live = Task { [weak self] in await self?.loop(target, label: label, session: session, gen: gen) }
    }

    /// First check: a few frames over ~1.2 s. Then one frame per tick until stopped, following the target.
    @available(macOS 14.0, *)
    private func loop(_ target: Target, label: String, session: String, gen: Int) async {
        let started = Date()
        var tick = 0, failures = 0
        while !Task.isCancelled, Date().timeIntervalSince(started) < kLiveMax {
            guard let rect = await MainActor.run(body: { self.currentRect(target) }) else {
                await MainActor.run {
                    if self.liveGen == gen { self.show(message: "Stopped checking", detail: "The window closed, was minimised or moved off screen.") }
                }
                return
            }
            let t0 = Date()
            do {
                let frames = try await capture(rect, count: tick == 0 ? kFrames : 1)
                let r = try await send(frames, label: label, session: session)
                failures = 0
                let ms = Int(Date().timeIntervalSince(t0) * 1000)
                let regions = (r["regions"] as? [Any])?.count ?? 0
                overlayLogLine("tick \(tick) rect=\(rect) frames=\(frames.count) regions=\(regions) p=\(String(format: "%.3f", r["likelihood"] as? Double ?? -1)) \(ms)ms")
                await MainActor.run {
                    guard self.liveGen == gen else { return }
                    self.showResult(r, rect: rect)
                }
            } catch {
                if Task.isCancelled { return }
                let ns = error as NSError
                overlayLogLine("tick \(tick) error: \(ns.domain) \(ns.code) \(ns.localizedDescription)")
                let denied = ns.domain == SCStreamErrorDomain && ns.code == SCStreamError.userDeclined.rawValue
                failures += 1
                if denied || tick == 0 || failures >= 3 {
                    await MainActor.run {
                        guard self.liveGen == gen else { return }
                        if denied || !CGPreflightScreenCaptureAccess() {
                            CGRequestScreenCaptureAccess()
                            self.show(message: "Allow Screen Recording",
                                      detail: "System Settings → Privacy & Security → Screen & System Audio Recording: turn on FID Lab, then quit and reopen it.")
                        } else {
                            self.show(message: "Couldn't check this", detail: ns.localizedDescription, near: rect)
                        }
                    }
                    return
                }
            }
            tick += 1
            try? await Task.sleep(nanoseconds: UInt64(kLiveGap * 1e9))
        }
        await MainActor.run { if self.liveGen == gen { self.hide() } }
    }

    @available(macOS 14.0, *)
    private func capture(_ rect: NSRect, count: Int, includeSelf: Bool = false) async throws -> [Data] {
        let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
        let cg = toCG(rect)
        guard let display = content.displays.max(by: { $0.frame.intersection(cg).width * $0.frame.intersection(cg).height <
                                                         $1.frame.intersection(cg).width * $1.frame.intersection(cg).height }),
              display.frame.intersects(cg) else {
            throw NSError(domain: "FIDLab", code: 10, userInfo: [NSLocalizedDescriptionKey: "That area isn't on a display."])
        }
        let mine = includeSelf ? [] : content.applications.filter { $0.processID == ProcessInfo.processInfo.processIdentifier }
        let filter = SCContentFilter(display: display, excludingApplications: mine, exceptingWindows: [])
        let cfg = SCStreamConfiguration()
        let local = cg.intersection(display.frame).offsetBy(dx: -display.frame.minX, dy: -display.frame.minY)
        let scale = CGFloat(filter.pointPixelScale)
        let px = CGSize(width: local.width * scale, height: local.height * scale)
        let fit = min(1, kMaxSide / max(px.width, px.height))
        cfg.sourceRect = local
        cfg.width = max(1, Int(px.width * fit))
        cfg.height = max(1, Int(px.height * fit))
        cfg.showsCursor = false
        cfg.scalesToFit = true
        var out: [Data] = []
        for i in 0..<count {
            if i > 0 { try await Task.sleep(nanoseconds: UInt64(kFrameGap * 1e9)) }
            let img = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: cfg)
            guard let png = NSBitmapImageRep(cgImage: img).representation(using: .png, properties: [:]) else { continue }
            out.append(png)
        }
        if out.isEmpty { throw NSError(domain: "FIDLab", code: 11, userInfo: [NSLocalizedDescriptionKey: "Screen capture returned no frames."]) }
        return out
    }

    private func send(_ frames: [Data], label: String, session: String) async throws -> [String: Any] {
        var req = URLRequest(url: baseURL.appendingPathComponent("api/aicheck/check"))
        req.httpMethod = "POST"
        req.timeoutInterval = 60
        let boundary = "fidlab-\(UUID().uuidString)"
        req.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        var body = Data()
        func field(_ name: String, _ value: String) {
            body.append("--\(boundary)\r\nContent-Disposition: form-data; name=\"\(name)\"\r\n\r\n\(value)\r\n".data(using: .utf8)!)
        }
        for (i, f) in frames.enumerated() {
            body.append("--\(boundary)\r\nContent-Disposition: form-data; name=\"frames\"; filename=\"frame\(i).png\"\r\nContent-Type: image/png\r\n\r\n".data(using: .utf8)!)
            body.append(f)
            body.append("\r\n".data(using: .utf8)!)
        }
        field("source", "screen")
        field("label", label)
        field("session", session)
        body.append("--\(boundary)--\r\n".data(using: .utf8)!)
        req.httpBody = body
        let (data, resp) = try await URLSession.shared.data(for: req)
        let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] ?? [:]
        guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else {
            let msg = json["detail"] as? String ?? "FID Lab's server isn't answering. Is the app still starting?"
            throw NSError(domain: "FIDLab", code: 12, userInfo: [NSLocalizedDescriptionKey: msg])
        }
        return json
    }

    private func showResult(_ r: [String: Any], rect: NSRect) {
        let p = r["likelihood"] as? Double ?? 0
        lastResultID = r["id"] as? String
        place(rect)  // boxes are fractions of the frame that was captured, so draw them on that rect
        overlay.grid = r["grid"] as? [[Double]] ?? []
        let regions = r["regions"] as? [[String: Any]] ?? []
        overlay.boxes = regions.compactMap { reg in
            guard let b = reg["box"] as? [Double], let q = reg["likelihood"] as? Double else { return nil }
            return (b, q)
        }
        overlay.mode = .result
        overlay.needsDisplay = true
        badge.spinner.stopAnimation(nil)
        badge.score.stringValue = "\(Int((p * 100).rounded()))%"
        badge.score.textColor = verdictColor(p)
        badge.title.stringValue = regions.isEmpty ? (r["verdict"] as? String ?? "") : (r["summary"] as? String ?? "")
        badge.detail.stringValue = (regions.isEmpty ? "Chance it's AI-made." : "Each box is one picture, with its own chance of being AI-made.")
            + " Live: updates as the screen changes. ⌃⌥F or Esc to stop."
        badge.details.isHidden = false
    }

    // MARK: Debug hooks (only while data/overlay.debug exists)

    private func installDebugHooks() {
        let dnc = DistributedNotificationCenter.default()
        let enabled = { FileManager.default.fileExists(atPath: debugFlag.path) }
        dnc.addObserver(forName: Notification.Name("local.fidlab.overlay.check"), object: nil, queue: .main) { [weak self] n in
            guard enabled(), let self else { return }
            let info = n.userInfo ?? [:]
            overlayLogLine("debug check \(info)")
            if let owner = info["owner"] as? String,
               let w = otherWindows().filter({ $0.owner == owner }).max(by: { $0.rect.width * $0.rect.height < $1.rect.width * $1.rect.height }) {
                self.start(.window(w.id), label: [w.owner, w.title].filter { !$0.isEmpty }.joined(separator: " — "))
            } else if let x = (info["x"] as? NSString)?.doubleValue, let y = (info["y"] as? NSString)?.doubleValue {
                self.checkAt(NSPoint(x: x, y: y))
            } else {
                self.checkAt(NSEvent.mouseLocation)
            }
        }
        dnc.addObserver(forName: Notification.Name("local.fidlab.overlay.stop"), object: nil, queue: .main) { [weak self] _ in
            if enabled() { self?.hide() }
        }
        dnc.addObserver(forName: Notification.Name("local.fidlab.overlay.snapshot"), object: nil, queue: .main) { [weak self] _ in
            guard enabled(), let self, #available(macOS 14.0, *) else { return }
            let scr = self.overlayPanel?.screen ?? NSScreen.main ?? NSScreen.screens[0]
            Task {
                do {
                    let png = try await self.capture(scr.frame, count: 1, includeSelf: true)[0]
                    try png.write(to: projectDir.appendingPathComponent("data/overlay_snapshot.png"))
                    overlayLogLine("snapshot saved")
                } catch { overlayLogLine("snapshot error: \(error.localizedDescription)") }
            }
        }
    }
}

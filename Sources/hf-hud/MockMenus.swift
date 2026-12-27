import AppKit
import HFCore
import HFSim
import HFUI
import simd

/// The menus in a window outside the screen, with mock data and real events.
@MainActor
final class MenuStage {
  let model: AppModel
  private(set) var sent: [AppModel.Command] = []
  private let window: NSWindow
  private let host: MenuHost
  private var events = 0

  private final class KeyWindow: NSWindow { override var canBecomeKey: Bool { true } }

  static let states = ["loading", "loadingError", "mainMenu", "skins", "solo", "lan", "lanHelp", "lanGames", "lanDenied", "lanJoining", "lobbyHost", "lobbyGuest", "lobbyFull",
                       "settingsGraphics", "settingsControls", "settingsSound", "settingsDisplay", "credits", "paused", "pausedShared", "won", "lost", "lostShared",
                       "quit", "error", "notice"]

  init(size: SIMD2<Float>, settings: GameSettings) {
    NSApplication.shared.setActivationPolicy(.accessory)
    model = AppModel(preview: settings)
    host = MenuHost(model: model)
    window = KeyWindow(contentRect: NSRect(x: -9000, y: -9000, width: CGFloat(size.x), height: CGFloat(size.y)), styleMask: [.borderless], backing: .buffered, defer: false)
    let root = NSView(frame: NSRect(x: 0, y: 0, width: CGFloat(size.x), height: CGFloat(size.y)))
    host.frame = root.bounds
    host.autoresizingMask = [.width, .height]
    root.addSubview(host)
    window.isOpaque = false
    window.backgroundColor = .clear
    window.acceptsMouseMovedEvents = true
    window.contentView = root
    model.command = { [weak self] in self?.sent.append($0) }
    model.roster = MockRoster.load()
  }

  func close() { window.orderOut(nil) }

  /// Lets SwiftUI and its animations run.
  func spin(_ seconds: Double) {
    let end = Date(timeIntervalSinceNow: seconds)
    while Date() < end {
      if let e = NSApp.nextEvent(matching: .any, until: Date(timeIntervalSinceNow: 0.01), inMode: .default, dequeue: true) { NSApp.sendEvent(e) }
    }
  }

  func show(_ state: String) throws {
    let m = model
    m.loadingProgress = 0.62
    m.loadingMessage = "Raising 41 buildings"
    var shots = 0
    func open(_ s: AppModel.Screen) { m.screen = s; if !window.isVisible { window.orderFrontRegardless() }; spin(0.35); shots += 1 }
    let host = [LobbyPlayer(id: PlayerID(rawValue: 0), name: "Frosty Phil", skin: "hockey", isHost: true, isLocal: true)]
    let guests = ["Maya", "Tobias R.", "Priya", "Co-op Carl", "Zoë", "Ansel", "Dana from Snell", "The Real Paul H."].enumerated().map { i, n in
      LobbyPlayer(id: PlayerID(rawValue: UInt16(i + 1)), name: n, skin: m.roster[(i * 3 + 2) % m.roster.count].id, isHost: false, isLocal: false)
    }
    func lobby(_ mine: Bool, _ n: Int) -> Lobby {
      var l = Lobby()
      l.isHost = mine
      l.players = Array((host + guests + guests.map { LobbyPlayer(id: PlayerID(rawValue: $0.id.rawValue + 20), name: $0.name + " II", skin: $0.skin, isHost: false, isLocal: false) }).prefix(n))
      if !mine { l.players = l.players.enumerated().map { i, p in LobbyPlayer(id: p.id, name: p.name, skin: p.skin, isHost: i == 1, isLocal: i == 0) } }
      l.hostName = mine ? "Frosty Phil" : "Maya"
      l.season = .snowDay
      l.dayTime = .night
      return l
    }
    func result(_ place: Int, _ won: Bool) -> MatchResults {
      MatchResults(placement: place, totalPlayers: 40, eliminations: won ? 7 : 3, damage: won ? 1284 : 412, survivedSeconds: won ? 1042 : 611, winnerName: won ? "Frosty Phil" : "Dana from Snell", won: won)
    }

    switch state {
    case "loading": open(.loading)
    case "loadingError": m.errorMessage = "The campus could not be loaded. The file Assets/world/campus.json is missing."; open(.loading)
    case "mainMenu": open(.mainMenu)
    case "skins": open(.skins)
    case "solo": open(.solo)
    case "lan": open(.lan)
    case "lanHelp": open(.lan); spin(5.2)
    case "lanGames", "lanJoining":
      m.lanGames = [("Maya", 5, 16, false), ("Tobias R.", 3, 16, true), ("Common Room 3B", 16, 16, false), ("Old Mac in the Lab", 1, 16, false)].enumerated().map { i, g in
        var x = LANGame(id: "\(i)", hostName: g.0, players: g.1, capacity: g.2, inProgress: g.3); x.isCompatible = i != 3; return x
      }
      open(.lan)
      if state == "lanJoining" { m.lanState = .joining("Maya"); spin(0.3) }
    case "lanDenied": m.lanState = .notPermitted; open(.lan)
    case "lobbyHost": m.lobby = lobby(true, 5); open(.lobby)
    case "lobbyGuest": m.lobby = lobby(false, 6); open(.lobby)
    case "lobbyFull": m.lobby = lobby(true, 16); open(.lobby)
    case "settingsGraphics": open(.settings)
    case "settingsControls": open(.settings); key(14)
    case "settingsSound": open(.settings); key(14); key(14)
    case "settingsDisplay": open(.settings); key(14); key(14); key(14)
    case "credits": open(.credits)
    case "paused": open(.paused)
    case "pausedShared": m.lobby = lobby(false, 4); open(.paused)
    case "won": m.results = result(1, true); open(.results)
    case "lost": m.results = result(8, false); open(.results)
    case "lostShared": m.lobby = lobby(false, 4); m.results = result(23, false); open(.results)
    case "quit": open(.mainMenu); key(53)
    case "error": m.errorMessage = "The connection to the host is gone. That Mac may have quit the game, gone to sleep or left the network."; open(.mainMenu)
    case "notice": m.notice = "Connection to the host interrupted. Trying again..."; open(.inGame)
    default: throw ToolError("unknown menu state \(state)")
    }
    spin(0.25)
  }

  // MARK: Events

  func key(_ code: UInt16, shift: Bool = false) {
    for t in [NSEvent.EventType.keyDown, .keyUp] {
      if let e = NSEvent.keyEvent(with: t, location: .zero, modifierFlags: shift ? .shift : [], timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: window.windowNumber,
                                  context: nil, characters: "", charactersIgnoringModifiers: "", isARepeat: false, keyCode: code) { NSApp.postEvent(e, atStart: false) }
    }
    spin(0.3)
  }

  /// A point from the upper left corner of the window.
  func click(_ x: CGFloat, _ y: CGFloat) {
    move(x, y)
    mouse(.leftMouseDown, x, y); spin(0.06)
    mouse(.leftMouseUp, x, y); spin(0.3)
  }

  func move(_ x: CGFloat, _ y: CGFloat) { mouse(.mouseMoved, x, y); spin(0.12) }

  func mouse(_ t: NSEvent.EventType, _ x: CGFloat, _ y: CGFloat) {
    events += 1
    let p = NSPoint(x: x, y: window.frame.height - y)
    if let e = NSEvent.mouseEvent(with: t, location: p, modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: window.windowNumber, context: nil,
                                  eventNumber: events, clickCount: t == .mouseMoved ? 0 : 1, pressure: t == .leftMouseDown ? 1 : 0) { NSApp.postEvent(e, atStart: false) }
  }

  /// Everything that VoiceOver would find, with its frame from the upper left corner of the window. That is also how the
  /// checks find the controls.
  func elements() -> [(label: String, value: String, frame: CGRect)] {
    var out: [(label: String, value: String, frame: CGRect)] = []
    // SwiftUI's elements answer to the selectors of NSAccessibility without declaring the protocol.
    func walk(_ o: NSObject, _ depth: Int) {
      func read<T>(_ name: String) -> T? { o.responds(to: Selector((name))) ? o.value(forKey: name) as? T : nil }
      if let l: String = read("accessibilityLabel"), !l.isEmpty, let f: NSValue = read("accessibilityFrame") {
        let v: Any? = read("accessibilityValue"), r = f.rectValue
        out.append((l, v.map { "\($0)" } ?? "", CGRect(x: r.minX - window.frame.minX, y: window.frame.maxY - r.maxY, width: r.width, height: r.height)))
      }
      if depth < 40, let c: [Any] = read("accessibilityChildren") { for case let n as NSObject in c { walk(n, depth + 1) } }
    }
    // SwiftUI builds the elements only for somebody who listens.
    NSApp.setValue(true, forKey: "accessibilityEnhancedUserInterface")
    walk(host, 0)
    return out
  }

  func click(_ label: String) throws {
    guard let e = elements().first(where: { $0.label == label }) else { throw ToolError("no control called \(label) on \(model.screen)") }
    click(e.frame.midX, e.frame.midY)
  }

  // MARK: Picture

  /// The menus alone, with transparency.
  func picture(scale: Float) throws -> CGImage {
    let v = window.contentView!, b = v.bounds
    guard let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: Int(b.width * CGFloat(scale)), pixelsHigh: Int(b.height * CGFloat(scale)), bitsPerSample: 8, samplesPerPixel: 4,
                                     hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)?.retagging(with: .sRGB) else { throw ToolError("no bitmap") }
    rep.size = b.size
    v.cacheDisplay(in: b, to: rep)
    guard let i = rep.cgImage else { throw ToolError("no picture") }
    return i
  }

  func picture(over back: CGImage, scale: Float) throws -> CGImage {
    let i = try picture(scale: scale), c = Offscreen.bitmap(i.width, i.height), r = CGRect(x: 0, y: 0, width: i.width, height: i.height)
    c.interpolationQuality = .high
    let k = max(r.width / CGFloat(back.width), r.height / CGFloat(back.height)), w = CGFloat(back.width) * k, h = CGFloat(back.height) * k
    c.draw(back, in: CGRect(x: (r.width - w) / 2, y: (r.height - h) / 2, width: w, height: h))
    c.draw(i, in: r)
    return c.makeImage()!
  }
}

enum MockRoster {
  /// The real roster if it has been built, otherwise one with the same kind of entries.
  static func load() -> [SkinDef] {
    if let d = try? Data(contentsOf: AssetLocator.asset("characters/roster.json")), let r = try? JSONDecoder().decode([SkinDef].self, from: d), !r.isEmpty { return r }
    let all: [(String, String, String, String, UInt32)] = [
      ("husky", "Snow Dog", "Mascot without a contract", "Ran on the ice during warm-up once and was never asked to leave.", 0xD7DEE6),
      ("hockey", "Third Liner", "Hockey team", "Eleven minutes of ice time a game. Makes every one of them count.", 0xC8102E),
      ("president", "President Aoun", "Office of the President", "Knows every building by its first name. Leads from the front, scarf included.", 0xA4804A),
      ("science", "Peer Reviewed", "College of Science", "Controls for every variable except the one sprinting at him.", 0xFFD23F),
      ("engineering", "Load Bearing", "College of Engineering", "She built the cover you’re hiding behind. She can also un-build it.", 0xF26A1B),
      ("khoury", "Merge Conflict", "Khoury College of Computer Sciences", "It worked on her machine. Now it has to work in the final circle.", 0x4A55E8),
      ("bouve", "On Rounds", "Bouvé College of Health Sciences", "Patches up the whole squad and still makes his 7 a.m. clinical.", 0x17B3A6),
      ("business", "Elevator Pitch", "D’Amore-McKim School of Business", "Has thirty seconds and a plan. Usually needs twenty.", 0xCFAF80),
      ("camd", "Final Crit", "College of Arts, Media and Design", "Thinks your camouflage lacks intention.", 0xD6337C),
      ("cssh", "Primary Source", "College of Social Sciences and Humanities", "Was there, wrote it down, and will quote you.", 0x2F6B45),
      ("cps", "Second Shift", "College of Professional Studies", "Finished a full day of work before you woke up.", 0x9AD4F5),
      ("law", "Moot Point", "School of Law", "Objects to being shot at. Will be overruled.", 0x4F2380),
      ("mills", "Coast to Coast", "Mills College at Northeastern", "Flew in from Oakland and packed exactly one warm layer.", 0x6E8FB5),
    ]
    func f(_ x: UInt32) -> Float { let v = Float(x & 255) / 255; return v <= 0.04045 ? v / 12.92 : powf((v + 0.055) / 1.055, 2.4) }
    let json = all.map { ["id": $0.0, "name": $0.1, "subtitle": $0.2, "bio": $0.3, "mesh": $0.0, "accent": [f($0.4 >> 16), f($0.4 >> 8), f($0.4)]] as [String: Any] }
    guard let d = try? JSONSerialization.data(withJSONObject: json), let r = try? JSONDecoder().decode([SkinDef].self, from: d) else { return [] }
    return r
  }
}

import Foundation
import HFCore
import HFRender
import HFSim
import HFUI
import simd

enum Checks {
  /// HFUI measures text by itself. This compares its widths with what the renderer draws.
  static func typefaces() throws {
    let gpu = try Offscreen(), text = HUDText()
    let words = ["Centennial Common", "SENT ON CO-OP", "1:24", "Bouvé · 40/96", "Nor’easter", "8am Lab", "DAMAGE", "Łukasz Ñandú", "同济 Привет", "Go 🐾"]
    var worst: Float = 0, count = 0
    for font in [HUDFont.regular, .medium, .bold, .heavy, .mono] {
      for size in [Float(11), 11.5, 12, 13, 14, 16, 18, 21, 26, 34, 72, 128] {
        for w in words {
          let a = text.width(w, size, font), b = gpu.hud.textWidth(w, size: size, font: font, scale: 2)
          worst = max(worst, abs(a - b) / size)
          count += 1
          if abs(a - b) > 0.02 * size { print("differs: \(w) \(font) \(size): layout \(a), renderer \(b)") }
        }
      }
    }
    print("\(count) texts measured, largest difference \(worst) em")
    if worst > 0.02 { throw ToolError("HUDText and HUDTypeface do not agree") }
  }

  /// Uses every screen like a player, first with the keys and then with the pointer.
  @MainActor static func menus() throws {
    var failures = 0, count = 0
    func check(_ ok: Bool, _ what: String) { count += 1; if !ok { failures += 1; print("wrong: \(what)") } }
    let (up, down, left, right, enter, esc) = (UInt16(126), UInt16(125), UInt16(123), UInt16(124), UInt16(36), UInt16(53))
    /// Runs one state of the menus.
    func on(_ state: String, _ settings: GameSettings = GameSettings(), _ body: (MenuStage, AppModel) throws -> Void) throws {
      let s = MenuStage(size: SIMD2(1512, 982), settings: settings)
      try s.show(state)
      try body(s, s.model)
      s.close()
    }

    try on("mainMenu") { s, m in
      s.key(enter); check(m.screen == .solo, "Return opens the first entry")
      s.key(esc); check(m.screen == .mainMenu, "Escape goes back")
      s.key(down); s.key(enter); check(m.screen == .lan && s.sent.contains(.browseLAN), "the LAN screen starts the search")
      s.key(esc); check(m.screen == .mainMenu && s.sent.contains(.stopBrowsingLAN), "leaving it ends the search")
      s.key(down); s.key(enter); check(m.screen == .skins, "the focus is remembered in the main menu")
      let first = m.settings.skin
      s.key(right); check(m.settings.skin != first, "right shows the next character")
      s.key(left); check(m.settings.skin == first, "left shows the previous one")
      s.key(enter); check(m.screen == .mainMenu, "Return chooses the character")
      s.key(up); s.key(up); s.key(up); s.key(enter); check(m.screen == .mainMenu, "above the first entry comes the last one, which asks")
      s.key(enter); check(!s.sent.contains(.quit), "the answer in focus is to stay")
      s.key(enter); s.key(left); s.key(enter); check(s.sent.contains(.quit), "Quit quits")
    }
    try on("solo") { s, m in
      s.key(up); s.key(right); check(m.settings.dayTime == .night, "right changes the time of day")
      s.key(up); s.key(right); check(m.settings.season == .winter, "right changes the season")
      s.key(up); s.key(right); check(m.settings.botSkill == 0.75, "right changes the bots")
      s.key(up); s.key(left); s.key(left); check(m.settings.matchPlayers == 30, "left takes players away")
      for _ in 0..<4 { s.key(down) }
      s.key(enter); check(s.sent.contains(.startSolo(players: 30, botSkill: 0.75)), "Return starts the match")
    }
    try on("lanGames") { s, m in
      let g = m.lanGames[0]
      s.key(left); s.key(enter)
      check(s.sent.contains { if case .joinLAN = $0 { true } else { false } }, "Return joins a match")
      if case .joining = m.lanState {} else { check(false, "the screen shows that it is joining") }
      s.key(esc); check(m.lanState == .searching && s.sent.last == .leave && m.screen == .lan, "Escape cancels")
      try s.click("\(g.hostName), Waiting in the lobby"); check(s.sent.last == .joinLAN(g), "a click joins")
      try s.click("Cancel"); check(s.sent.last { if case .sound = $0 { false } else { true } } == .leave, "a click cancels")
      try s.click("Open a lobby"); check(s.sent.last == .hostLAN(players: 40, botSkill: 0.5), "a click hosts")
    }
    try on("lobbyHost") { s, m in
      for _ in 0..<4 { s.key(up) }
      for _ in 0..<9 { s.key(left) }
      check(m.lobby?.totalPlayers == 10 && s.sent.contains(.lobbySettings(players: 10, botSkill: 0.5)), "the host sets the number of players")
      s.key(down); s.key(right); check(s.sent.contains(.lobbySettings(players: 10, botSkill: 0.75)), "the host sets the bots")
      s.key(esc); s.key(esc); check(!s.sent.contains(.leave), "Escape twice changes nothing")
      try s.click("Start the match"); check(s.sent.last == .startLobbyMatch, "a click starts the match")
      s.key(esc); s.key(left); s.key(enter); check(s.sent.contains(.leave), "the host can close the lobby")
    }
    try on("settingsControls") { s, m in
      let now = { m.settings.bindings }
      try s.click("Reload"); s.key(14)
      check(now()[.reload] == 14 && now()[.interact] == 15, "a key that is taken is swapped")
      try s.click("Reload"); s.key(esc); check(now()[.reload] == 14 && m.screen == .settings, "Escape keeps the key")
      try s.click("Reload"); s.key(57); check(now()[.reload] == 14, "Caps Lock is refused"); s.key(17); check(now()[.reload] == 17, "the next key is taken")
      check(m.settings.conflicts.isEmpty, "no key is used twice")
      s.key(12); s.key(down); s.key(right); check(m.settings.graphics != GraphicsSettings(), "the arrows change the quality")
      s.key(14); s.key(down); s.key(right); check(m.settings.mouseSensitivity > 1.04, "the arrows move a slider")
      s.key(esc); check(m.screen == .mainMenu, "Escape leaves the settings")
    }
    try on("paused") { s, m in
      s.key(down); s.key(enter); s.key(esc); check(m.screen == .paused, "the settings lead back to the pause")
      s.key(down); s.key(enter); s.key(left); s.key(enter); check(s.sent.contains(.leave), "leaving asks first")
      s.key(esc); check(s.sent.last == .resume, "Escape goes on with the match")
    }
    try on("won") { s, _ in s.key(enter); check(s.sent.last == .startSolo(players: 40, botSkill: 0.5), "Return plays again") }
    try on("lostShared") { s, m in s.key(enter); check(m.screen == .lobby, "after a LAN match it goes back to the lobby") }
    try on("quit") { s, m in
      m.errorMessage = "Something else."
      s.spin(0.2); s.key(enter); s.spin(0.2)
      check(s.elements().contains { $0.label.contains("Something else.") }, "an error waits for the question before it")
      s.key(enter); check(m.errorMessage == nil && m.screen == .mainMenu, "Return closes the error")
      m.screen = .inGame; s.spin(0.2)
      s.key(esc); s.key(enter); check(m.screen == .inGame && !s.sent.contains(.resume), "during play the keys belong to the game")
    }
    print("\(count) checks of the menus, \(failures) wrong")
    if failures > 0 { throw ToolError("the menus do not work as expected") }
  }

  /// CPU time of layout and preparation, and GPU time, for every state. Medians over 100 frames.
  static func bench(size: SIMD2<Float>, scale: Float) throws {
    let gpu = try Offscreen(), campus = MockCampus.load()
    if let m = campus.minimap { gpu.hud.setImage(m, named: "minimap") }
    try MockItems.add(to: gpu.hud)
    gpu.hud.waitForImages()
    let w = Int(size.x * scale), h = Int(size.y * scale), t = try gpu.target(w, h, nil)
    func median(_ v: [Double]) -> String { let s = v.sorted(); return String(format: "%6.3f", s[s.count / 2]) }
    func peak(_ v: [Double]) -> String { String(format: "%6.3f", v.max() ?? 0) }
    print("\(w)x\(h), milliseconds         layout  prepare      GPU   first frame  quads")
    var warm = 0.0
    for name in MockMatch.states {
      let layout = HUDLayout(), settings = GameSettings()
      gpu.hud.prepare(layout.warmUp(size: size, settings: settings), width: w, height: h)
      warm = max(warm, gpu.hud.prepareMilliseconds)
      let frames = try MockMatch.scene(name, size: size, campus: campus.manifest, settings: settings)
      var list = HUDDrawList(), a: [Double] = [], b: [Double] = [], g: [Double] = [], first = 0.0
      for i in 0..<160 {
        let t0 = DispatchTime.now().uptimeNanoseconds
        layout.draw(frames[min(i, frames.count - 1)], into: &list)
        let t1 = DispatchTime.now().uptimeNanoseconds
        let time = try gpu.draw(list, to: t, times: i < 60 ? 1 : 24)
        let cpu = Double(t1 - t0) * 1e-6
        if i == 0 { first = cpu + gpu.hud.prepareMilliseconds }
        if i >= 60 { a.append(cpu); b.append(gpu.hud.prepareMilliseconds); g.append(time) }
      }
      print("\(name.padding(toLength: 22, withPad: " ", startingAt: 0))  \(median(a))  \(median(b))  \(median(g))        \(peak([first]))   \(gpu.hud.instanceCount)")
    }
    print(String(format: "warm-up while loading: %.1f ms", warm))
  }
}

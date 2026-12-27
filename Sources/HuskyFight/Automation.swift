import AppKit
import Foundation
import HFCore
import HFRender
import HFSim
import HFUI
import simd

/// Line-based control socket for testing. Only runs when the app is started with --automation <socket path>.
/// Client: Tools/hfctl.py
final class AutomationServer: @unchecked Sendable {
  private let path: String
  private let loop: GameLoop
  private let input: InputState
  private let model: AppModel
  private var listener: Int32 = -1

  @MainActor
  init?(path: String, loop: GameLoop, input: InputState, model: AppModel) {
    self.path = path
    self.loop = loop
    self.input = input
    self.model = model
    unlink(path)
    listener = socket(AF_UNIX, SOCK_STREAM, 0)
    var a = sockaddr_un()
    a.sun_family = sa_family_t(AF_UNIX)
    guard listener >= 0, path.utf8.count < MemoryLayout.size(ofValue: a.sun_path) else { return nil }
    withUnsafeMutableBytes(of: &a.sun_path) { $0.copyBytes(from: Array(path.utf8)) }
    let bound = withUnsafePointer(to: &a) { p in
      p.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(listener, $0, socklen_t(MemoryLayout<sockaddr_un>.size)) }
    }
    guard bound == 0, chmod(path, 0o600) == 0, listen(listener, 4) == 0 else { close(listener); return nil }
    let t = Thread { [self] in serve() }
    t.name = "HuskyFight.automation"
    t.start()
  }

  func stop() { close(listener); unlink(path) }

  private func serve() {
    while true {
      let c = accept(listener, nil, nil)
      if c < 0 { return }
      var on: Int32 = 1
      setsockopt(c, SOL_SOCKET, SO_NOSIGPIPE, &on, socklen_t(MemoryLayout<Int32>.size))
      let f = FileHandle(fileDescriptor: c, closeOnDealloc: true)
      var pending = Data()
      while true {
        let d = f.availableData
        if d.isEmpty { break }
        pending.append(d)
        while let nl = pending.firstIndex(of: 10) {
          let line = String(decoding: pending[pending.startIndex..<nl], as: UTF8.self)
          pending.removeSubrange(pending.startIndex...nl)
          let reply = handle(line.split(separator: " ").map(String.init))
          try? f.write(contentsOf: Data((reply + "\n").utf8))
        }
      }
    }
  }

  private func handle(_ w: [String]) -> String {
    switch w.first {
    case "ping": return "ok"
    case "wait": Thread.sleep(forTimeInterval: Double(w.dropFirst().first ?? "0") ?? 0); return "ok"
    case "key":
      guard w.count == 3, let code = UInt16(w[1]) else { return "error: key <code> down|up" }
      input.update { if w[2] == "down" { $0.keys.insert(code); $0.pressed.insert(code) } else { $0.keys.remove(code) } }
      return "ok"
    case "mouse":
      guard w.count == 3, let x = Float(w[1]), let y = Float(w[2]) else { return "error: mouse <dx> <dy>" }
      input.update { $0.mouseDelta += SIMD2(x, y) }
      return "ok"
    case "button":
      guard w.count == 3 else { return "error: button left|right down|up" }
      input.update { if w[1] == "left" { $0.left = w[2] == "down" } else { $0.right = w[2] == "down" } }
      return "ok"
    case "screenshot":
      guard w.count == 2 else { return "error: screenshot <path>" }
      let done = DispatchSemaphore(value: 0), url = URL(fileURLWithPath: w[1])
      loop.perform { [loop] in loop.renderer.capture(to: url) { _ in done.signal() } }
      return done.wait(timeout: .now() + 10) == .success ? "ok" : "error: timed out"
    case "costs": return onGame { $0.costs.summary }
    case "stats":
      return onGame { l in
        let i = l.intervals.suffix(240).sorted()
        guard !i.isEmpty, let d = try? JSONEncoder().encode(l.renderer.stats) else { return "error: no frames yet" }
        let mean = i.reduce(0, +) / Double(i.count)
        return String(format: "fps %.1f median_ms %.2f p99_ms %.2f ", 1000 / mean, i[i.count / 2], i[min(i.count - 1, i.count * 99 / 100)]) + String(decoding: d, as: UTF8.self)
          + " limits \(l.renderer.limits) strays \(l.strays) repeats \(l.repeats) crowded \(l.renderer.crowded) " + String(format: "shown %.1f lost %d waits %.1f to %.1f ahead %.1f composed %@ jams %d slips %d", l.queue.rate, l.queue.lost, l.queue.waits.lowerBound, l.queue.waits.upperBound, l.queue.ahead, l.queue.composed ? "yes" : "no", l.queue.jams, l.queue.slips)
      }
    // From now on `stats` also has the GPU time of each pass. Measuring takes some of it itself.
    case "passes": return onGame { $0.renderer.detailedTimings = w.last == "on"; return "ok" }
    case "screen":
      let names: [String: AppModel.Screen] = ["mainMenu": .mainMenu, "skins": .skins, "solo": .solo, "lan": .lan, "lobby": .lobby, "settings": .settings,
                                              "credits": .credits, "inGame": .inGame, "paused": .paused, "results": .results]
      guard w.count == 2, let s = names[w[1]] else { return "screen " + onMain { "\($0.screen) \($0.loadingProgress) \($0.errorMessage ?? "")" } }
      return onMain { $0.screen = s; return "ok" }
    case "solo":
      let n = w.count > 1 ? Int(w[1]) ?? 40 : 40, k = w.count > 2 ? Float(w[2]) ?? 0.5 : 0.5
      return onMain { $0.send(.startSolo(players: n, botSkill: k)); return "ok" }
    // Matches on the local network, with one copy of the game for each player.
    case "name":
      guard w.count > 1 else { return "error: name <name>" }
      return onMain { $0.settings.playerName = w.dropFirst().joined(separator: " "); return "ok" }
    case "host":
      let n = w.count > 1 ? Int(w[1]) ?? 40 : 40, k = w.count > 2 ? Float(w[2]) ?? 0.5 : 0.5
      return onMain { $0.send(.hostLAN(players: n, botSkill: k)); return "ok" }
    case "games": return onMain { m in "\(m.lanState)" + m.lanGames.map { " | \($0.hostName) \($0.players)/\($0.capacity)\($0.inProgress ? " playing" : "")\($0.isCompatible ? "" : " other version")" }.joined() }
    case "join":
      return onMain { m in
        let name = w.dropFirst().joined(separator: " ")
        guard let g = m.lanGames.first(where: { name.isEmpty || $0.hostName == name }) else { return "error: no such match, open the screen \"lan\" first and wait" }
        m.send(.joinLAN(g))
        return "ok"
      }
    case "lobby": return onMain { m in m.lobby.map { l in "\(l.isHost ? "host" : "guest") of \(l.hostName), \(l.totalPlayers) players:" + l.players.map { " \($0.name) (\($0.skin))" }.joined() } ?? "no lobby \(m.errorMessage ?? "")" }
    case "begin": return onMain { $0.send(.startLobbyMatch); return "ok" }
    case "leave": return onMain { $0.send(.leave); return "ok" }
    case "players":
      return onGame { l in
        guard let s = l.currentState else { return "no match" }
        return "tick \(s.tick)" + s.players.map { String(format: " | %d %@ %.1f %.1f %.1f %@ %.0f", $0.id.rawValue, $0.name, $0.position.x, $0.position.y, $0.position.z, "\($0.mode)", $0.health) }.joined()
      }
    case "skin":
      guard w.count == 2 else { return "error: skin <id>" }
      return onMain { $0.settings.skin = w[1]; return "ok" }
    case "set":
      // set season winter | set dayTime night | set upscaler native | set scale 2 | set rt off
      guard w.count == 3 else { return "error: set <name> <value>" }
      return onMain { Self.set(w[1], w[2], &$0.settings) }
    case "camera":
      if w.count == 2, w[1] == "off" { return onGame { $0.debugCamera = nil; return "ok" } }
      let v = w.dropFirst().compactMap(Float.init)
      guard v.count >= 5 else { return "error: camera <x> <y> <z> <yawDeg> <pitchDeg> [fovDeg] [play] | off" }
      let plays = w.last == "play"
      return onGame {
        var c = CameraState()
        c.position = SIMD3(v[0], v[1], v[2]); c.yaw = radians(v[3]); c.pitch = radians(v[4]); c.fovY = radians(v.count > 5 ? v[5] : 60)
        $0.debugCamera = c
        $0.debugCameraPlays = plays
        return "ok"
      }
    case "hud": return onGame { $0.hideHUD = w.dropFirst().first == "off"; return "ok" }
    case "autopilot": return onGame { $0.autopilot = w.dropFirst().first != "off"; return "ok" }
    case "state": return onGame { Self.summary($0) }
    case "lift":
      // The lift next to the player: where it stands, how far its doors are open, and what the interact key would do.
      return onGame { l in
        guard let s = l.currentState, let p = l.localPlayer.flatMap({ s.player($0) }) else { return "error: no match" }
        let all = l.world.elevators
        guard let i = all.indices.min(by: { simd_distance_squared(all[$0].position, p.position) < simd_distance_squared(all[$1].position, p.position) }), i < s.elevators.count else { return "error: no lifts" }
        let q = all[i].pose(s.elevators[i], tick: s.tick)
        return String(format: "lift %d %@ stop %@ y %.2f speed %.2f doors %.2f | me y %.2f | ", i, all[i].name, q.stop.map { all[i].stops[$0].name } ?? "-", q.y, q.speed, q.doors, p.position.y) + "\(l.driver?.interaction.map { "\($0)" } ?? "nothing")"
      }
    case "problems":
      return onGame { l in
        let all = l.world.problems + l.renderer.problems
        return all.isEmpty ? "no problems" : "\(all.count) problems: " + all.prefix(12).joined(separator: " | ")
      }
    case "sound": return onGame { $0.sound.summary }
    case "scroll":
      guard w.count == 2, let n = Float(w[1]) else { return "error: scroll <notches>" }
      input.update { $0.scroll += n }
      return "ok"
    // The next ones only work in a match against bots, where nobody else is affected.
    case "teleport":
      let v = w.dropFirst().compactMap(Float.init)
      guard v.count >= 3 else { return "error: teleport <x> <y> <z> [yawDeg] [pitchDeg]" }
      return onGame { l in
        l.testEdit { p in (p.position, p.velocity, p.mode) = (SIMD3(v[0], v[1], v[2]), SIMD3(0, 0, 0), .grounded) }
        if v.count > 3 { l.look(yaw: radians(v[3]), pitch: v.count > 4 ? radians(v[4]) : 0) }
        return "ok"
      }
    case "give":
      guard w.count >= 2, let k = ItemKind.allCases.first(where: { "\($0)" == w[1] }) else { return "error: give <item> [rarity 0-4]" }
      let r = Rarity(rawValue: w.count > 2 ? UInt8(w[2]) ?? 4 : 4) ?? .legend
      return onGame { l in
        l.testEdit { p in
          let i = p.slots.firstIndex(where: \.isEmpty) ?? 0
          p.slots[i] = ItemStack(k, rarity: r, count: k.isThrowable || k.isHealing ? 3 : 1, loaded: k.isWeapon ? Arsenal.weapon(k).magazine : 0)
          p.reserve = p.reserve.map { max($0, 60) }
        }
        return "ok"
      }
    case "heal": return onGame { l in l.testEdit { $0.health = 100 }; return "ok" }
    case "hurry":
      // Skips the wait for the storm's next step or for the next supply crate.
      guard w.count == 2, ["storm", "crate"].contains(w[1]) else { return "error: hurry storm|crate" }
      return onGame { l in l.testEditMatch { if w[1] == "crate" { $0.supplyTimer = 0 } else { $0.storm.timer = min($0.storm.timer, 0.02) } }; return "ok" }
    case "window":
      // window | window full | window <width> <height>: where the window is, in and out of full screen, which test copies do not enter by
      // themselves, and another size.
      return onMain { _ in
        guard let window = NSApp.windows.first(where: { $0.collectionBehavior.contains(.fullScreenPrimary) }), let view = window.contentView else { return "error: no window" }
        if w.last == "full" { window.toggleFullScreen(nil); return "ok" }
        if w.count > 2, let x = Double(w[1]), let y = Double(w[2]) { window.setContentSize(NSSize(width: x, height: y)); return "ok" }
        let f = window.frame, b = view.bounds.size, i = view.safeAreaInsets, screen = window.screen
        return "frame \(Int(f.minX)) \(Int(f.minY)) \(Int(f.width)) \(Int(f.height)) view \(Int(b.width)) \(Int(b.height)) insets \(Int(i.top)) \(Int(i.left)) \(Int(i.bottom)) \(Int(i.right)) "
          + "screen \(Int(screen?.frame.width ?? 0)) \(Int(screen?.frame.height ?? 0)) notch \(Int(screen?.safeAreaInsets.top ?? 0)) full \(window.styleMask.contains(.fullScreen)) key \(window.isKeyWindow)"
      }
    case "fault": return onGame { $0.renderer.pretendFault(); return "ok" }
    case "quit": DispatchQueue.main.async { NSApp.terminate(nil) }; return "ok"
    default: return "error: unknown command"
    }
  }

  private func onMain(_ body: @escaping @MainActor @Sendable (AppModel) -> String) -> String {
    DispatchQueue.main.sync { [model] in MainActor.assumeIsolated { body(model) } }
  }

  /// Runs a closure on the game thread and waits for its answer.
  private func onGame(_ body: @escaping @Sendable (GameLoop) -> String) -> String {
    final class Box: @unchecked Sendable { var value = "error: the game thread did not answer" }
    let done = DispatchSemaphore(value: 0), box = Box()
    loop.perform { [loop] in box.value = body(loop); done.signal() }
    _ = done.wait(timeout: .now() + 5)
    return box.value
  }

  private static func set(_ name: String, _ value: String, _ s: inout GameSettings) -> String {
    switch name {
    case "season": guard let v = Season(rawValue: value) else { return "error: autumn|winter|snowDay" }; s.season = v
    case "dayTime": guard let v = DayTime(rawValue: value) else { return "error: morning|afternoon|goldenHour|night" }; s.dayTime = v
    case "upscaler": guard let v = UpscalerMode(rawValue: value) else { return "error: temporal|native" }; s.graphics.upscaler = v
    case "scale": guard let v = Float(value) else { return "error: number" }; s.graphics.upscaleFactor = v
    case "dynamic": s.graphics.dynamicResolution = value == "on"
    case "fps": s.graphics.targetFPS = value == "60" ? 60 : 120
    case "distance": s.graphics.viewDistance = min(max(Float(value) ?? 1, 0.5), 1.5)
    case "between": s.graphics.frameInterpolation = value == "on"
    case "rt": (s.graphics.rtShadows, s.graphics.rtGlobalIllumination, s.graphics.rtReflections) = (value == "on", value == "on", value == "on")
    case "hdr": s.graphics.hdr = value == "on"
    case "stats": s.showStats = value == "on"
    default: return "error: unknown setting"
    }
    return "ok"
  }

  private static func summary(_ l: GameLoop) -> String {
    guard let s = l.currentState else { return "no match" }
    var t = "phase \(s.phase) tick \(s.tick) alive \(s.aliveCount)/\(s.players.count) storm \(s.storm.stage) r \(Int(s.storm.radius)) items \(s.items.count) containers \(s.containers.count) doors \(s.doors.count) projectiles \(s.projectiles.count) glass \(s.brokenPanes.count)"
    if let p = l.localPlayer.flatMap({ s.player($0) }) {
      t += String(format: " | me %.1f %.1f %.1f yaw %.0f pitch %.0f", p.position.x, p.position.y, p.position.z, degrees(p.yaw), degrees(p.pitch))
      t += " \(p.mode) health \(Int(p.health)) armor \(Int(p.armor)) holding \(p.activeItem.kind) kills \(p.eliminations)"
      if let b = l.pilot { t += " | \(b.thought)" }
    }
    t += String(format: " | storm around %.0f %.0f, %@ in %.0f s", s.storm.center.x, s.storm.center.y, s.storm.closing ? "closed" : "moves", s.storm.timer)
    for c in s.containers where c.kind == ContainerState.supplyCrate { t += String(format: " | crate %.1f %.1f %.1f %@", c.position.x, c.position.y, c.position.z, c.fallSpeed > 0 ? "falling" : "down") }
    return t
  }
}

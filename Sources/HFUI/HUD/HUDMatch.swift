import Foundation
import HFCore
import HFSim
import simd

// Match flow: airship and descent, storm warnings, elimination feed, spectating, scoreboard, endings.

extension HUDLayout {
  // MARK: Before and during the drop

  func countdown() {
    let s = c.state
    guard s.phase == .countdown || s.phase == .lobby else { return }
    let left = max(0, s.phaseDuration - s.phaseTime), y = H * 0.30
    let n = Int(left.rounded(.up)), beat = left - left.rounded(.down)
    band(W / 2 - 340, W / 2 + 340, y + 6, 82, density: 0.7, fade: Point(0.4, 0.4))
    put(s.phase == .lobby ? "WAITING FOR PLAYERS" : "CLASSES CANCELLED IN", W / 2, y - 50, 11.5, .bold, .center, Theme.mist(), shadow: 0.8)
    if s.phase == .countdown { put("\(n)", W / 2, y + 8, 88 * (1 + 0.08 * pow(beat, 6)), .heavy, .center, n <= 3 ? Theme.redBright() : Theme.snow(), shadow: 0.8) }
    put("\(s.players.count) huskies on campus", W / 2, y + 66, 15, .bold, .center, Theme.snow(), shadow: 0.8)
  }

  func flight(_ p: PlayerState) {
    let s = c.state
    if s.airship.active, p.mode == .aboard || p.mode == .skydiving {
      // Progress along the route.
      let y: Float = 86, half: Float = 150, x0 = W / 2 - half, x1 = W / 2 + half, x = x0 + (x1 - x0) * saturate(s.airship.progress)
      band(x0 - 90, x1 + 90, y + 4, 32, density: 0.7, fade: Point(0.3, 0.3))
      l.line(Point(x0, y), Point(x1, y), width: 3, color: Theme.frost(0.35))
      l.line(Point(x0, y), Point(x, y), width: 3, color: Theme.redBright())
      for e in [x0, x1] { l.rect(Point(e - 4, y - 4), Point(e + 4, y + 4), radius: 4, color: e == x0 ? Theme.redBright() : Theme.snow()) }
      icon("icons/airship", Point(x, y - 2), 38, Theme.snow())
      let left = s.phase == .airship && s.phaseDuration > 0 ? max(0, s.phaseDuration - s.phaseTime) : 0
      put(left > 0 ? "Last stop in \(Self.clock(left))" : "Boston campus", W / 2, y + 23, 13, .bold, .center, left > 0 && left < 6 ? Theme.amber() : Theme.mist(), shadow: 0.6)
    }
    guard p.mode == .skydiving || p.mode == .gliding else { return }

    // Altitude tape, with the speed of the descent under the number.
    let y0 = H / 2, x = W / 2 + min(250, W * 0.18), half: Float = 112, k: Float = 2.1, box: Float = 27
    let height = max(0, p.position.y - min(p.motor.groundHeight, 0)), speed = Int(max(0, -p.velocity.y).rounded())
    var mark = Int((height + half / k) / 5) * 5
    while Float(mark) > height - half / k, mark >= 0 {
      let y = y0 + (height - Float(mark)) * k, fade = smoothstep01((1 - abs(y - y0) / half) * 2)
      let long = mark % 25 == 0
      stroke(Point(x, y), Point(x + (long ? 13 : 7), y), 1.75, Theme.snow((long ? 0.95 : 0.6) * fade))
      if long, abs(y - y0) > box + 8 { put("\(mark)", x + 20, y, 13, .bold, .left, Theme.snow(0.9 * fade), shadow: 0.9) }
      mark -= 5
    }
    panel(Point(x + 8, y0 - box), Point(x + 102, y0 + box), radius: 9)
    l.image("fx/triangle", Point(x - 9, y0 - 5), Point(x + 3, y0 + 5), rotation: -.pi / 2, tint: Theme.redBright())
    put("\(Int(height))", x + 76, y0 - 7, 26, .heavy, .right, Theme.snow())
    put("m", x + 81, y0 - 4, 14, .bold, .left, Theme.mist())
    put("\(speed) m/s", x + 91, y0 + 15, 12.5, .bold, .right, Theme.mist())
  }

  // MARK: Storm

  func banners(_ p: PlayerState) {
    let storm = c.state.storm, a = smoothstep01(stormAlert)
    // Clear of the place title.
    var y = H * 0.17 + max(80, H * 0.085)
    if let t = c.trainAlarm, p.isAlive { y += trainAlarm(t, p, y) }
    if a > 0.01, let to = refuge(p) {
      let title = "You’re out in the Nor’easter", size: Float = 25, w = max(330, text.width(title, size, .heavy) + 96), x = W / 2 - w / 2
      panel(Point(x, y - 35), Point(x + w, y + 35), radius: 12, alpha: a, density: 0.84, line: Theme.amber((0.45 + 0.45 * pulse(1.1)) * a))
      flake(Point(x + 31, y), 32, Theme.amber(a), rotation: Float(c.time.truncatingRemainder(dividingBy: 60)) * 0.7)
      put(title, x + 58, y - 11, size, .heavy, .left, Theme.snow(a))
      let angle = wrapAngle(atan2(to.direction.x, -to.direction.y) - c.camera.yaw), away = Int(to.metres.rounded(.up))
      let sub = away >= 1 ? "Safety is \(away) m this way" : "Safety is right there"
      let sw = text.width(sub, 14, .bold)
      put(sub, x + 58, y + 14, 14, .bold, .left, Theme.amber(a))
      marker(Point(x + 58 + sw + 18, y + 14), 17, angle, Theme.amber(a))
      put("−\(Self.trim(storm.damagePerSecond))/s", x + w - 18, y + 14, 15, .heavy, .right, Theme.redBright(a))
      y += 58 * a
    } else if storm.stage > 0, p.isAlive {
      // When a new stage starts, and just before the edge moves.
      let since = storm.duration - storm.timer, soon = !storm.closing && storm.timer <= 10 && storm.timer > 0
      let fresh = storm.duration > 0 && since < 4.5
      if fresh || soon {
        let line = storm.closing ? "The Nor’easter is closing in" : soon ? "The Nor’easter moves in \(Int(storm.timer.rounded(.up)))" : "Next safe area marked on your map"
        let b = fresh && !soon ? smoothstep01(since / 0.3) * (1 - smoothstep01((since - 3.9) / 0.6)) : 1
        announce(line, y, (storm.closing || soon ? Theme.amber : Theme.ice), b) { [self] in
          flake($0, 22, $1, rotation: Float(c.time.truncatingRemainder(dividingBy: 60)) * 0.6)
        }
        y += 48 * b
      }
    }
    if let n = news {
      let b = smoothstep01(n.age / 0.3) * (1 - smoothstep01((n.age - 4.8) / 0.7))
      announce(n.text, y, Theme.amber, b) { [self] in icon(n.icon, $0, 23, $1) }
    }
  }

  /// Somebody stands on a track and a train comes. Returns the height it takes up.
  private func trainAlarm(_ t: HUDContext.TrainAlarm, _ p: PlayerState, _ y: Float) -> Float {
    let a = smoothstep01((8 - t.seconds) / 0.35), close = t.seconds < 3, ink = close ? Theme.redBright : Theme.amber
    let title = "Get off the tracks", size: Float = 25, w = max(330, text.width(title, size, .heavy) + 150), x = W / 2 - w / 2
    panel(Point(x, y - 35), Point(x + w, y + 35), radius: 12, alpha: a, density: 0.88, line: ink((0.45 + 0.55 * pulse(close ? 3 : 1.6)) * a))
    let o = Point(x + 32, y + 1)
    l.image("fx/triangle", o - 17, o + 17, radius: 2.5, tint: ink(a))
    put("!", o.x, o.y + 3.5, 21, .heavy, .center, Theme.night(a))
    put(title, x + 60, y - 11, size, .heavy, .left, Theme.snow(a))
    let sub = "\(Self.trainName(t.line)) from this way", sw = text.width(sub, 14, .bold)
    put(sub, x + 60, y + 14, 14, .bold, .left, ink(a))
    marker(Point(x + 60 + sw + 18, y + 14), 17, wrapAngle(atan2(t.from.x - p.position.x, p.position.z - t.from.z) - c.camera.yaw), ink(a))
    put("\(max(1, Int(t.seconds.rounded(.up))))", x + w - 22, y, 34, .heavy, .right, ink(a))
    return 80 * a
  }

  static func trainName(_ line: String) -> String { line == "green" ? "Green Line" : line == "orange" ? "Orange Line" : "Commuter rail" }

  private func announce(_ line: String, _ y: Float, _ ink: Ink, _ a: Float, _ symbol: (Point, RGBA) -> Void) {
    let size: Float = 19, w = text.width(line, size, .heavy)
    band(W / 2 - w / 2 - 130, W / 2 + w / 2 + 110, y, 19, a)
    symbol(Point(W / 2 - w / 2 - 20, y), ink(a))
    put(line, W / 2, y, size, .heavy, .center, ink(a), shadow: 0.6)
  }

  // MARK: Eliminations

  func eliminationFeed() {
    var y: Float = 20
    let right = W - margin, size: Float = 14, h: Float = 30
    for f in feed {
      let a = smoothstep01(f.age / 0.16) * (1 - smoothstep01((f.age - 6.2) / 0.8)), slide = 24 * (1 - smoothstep01(f.age / 0.2))
      let limit: Float = W < 1240 ? 118 : 150
      var parts: [(String, HUDFont, Ink)] = []
      if let k = f.killer {
        parts.append((text.fitted(k, size, .bold, limit), .bold, f.mine ? Theme.redBright : Theme.snow))
        parts.append((f.middle, .medium, Theme.mist))
      }
      parts.append((text.fitted(f.victim, size, .bold, limit), .bold, f.lost ? Theme.redBright : Theme.snow))
      if !f.end.isEmpty { parts.append((f.end, .medium, Theme.mist)) }
      let space: Float = 5, iconW: Float = f.icon == .none ? 24 : 30
      let w = parts.reduce(Float(0)) { $0 + text.width($1.0, size, $1.1) } + space * Float(parts.count - 1) + 22 + iconW
      let x1 = right + slide, x0 = x1 - w
      l.rect(Point(x0, y), Point(x1, y + h), radius: 7, color: Theme.glassTop(0.74 * a), bottom: Theme.glass(0.80 * a), border: f.mine || f.lost ? 1 : 0, borderColor: Theme.redBright(0.7 * a))
      var x = x0 + 11
      for p in parts { put(p.0, x, y + h / 2, size, p.1, .left, p.2(a)); x += text.width(p.0, size, p.1) + space }
      let o = Point(x1 - iconW / 2 - 4, y + h / 2)
      if f.icon != .none { icon(f.icon.icon, o, 27, Theme.snow(a)) } else if f.killer != nil { icon("icons/whirl", o, 18, Theme.mist(a)) } else { flake(o, 18, Theme.ice(a)) }
      y += h + 5
    }
  }

  // MARK: Spectating

  func spectating(_ p: PlayerState) {
    let y = floor - Self.slotSize - 84, name = text.fitted(p.name, 24, .heavy, 300), nw = text.width(name, 24, .heavy)
    let sub = "\(p.eliminations) knockout\(p.eliminations == 1 ? "" : "s")", next = "Next player"
    let w = max(300, nw + 74 + text.width(next, 14, .bold) + 70), x = W / 2 - w / 2
    panel(Point(x, y - 28), Point(x + w, y + 28), radius: 12)
    icon("icons/eye", Point(x + 30, y), 28, Theme.redBright())
    put(name, x + 56, y - 8, 24, .heavy, .left, Theme.snow())
    put("Spectating · \(sub)", x + 56, y + 14, 13, .medium, .left, Theme.mist())
    let nx = x + w - 16 - text.width(next, 14, .bold)
    put(next, nx, y, 14, .bold, .left, Theme.snow())
    key("mouse_left", nx - 26, y, height: 22)
  }

  // MARK: Scoreboard

  func scoreboard(_ t: Float) {
    let s = c.state, a = smoothstep01(t)
    let order = s.players.sorted { x, y in
      if x.isAlive != y.isAlive { return x.isAlive }
      if !x.isAlive { return x.placement < y.placement }
      return (x.eliminations, x.damageDealt, y.id.rawValue) > (y.eliminations, y.damageDealt, x.id.rawValue)
    }
    l.rect(Point(0, 0), Point(W, H), color: Theme.night(0.55 * a))
    let columns = order.count > 14 && W > 1000 ? 2 : 1, perColumn = (order.count + columns - 1) / columns
    let rh = min(30, max(21, (H - 200) / Float(max(perColumn, 1)))), cw: Float = min(462, (W - 90) / Float(columns)), gap: Float = 22
    let w = cw * Float(columns) + gap * Float(columns - 1) + 48, h = Float(max(perColumn, 6)) * rh + 142
    let o = Point(W / 2 - w / 2, H / 2 - h / 2 + 10 * (1 - a))
    panel(o, o + Point(w, h), radius: 16, alpha: a, density: 0.88)
    put("Standings", o.x + 26, o.y + 38, 29, .heavy, .left, Theme.snow(a))
    var x = o.x + w - 26
    func stat(_ v: String, _ label: String, _ ink: Ink) {
      let lw = text.width(label, 14, .medium)
      put(label, x, o.y + 39, 14, .medium, .right, Theme.mist(a))
      put(v, x - lw - 6, o.y + 38, 21, .heavy, .right, ink(a))
      x -= lw + 6 + text.width(v, 21, .heavy) + 24
    }
    if s.storm.stage > 0 { stat("\(s.storm.stage)", "storm stage", Theme.ice) }
    stat("\(s.aliveCount)", "of \(s.players.count) still in", Theme.snow)
    for i in 0..<columns {
      let x0 = o.x + 24 + Float(i) * (cw + gap), x1 = x0 + cw, hy = o.y + 78
      put("PLAYER", x0 + 44, hy, 11, .bold, .left, Theme.haze(a))
      put("KO", x1 - 88, hy, 11, .bold, .right, Theme.haze(a))
      put("DAMAGE", x1 - 12, hy, 11, .bold, .right, Theme.haze(a))
      l.rect(Point(x0, hy + 13), Point(x1, hy + 14), color: Theme.frost(0.2 * a))
      for j in 0..<perColumn {
        let n = i * perColumn + j
        guard n < order.count else { break }
        let p = order[n], y = hy + 18 + (Float(j) + 0.5) * rh, me = p.id == c.localID, f = p.isAlive ? a : a * 0.55
        if me {
          l.rect(Point(x0, y - rh / 2 + 1), Point(x1, y + rh / 2 - 1), radius: 6, color: Theme.red(0.5 * a), border: 1, borderColor: Theme.redBright(0.75 * a))
        } else if j % 2 == 1 { l.rect(Point(x0, y - rh / 2 + 1), Point(x1, y + rh / 2 - 1), radius: 6, color: Theme.frost(0.05 * a)) }
        let size: Float = rh < 25 ? 13 : 14
        if p.isAlive { put("\(n + 1)", x0 + 30, y, size + 1, .heavy, .right, Theme.snow(f)) } else { put(p.placement > 0 ? "\(p.placement)" : "–", x0 + 30, y, size + 1, .heavy, .right, Theme.mist(f)) }
        put(text.fitted(p.name, size, me ? .bold : .medium, cw - 190), x0 + 44, y, size, me ? .bold : .medium, .left, (p.isAlive ? Theme.snow : Theme.mist)(f))
        if !p.isAlive { flake(Point(x1 - 134, y), 13, Theme.ice(0.8 * a), weight: 0.13) }
        put("\(p.eliminations)", x1 - 88, y, size + 1, .heavy, .right, (p.eliminations > 0 ? Theme.snow : Theme.mist)(f))
        put("\(Int(p.damageDealt.rounded()))", x1 - 12, y, size, .medium, .right, Theme.mist(f))
      }
    }
    let foot = o.y + h - 25
    flake(Point(o.x + 33, foot), 13, Theme.ice(0.8 * a), weight: 0.13)
    put("On co-op", o.x + 44, foot, 13, .medium, .left, Theme.mist(a))
  }

  // MARK: Endings

  func victory(_ t: Float) {
    let a = smoothstep01(t * 1.6), s = c.state, y = H * 0.33, size = min(128, W * 0.1)
    l.rect(Point(0, 0), Point(W, H), color: Theme.night(0.5 * a), bottom: Theme.night(0.12 * a))
    snowfall(a)
    slab("TOP DOG", Point(W / 2, y), size, Theme.red, Theme.redBright, t)
    let pop = smoothstep01((t - 0.35) / 0.4), bounce = 1 + 0.35 * sin(min(1, max(0, (t - 0.35) / 0.65)) * .pi)
    if pop > 0 { icon("icons/crown", Point(W / 2, y - size * 0.93), size * 0.62 * pop * (c.settings.reduceMotion ? 1 : bounce), Rarity.legend.ink(pop)) }
    let rest = max(0, s.players.count - 1), line = "You outlasted \(rest) huskies and a Nor’easter"
    let b = smoothstep01((t - 0.45) / 0.4), ly = y + size * 0.5 + 38, w = text.width(line, 20, .bold)
    band(W / 2 - w / 2 - 120, W / 2 + w / 2 + 120, ly, 19, b)
    put(line, W / 2, ly, 20, .bold, .center, Theme.snow(b), shadow: 0.6)
    if let p = s.player(c.localID) { figures(knockoutsAndDamage(p), ly + 72, b) }
  }

  func defeat(_ t: Float) {
    guard let p = c.state.player(c.localID) else { return }
    let stay = c.viewedID == c.localID ? 1 : 1 - smoothstep01((defeatAge - 4.2) / 0.6)
    let a = smoothstep01(t * 1.6) * stay, y = H * 0.33, size = min(100, W * 0.078)
    l.rect(Point(0, 0), Point(W, H), color: Theme.night(0.6 * a), bottom: Theme.night(0.3 * a))
    slab("SENT ON CO-OP", Point(W / 2, y), size, Theme.raised, Theme.ice, t, stay)
    let by: String = if let k = c.state.player(p.eliminatedBy), p.eliminatedBy != p.id { "\(k.name) got you" } else {
      switch p.cause { case .fall: "Gravity got you"; case .train: "The T got you"; case .left: "You left the match"; default: "The Nor’easter got you" }
    }
    let b = smoothstep01((t - 0.45) / 0.4) * stay, ly = y + size * 0.5 + 38, w = text.width(by, 20, .bold)
    band(W / 2 - w / 2 - 120, W / 2 + w / 2 + 120, ly, 19, b)
    put(by, W / 2, ly, 20, .bold, .center, Theme.snow(b), shadow: 0.6)
    let place = p.placement > 0 ? p.placement : c.state.aliveCount + 1
    figures([("\(place)", "of \(c.state.players.count)", Theme.redBright)] + knockoutsAndDamage(p), ly + 72, b)
  }

  /// Big words on a slab with a skate cut at both ends and stripes beside it. It opens from the middle.
  private func slab(_ words: String, _ o: Point, _ size: Float, _ ink: Ink, _ stripe: Ink, _ t: Float, _ stay: Float = 1) {
    let a = smoothstep01(t * 3) * stay, open = c.settings.reduceMotion ? 1 : 1 - pow(1 - min(1, t * 1.5), 3)
    let half = Point((text.width(words, size, .heavy) / 2 + size * 0.62) * open, size * 0.5), lo = o - half, hi = o + half
    let lean = size * Theme.lean
    slant(lo + Point(0, 6), hi + Point(0, 6), Theme.night(0.4 * a))
    slant(lo, hi, ink(0.97 * a), shade: 0.5)
    slant(Point(hi.x - half.x * 2 + lean * 0.94, lo.y), Point(hi.x, lo.y + size * 0.06), Theme.snow(0.28 * a))
    // Stripes, thinner and fainter towards the outside.
    var right = hi.x - lean, left = lo.x + lean
    for (width, gap, alpha) in [(Float(0.17), Float(0.09), Float(1)), (0.09, 0.08, 0.75), (0.045, 0.07, 0.5)] {
      let w = width * size * open, g = gap * size
      slant(Point(right + g, lo.y), Point(right + g + w + lean, hi.y), stripe(alpha * a), shade: 0.6)
      slant(Point(left - g - w - lean, lo.y), Point(left - g, hi.y), stripe(alpha * a), shade: 0.6)
      right += g + w
      left -= g + w
    }
    l.commands.append(.pushClip(min: Point(lo.x + lean * 0.5, lo.y), max: Point(hi.x - lean * 0.5, hi.y)))
    l.text(words, at(o.x, o.y + size * 0.045, size), size: size, font: .heavy, align: .center, color: Theme.night(0.35 * a), shadow: 0)
    put(words, o.x, o.y, size, .heavy, .center, Theme.snow(a))
    l.commands.append(.popClip)
  }

  /// Crystals in the winner's colours.
  private func snowfall(_ a: Float) {
    if c.settings.reduceMotion { return }
    let t = Float(c.time.truncatingRemainder(dividingBy: 600)), inks = [Theme.snow, Theme.ice, Theme.redBright, Rarity.legend.ink, Theme.snow]
    func hash(_ i: Int, _ k: Float) -> Float { let v = sin(Float(i) * 12.9898 + k * 78.233) * 43758.547; return v - v.rounded(.down) }
    for i in 0..<34 {
      let speed = 0.05 + 0.07 * hash(i, 1), size = 9 + 19 * hash(i, 2)
      var fall = hash(i, 3) + t * speed
      fall -= fall.rounded(.down)
      let x = W * hash(i, 4) + 26 * sin(t * (0.5 + hash(i, 5)) + Float(i)), y = fall * H * 0.9 - 20
      flake(Point(x, y), size, inks[i % inks.count](0.85 * a * (1 - smoothstep01((fall - 0.7) / 0.3))), rotation: t * (hash(i, 6) - 0.5) * 2, weight: 0.12)
    }
  }

  private func knockoutsAndDamage(_ p: PlayerState) -> [(String, String, Ink)] {
    [("\(p.eliminations)", p.eliminations == 1 ? "Knockout" : "Knockouts", Theme.snow), ("\(Int(p.damageDealt.rounded()))", "Damage", Theme.snow)]
  }

  private func figures(_ list: [(String, String, Ink)], _ y: Float, _ a: Float) {
    let step: Float = 128, w = step * Float(list.count), x = W / 2 - w / 2
    panel(Point(x, y - 38), Point(x + w, y + 38), radius: 12, alpha: a, density: 0.84)
    for (i, f) in list.enumerated() {
      let mid = x + (Float(i) + 0.5) * step
      put(f.0, mid, y - 9, 34, .heavy, .center, f.2(a))
      put(f.1, mid, y + 20, 13, .bold, .center, Theme.mist(a))
      if i > 0 { l.line(Point(x + Float(i) * step, y - 20), Point(x + Float(i) * step, y + 20), width: 1, color: Theme.frost(0.18 * a)) }
    }
  }

  // MARK: Performance

  func performance() {
    let s = c.stats, o = Point(margin, 18), size: Float = 11.5
    func f(_ v: Double) -> String { let t = Int((v * 10).rounded()); return "\(t / 10).\(t % 10)" }
    let ink = c.fps >= 110 ? Rarity.sophomore.ink : c.fps >= 58 ? Theme.snow : Theme.amber
    let lines = [
      "GPU \(f(s.gpuMilliseconds)) ms  CPU \(f(s.cpuEncodeMilliseconds)) ms",
      "\(s.internalWidth)×\(s.internalHeight) → \(s.outputWidth)×\(s.outputHeight)",
      s.visibleTriangles >= 100_000 ? "\(f(Double(s.visibleTriangles) / 1_000_000)) M triangles" : "\(s.visibleTriangles) triangles",
    ]
    let w = lines.map { text.width($0, size, .mono) }.max()! + 26, fps = "\(Int(c.fps.rounded()))"
    panel(o, o + Point(w, 90), radius: 9, density: 0.76)
    put(fps, o.x + 13, o.y + 20, 20, .heavy, .left, ink())
    put("fps", o.x + 13 + text.width(fps, 20, .heavy) + 5, o.y + 21.5, 13, .bold, .left, Theme.mist())
    for (i, line) in lines.enumerated() { put(line, o.x + 13, o.y + 42 + Float(i) * 16, size, .mono, .left, Theme.mist()) }
  }
}

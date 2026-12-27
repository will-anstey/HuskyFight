import Foundation
import HFCore
import HFSim
import simd

// The rotating minimap with the storm clock around it, and the full campus map.

extension HUDLayout {
  private func ground(_ p: SIMD3<Float>) -> Point { Point(p.x, p.z) }

  /// Position in the map image, 0 to 1.
  private func mapUV(_ p: Point) -> Point {
    let r = c.manifest.minimapRect
    return Point((p.x - r.x) / max(1, r.z - r.x), (p.y - r.y) / max(1, r.w - r.y))
  }

  private static func turn(_ v: Point, _ a: Float) -> Point { let s = sin(a), k = cos(a); return Point(v.x * k - v.y * s, v.x * s + v.y * k) }

  /// Part of the segment that lies inside a circle.
  private static func clip(_ a: Point, _ b: Point, _ o: Point, _ r: Float) -> (Point, Point)? {
    let d = b - a, f = a - o, A = simd_dot(d, d), B = 2 * simd_dot(f, d), C = simd_dot(f, f) - r * r, D = B * B - 4 * A * C
    guard A > 0, D > 0 else { return nil }
    let s = sqrt(D), t0 = max(0, (-B - s) / (2 * A)), t1 = min(1, (-B + s) / (2 * A))
    return t1 > t0 ? (a + d * t0, a + d * t1) : nil
  }

  func dashes(_ a: Point, _ b: Point, _ width: Float, on: Float, off: Float, _ color: RGBA) {
    let d = b - a, n = simd_length(d)
    guard n > 1 else { return }
    let u = d / n
    var t: Float = 0
    while t < n { l.line(a + u * t, a + u * min(n, t + on), width: width, color: color); t += on + off }
  }

  func marker(_ o: Point, _ size: Float, _ angle: Float, _ ink: RGBA) {
    l.image("fx/arrow", o - size / 2, o + size / 2, rotation: angle, radius: 2.2, tint: Theme.night(0.85 * ink.w))
    l.image("fx/arrow", o - size / 2, o + size / 2, rotation: angle, radius: 0.6, tint: ink)
  }

  /// The nose points the way it flies.
  private func airship(_ o: Point, _ size: Float, _ west: Bool, _ ink: RGBA) {
    l.image("icons/airship", o - size / 2, o + size / 2, uvMin: Point(west ? 1 : 0, 0), uvMax: Point(west ? 0 : 1, 1), tint: ink)
  }

  private static func trainInk(_ line: String) -> Ink { line == "green" ? Ink(0x18C46B) : line == "orange" ? Ink(0xFF9A2E) : Ink(0xC879D9) }

  /// The cars of all trains as short bars. clip takes the ends of a bar and returns what of it is inside the map.
  private func trains(_ width: Float, _ a: Float, _ place: (Point) -> Point, clip: (Point, Point) -> (Point, Point)?) {
    let bars = c.trains.compactMap { t -> (Point, Point, Ink)? in
      let d = Point(sin(t.yaw), -cos(t.yaw)) * t.halfLength, m = ground(t.position)
      return clip(place(m - d), place(m + d)).map { ($0.0, $0.1, Self.trainInk(t.line)) }
    }
    for b in bars { l.line(b.0, b.1, width: width + 2.5, color: Theme.night(0.85 * a)) }
    for b in bars { l.line(b.0, b.1, width: width, color: b.2(a)) }
  }

  // MARK: Minimap

  var stormInk: Ink { c.state.storm.closing ? Theme.amber : Theme.ice }

  func minimap(_ p: PlayerState, _ o: Point, _ R: Float) {
    let s = c.state, storm = s.storm
    let yaw = c.settings.rotateMinimap ? c.camera.yaw : 0
    let here = ground(p.position), k = R / minimapRange
    func place(_ w: Point) -> Point { Self.turn((w - here) * k, -yaw) }
    let rim = R + 9

    l.image("fx/shadow", o - rim + Point(0, 2), o + rim + Point(0, 4), uvMin: Point(7, 0), radius: rim, tint: Theme.night(0.4))
    l.rect(o - rim, o + rim, radius: rim, color: Theme.glassTop(0.86), bottom: Theme.glass(0.92), border: 1, borderColor: Theme.frost(0.17))
    l.rect(o - R, o + R, radius: R, color: Ink(0x1A2740)(1))
    l.image("minimap", o - R, o + R, uvMin: mapUV(here - minimapRange), uvMax: mapUV(here + minimapRange), rotation: -yaw, radius: R)

    trains(4, 1, { o + place($0) }) { Self.clip($0, $1, o, R - 2) }
    if storm.stage > 0 {
      l.image("fx/storm", o - R, o + R, uvMin: place(storm.center), uvMax: Point(storm.radius * k, 0), radius: R, tint: Theme.ice(0.9))
      if storm.nextRadius < storm.radius - 1 || storm.nextCenter != storm.center {
        let next = place(storm.nextCenter), r = storm.nextRadius * k
        l.image("fx/ring", o - R, o + R, uvMin: next, uvMax: Point(r, 2), radius: R, tint: Theme.snow(0.95))
        // Shortest way to the next safe area.
        let d = simd_length(next)
        if d > r + 8, let (a, b) = Self.clip(o, o + next * ((d - r) / d), o, R - 2) { dashes(a, b, 1.5, on: 5, off: 4, Theme.snow(0.8)) }
      }
    }
    if s.airship.active {
      let a = o + place(ground(s.airship.start)), b = o + place(ground(s.airship.end)), ship = place(ground(s.airship.position))
      if let (a, b) = Self.clip(a, b, o, R - 1) { dashes(a, b, 2, on: 7, off: 5, Theme.snow(0.75)) }
      if simd_length(ship) < R - 8, p.mode != .aboard { airship(o + ship, 22, b.x < a.x, Theme.snow()) }
    }
    for box in s.containers where box.kind == ContainerState.supplyCrate && !box.opened {
      var q = place(ground(box.position))
      let d = simd_length(q)
      if d > R - 9 { q *= (R - 9) / d }
      icon("icons/crate", o + q, 18, Theme.amber())
    }
    for m in c.marks {
      var q = place(ground(m.position))
      let d = simd_length(q)
      if d > R - 10 { q *= (R - 10) / d }
      flag(o + q + Point(0, 5), 14, m.ink())
    }
    let heading = c.settings.rotateMinimap ? 0 : c.camera.yaw
    l.image("fx/cone", o - R * 0.62, o + R * 0.62, uvMin: Point(c.camera.fovY * 0.82, 0), rotation: heading, tint: Theme.snow(0.42))
    marker(o, 17, heading + wrapAngle(p.yaw - c.camera.yaw), Theme.red())

    // Clock: what is left until the storm moves, or until it stops.
    let r = R + 4.5
    l.arc(o, radius: r, width: 4, start: 0, end: 2 * .pi, color: Theme.frost(0.14))
    if storm.duration > 0, storm.timer > 0 {
      let hot = storm.closing || storm.timer < 10
      l.arc(o, radius: r, width: 4, start: 0, end: 2 * .pi * saturate(storm.timer / storm.duration), color: stormInk(hot ? 0.75 + 0.25 * pulse(1.2) : 0.95))
    }
    let n = o + Point(sin(-yaw), -cos(-yaw)) * r
    l.rect(n - 8.5, n + 8.5, radius: 8.5, color: Theme.glass(1), border: 1, borderColor: Theme.frost(0.4))
    put("N", n.x, n.y, 11.75, .bold, .center, Theme.snow())
  }

  // MARK: Campus map

  func campusMap(_ t: Float) {
    let s = c.state, storm = s.storm, a = smoothstep01(t)
    let rect = c.manifest.minimapRect, aspect = max(1, rect.z - rect.x) / max(1, rect.w - rect.y)
    let side: Float = W > 1180 ? 268 : 0, gapX: Float = side > 0 ? 22 : 0
    var h = H - 76, w = h * aspect
    if w > W - 64 - side - gapX { w = W - 64 - side - gapX; h = w / aspect }
    let grow = 0.985 + 0.015 * a
    let o = Point(W / 2 - (side + gapX) / 2, H / 2), lo = o - Point(w, h) / 2 * grow, hi = o + Point(w, h) / 2 * grow
    let k = (hi.x - lo.x) / max(1, rect.z - rect.x)
    func place(_ p: Point) -> Point { lo + (p - Point(rect.x, rect.y)) * k }

    // Darkens the scene around the map only: what lies under it would be drawn for nothing.
    let dim = Theme.night(0.8 * a), r: Float = 12
    l.rect(Point(0, 0), Point(W, lo.y + r), color: dim)
    l.rect(Point(0, hi.y - r), Point(W, H), color: dim)
    l.rect(Point(0, lo.y + r), Point(lo.x + r, hi.y - r), color: dim)
    l.rect(Point(hi.x - r, lo.y + r), Point(W, hi.y - r), color: dim)
    l.image("minimap", lo, hi, radius: r, tint: RGBA(1, 1, 1, a))
    l.commands.append(.pushClip(min: lo, max: hi))
    let mid = (lo + hi) / 2
    trains(4.5, a, place) { ($0, $1) }
    if storm.stage > 0 {
      l.image("fx/storm", lo, hi, uvMin: place(storm.center) - mid, uvMax: Point(storm.radius * k, 0), radius: 12, tint: Theme.ice(0.9 * a))
      if storm.nextRadius < storm.radius - 1 || storm.nextCenter != storm.center {
        l.image("fx/ring", lo, hi, uvMin: place(storm.nextCenter) - mid, uvMax: Point(storm.nextRadius * k, 2.5), radius: 12, tint: Theme.snow(a))
      }
    }
    if s.airship.active {
      let from = place(ground(s.airship.start)), to = place(ground(s.airship.end)), ship = place(ground(s.airship.position))
      dashes(from, to, 3, on: 12, off: 8, Theme.snow(0.8 * a))
      l.line(from, ship, width: 3, color: Theme.redBright(a))
      if viewed?.mode == .aboard { l.image("fx/glow", ship - 40, ship + 40, tint: Theme.redBright(0.4 * a * (0.6 + 0.4 * pulse(0.8)))) }
      airship(ship, 42, to.x < from.x, Theme.snow(a))
    }
    for box in s.containers where box.kind == ContainerState.supplyCrate && !box.opened { icon("icons/crate", place(ground(box.position)), 24, Theme.amber(a)) }
    mapLabels(lo, hi, a, place)
    for m in c.marks { flag(place(ground(m.position)), 22, m.ink(a)) }
    if let p = c.state.player(c.viewedID), p.isAlive, p.mode != .aboard {
      let q = place(ground(p.position))
      l.image("fx/glow", q - 30, q + 30, tint: Theme.redBright(0.35 * a * (0.6 + 0.4 * pulse(0.8))))
      if storm.stage > 0 {
        let next = place(storm.nextCenter), d = simd_distance(q, next), r = storm.nextRadius * k
        if d > r + 6 { dashes(q, q + (next - q) * ((d - r) / d), 2, on: 7, off: 6, Theme.snow(0.85 * a)) }
      }
      marker(q, 24, c.camera.yaw, Theme.red(a))
    }
    l.commands.append(.popClip)
    l.rect(lo, hi, radius: 12, color: RGBA(0, 0, 0, 0), border: 1, borderColor: Theme.frost(0.3 * a))
    if side > 0 { mapLegend(Point(hi.x + gapX, lo.y), side, hi.y - lo.y, a) } else {
      let title = "\(text.fitted(c.manifest.name, 17, .heavy, W * 0.6))", tw = text.width(title, 17, .heavy)
      panel(lo + Point(12, 12), lo + Point(36 + tw, 46), alpha: a, density: 0.9)
      put(title, lo.x + 24, lo.y + 29, 17, .heavy, .left, Theme.snow(a))
    }
  }

  private func mapLabels(_ lo: Point, _ hi: Point, _ a: Float, _ place: (Point) -> Point) {
    var taken: [(Point, Point)] = []
    if let p = c.state.player(c.viewedID), p.isAlive { let q = place(ground(p.position)); taken.append((q - 14, q + 14)) }
    for m in c.marks { let q = place(ground(m.position)); taken.append((q - Point(3, 22), q + Point(18, 3))) }
    for poi in c.manifest.pois.sorted(by: { ($0.lootTier, $0.radius) > ($1.lootTier, $1.radius) }) {
      let q = place(ground(poi.center)), big = poi.radius >= 45
      let size: Float = hi.y - lo.y > 700 ? (big ? 14 : 12.5) : (big ? 12.75 : 11.75)
      // Long names take two lines, split near the middle.
      var lines = [poi.name]
      let words = poi.name.split(separator: " ")
      if words.count > 1, text.width(poi.name, size, .bold) > 92 {
        var best = (Float.infinity, 1)
        for i in 1..<words.count {
          let wide = max(text.width(words[..<i].joined(separator: " "), size, .bold), text.width(words[i...].joined(separator: " "), size, .bold))
          if wide < best.0 { best = (wide, i) }
        }
        lines = [words[..<best.1].joined(separator: " "), words[best.1...].joined(separator: " ")]
      }
      let wide = lines.map { text.width($0, size, .bold) }.max()! / 2 + 5, tall = Float(lines.count) * size * 0.58 + 3
      guard q.x - wide > lo.x, q.x + wide < hi.x, q.y - tall > lo.y, q.y + tall < hi.y else { continue }
      let box = (q - Point(wide, tall), q + Point(wide, tall))
      if taken.contains(where: { all(box.0 .< $0.1) && all(box.1 .> $0.0) }) { continue }
      taken.append(box)
      for (i, line) in lines.enumerated() {
        put(line, q.x, q.y + (Float(i) - Float(lines.count - 1) / 2) * size * 1.12, size, .bold, .center, (big ? Theme.snow : Theme.frost)(a), shadow: 1)
      }
    }
  }

  private func mapLegend(_ at: Point, _ w: Float, _ h: Float, _ a: Float) {
    let s = c.state, storm = s.storm, first = l.commands.count
    let x = at.x + 22, right = at.x + w - 22
    var y = at.y + 34
    put("CAMPUS MAP", x, y, 11, .bold, .left, Theme.redBright(a))
    y += 26
    let size: Float = 26
    for line in split(c.manifest.name, size, .heavy, w - 44) { put(line, x, y, size, .heavy, .left, Theme.snow(a)); y += 28 }
    y += 14
    func rule() { l.image("fx/fade", Point(x, y), Point(right, y + 1), uvMin: Point(0.01, 0.6), tint: Theme.frost(0.3 * a)); y += 26 }
    func row(_ label: String, _ value: String, _ ink: Ink = Theme.snow) {
      put(label, x, y, 14, .medium, .left, Theme.mist(a))
      put(value, right, y, 17, .heavy, .right, ink(a))
      y += 28
    }
    rule()
    put("NOR’EASTER", x, y, 11, .bold, .left, Theme.haze(a))
    y += 26
    if storm.stage > 0 {
      row("Stage", "\(storm.stage)")
      row(storm.closing ? "Stops in" : "Closes in", Self.clock(storm.timer), stormInk)
      row("Damage", "\(Self.trim(storm.damagePerSecond)) per second")
      if let p = s.player(c.viewedID), p.isAlive {
        let away = simd_distance(ground(p.position), storm.nextCenter) - storm.nextRadius
        row("Next safe area", away > 0 ? "\(Int(away)) m away" : "You’re inside", away > 0 ? Theme.amber : Theme.snow)
      }
    } else { put("Clear skies, for now", x, y, 14, .medium, .left, Theme.mist(a)); y += 28 }
    y += 2
    rule()
    put("KEY", x, y, 11, .bold, .left, Theme.haze(a))
    y += 27
    func symbol(_ label: String, _ draw: (Point) -> Void) { draw(Point(x + 11, y)); put(label, x + 34, y, 14, .medium, .left, Theme.mist(a)); y += 28 }
    if viewed?.mode == .aboard { symbol("Your airship") { airship($0, 24, false, Theme.snow(a)) } } else { symbol("You") { marker($0, 18, 0, Theme.red(a)) } }
    if storm.stage > 0 {
      symbol("Next safe area") { l.arc($0, radius: 8, width: 2.5, start: 0, end: 2 * .pi, color: Theme.snow(a)) }
      symbol("The storm") { flake($0, 19, Theme.ice(a)) }
    }
    if !c.trains.isEmpty {
      symbol("Trains, stay off the tracks") { m in
        for (i, n) in ["green", "orange", "commuter"].enumerated() { let q = m + Point(0, Float(i - 1) * 6); l.line(q - Point(10, 0), q + Point(10, 0), width: 4, color: Self.trainInk(n)(a)) }
      }
    }
    if s.airship.active { symbol("Airship route") { dashes($0 - Point(11, 0), $0 + Point(11, 0), 3, on: 6, off: 3.5, Theme.snow(a)) } }
    if s.containers.contains(where: { $0.kind == ContainerState.supplyCrate && !$0.opened }) { symbol("Supply crate") { icon("icons/crate", $0, 20, Theme.amber(a)) } }
    if let m = c.marks.last(where: { $0.kind == .place }) {
      if let p = viewed { put("\(Int(simd_distance(p.position, m.position))) m", right, y, 15, .heavy, .right, Theme.snow(a)) }
      symbol("Your mark") { flag($0 + Point(-5, 9), 18, m.ink(a)) }
    }
    // The best places to search that the storm has not reached, with the way there.
    let from = viewed.map { ground($0.position) }, room = Int((at.y + h - 100 - y) / 26)
    let spots = c.manifest.pois.filter { $0.lootTier > 1.25 && (storm.stage == 0 || simd_distance(ground($0.center), storm.center) < storm.radius) }
      .sorted { ($0.lootTier, $0.name) > ($1.lootTier, $1.name) }.prefix(max(0, min(room, 6)))
    if spots.count > 1 {
      rule()
      put("WORTH A VISIT", x, y, 11, .bold, .left, Theme.haze(a))
      y += 27
      for p in spots {
        let metres = from.map { simd_distance(ground(p.center), $0) } ?? 0, away = metres < p.radius ? "Here" : "\(Int(metres)) m"
        put(away, right, y, 15, .heavy, .right, Theme.snow(a))
        put(text.fitted(p.name, 14, .medium, right - x - text.width(away, 15, .heavy) - 12), x, y, 14, .medium, .left, Theme.mist(a))
        y += 26
      }
    }
    y += 14
    let kw = key(binding(.map), x, y, height: 24, alpha: a)
    put("Close", x + kw + 9, y, 14, .medium, .left, Theme.mist(a))
    // The panel goes underneath, as tall as its content.
    let content = Array(l.commands[first...])
    l.commands.removeSubrange(first...)
    panel(at, Point(at.x + w, min(y + 32, at.y + h)), radius: 12, alpha: a, density: 0.84)
    l.commands += content
  }

  static func trim(_ v: Float) -> String { v.rounded() == v ? "\(Int(v))" : "\(Int(v)).\(Int((v * 10).rounded()) % 10)" }

  /// Breaks a text into lines at spaces.
  func split(_ s: String, _ size: Float, _ font: HUDFont, _ limit: Float) -> [String] {
    var out: [String] = [], line = ""
    for word in s.split(separator: " ") {
      let next = line.isEmpty ? String(word) : line + " " + word
      if !line.isEmpty, text.width(next, size, font) > limit { out.append(line); line = String(word) } else { line = next }
    }
    if !line.isEmpty { out.append(line) }
    return out
  }
}

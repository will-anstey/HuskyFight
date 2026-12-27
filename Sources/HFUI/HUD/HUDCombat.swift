import Foundation
import HFCore
import HFSim
import simd

// Everything around the centre of the screen: crosshair, hit feedback, incoming damage, progress rings.

extension HUDLayout {
  var center: Point { Point(W / 2, H / 2) }

  /// A line with a dark rim, readable on snow and at night.
  func stroke(_ a: Point, _ b: Point, _ width: Float, _ ink: RGBA) {
    let d = simd_normalize(b - a) * 1.25
    l.line(a - d, b + d, width: width + 2.5, color: Theme.night(0.5 * ink.w))
    l.line(a, b, width: width, color: ink)
  }

  func ring(_ o: Point, _ radius: Float, _ width: Float, _ start: Float, _ end: Float, _ ink: RGBA) {
    let pad = 1.25 / radius
    l.arc(o, radius: radius, width: width + 2.5, start: start - pad, end: end + pad, color: Theme.night(0.5 * ink.w))
    l.arc(o, radius: radius, width: width, start: start, end: end, color: ink)
  }

  func dot(_ o: Point, _ size: Float, _ ink: RGBA) {
    let s = size / 2
    l.rect(o - s - 1.25, o + s + 1.25, radius: s + 1.25, color: Theme.night(0.5 * ink.w))
    l.rect(o - s, o + s, radius: s, color: ink)
  }

  func crosshair(_ p: PlayerState) {
    let o = center, item = p.activeItem, kind = item.kind
    let focal = H * 0.5 / tan(max(0.12, c.camera.fovY) * 0.5)
    gap = approach(gap, min(tan(min(p.spread, 0.5)) * focal, H * 0.16), 30)
    let g = max(3, gap)
    let busy = p.action == .using || p.action == .reloading || p.action == .equipping
    let empty = kind.isWeapon && kind != .hockeyStick && item.loaded == 0
    let ink = (empty ? Theme.redBright : c.settings.crosshair.ink)(busy ? 0.45 : p.sprinting ? 0.55 : 0.95)
    let up = Point(0, -1), right = Point(1, 0)

    switch kind {
    case .frostbite:
      for d in [up, -up, right, -right] { stroke(o + d * (g + 1), o + d * (g + 7), 2, ink) }
    case .flurry:
      for d in [-up, right, -right] { stroke(o + d * (g + 1), o + d * (g + 8), 2, ink) }
      dot(o, 2.5, ink)
    case .blizzard:
      for d in [up, -up, right, -right] { stroke(o + d * (g + 2), o + d * (g + 11), 2, ink) }
      dot(o, 2.5, ink)
    case .snowblower:
      // The pellets fall inside the ring.
      let r = max(12, gap)
      for i in 0..<4 { let a = Float(i) * .pi / 2 + .pi / 4; ring(o, r, 2.5, a - 0.42, a + 0.42, ink) }
      dot(o, 2.5, ink)
    case .slapshot:
      // The puck drops: rungs for longer shots.
      let r = max(9, gap)
      ring(o, r, 2, -0.7, 0.7, ink)
      for (i, w) in [Float(8), 6, 4].enumerated() { let y = r + 4 + Float(i) * 9; stroke(o + Point(-w, y), o + Point(w, y), 2, ink) }
      dot(o, 2.5, ink)
    case .icicle:
      let long: Float = p.aiming ? H * 0.17 : 14
      for d in [up, -up, right, -right] {
        stroke(o + d * (g + 4), o + d * (g + 4 + long), p.aiming ? 1.25 : 1.75, ink)
      }
      if p.aiming {
        for i in 1...3 { let y = g + 4 + Float(i) * long / 4; stroke(o + Point(-5, y), o + Point(5, y), 1.25, ink) }
      }
      dot(o, p.aiming ? 1.75 : 2.5, p.aiming ? Theme.redBright(ink.w) : ink)
    case .teeCannon:
      let r = max(16, gap)
      ring(o, r, 2.5, .pi / 2 - 0.62, .pi / 2 + 0.62, ink)
      ring(o, r, 2.5, -.pi / 2 - 0.62, -.pi / 2 + 0.62, ink)
      stroke(o + Point(-4, r + 6), o + Point(4, r + 6), 2, ink)
      dot(o, 2.5, ink)
    case .slushBomb, .steamCan, .squeakyToy:
      for i in 0..<3 { let a = Float(i) * 2 * .pi / 3; ring(o, 13, 2, a - 0.5, a + 0.5, ink) }
      dot(o, 3, ink)
    case .hockeyStick, .none:
      ring(o, 11, 2, .pi / 2 - 0.5, .pi / 2 + 0.5, ink)
      ring(o, 11, 2, -.pi / 2 - 0.5, -.pi / 2 + 0.5, ink)
      dot(o, 3, ink)
    default:
      dot(o, 3.5, ink)
    }
    hitMarkers(o)
    actionRing(p, o)
    if empty, !busy { reloadHint(p, item) }
  }

  private func hitMarkers(_ o: Point) {
    for h in hits {
      let life: Float = h.kind == .knockout ? 0.55 : 0.28, t = h.age / life
      let pop = 1 + 0.45 * pow(1 - min(1, h.age / 0.09), 2), fade = 1 - smoothstep01((t - 0.45) / 0.55)
      let ink: Ink = switch h.kind { case .body: Theme.snow; case .head: Theme.amber; case .armor: Theme.ice; case .knockout: Theme.redBright }
      let near: Float = (h.kind == .knockout ? 9 : 7) * pop, far: Float = (h.kind == .knockout ? 21 : 15) * pop
      for d in [Point(1, 1), Point(-1, 1), Point(1, -1), Point(-1, -1)] {
        let n = d * 0.70711
        stroke(o + n * near, o + n * far, h.kind == .knockout ? 3.25 : 2.5, ink(fade))
      }
      if h.kind == .knockout { ring(o, 26 + 14 * t, 2.5, 0, 2 * .pi, ink(fade * 0.7)) }
    }
  }

  private func actionRing(_ p: PlayerState, _ o: Point) {
    guard p.action == .using || p.action == .reloading, p.actionDuration > 0 else { return }
    let done = saturate(1 - p.actionRemaining / p.actionDuration), using = p.action == .using
    let ink = using ? Theme.ice : Theme.snow
    ring(o, 30, 4, 0, 2 * .pi, Theme.night(0.35))
    l.arc(o, radius: 30, width: 4, start: 0, end: 2 * .pi, color: Theme.frost(0.22))
    l.arc(o, radius: 30, width: 4, start: 0, end: 2 * .pi * done, color: ink(1))
    let label = using ? p.activeItem.kind.verb : "Reloading"
    let tenths = Int((p.actionRemaining * 10).rounded(.up)), seconds = "\(tenths / 10).\(tenths % 10)"
    let w = text.width(label, 14, .bold) + 8 + text.width(seconds, 15, .heavy)
    let x = o.x - w / 2, y = o.y + 52
    put(label, x, y, 14, .bold, .left, Theme.snow(1), shadow: 0.9)
    put(seconds, x + w, y, 15, .heavy, .right, ink(1), shadow: 0.9)
  }

  private func reloadHint(_ p: PlayerState, _ item: ItemStack) {
    guard let f = WeaponFacts(item), f.ammo != .none else { return }
    let reserve = p.reserve[Int(f.ammo.rawValue) - 50], y = center.y + 52
    if reserve > 0 {
      let k = binding(.reload), kw = keyWidth(k, height: 24), w = kw + 8 + text.width("Reload", 15, .bold), x = center.x - w / 2
      key(k, x, y, height: 24)
      put("Reload", x + kw + 8, y, 15, .bold, .left, Theme.snow(0.75 + 0.25 * pulse(1.6)), shadow: 0.9)
    } else {
      put("Out of \(f.ammo.title.lowercased())", center.x, y, 15, .bold, .center, Theme.redBright(1), shadow: 0.9)
    }
  }

  func damageNumbers() {
    guard c.settings.damageNumbers else { return }
    var taken: [(Point, Point)] = []
    for n in numbers {
      guard let at = c.project(n.position) else { continue }
      let rise = 1 - pow(1 - min(1, n.age / 0.9), 3), pop = 1 + 0.5 * pow(1 - min(1, n.age / 0.12), 2)
      let fade = 1 - smoothstep01((n.age - 0.65) / 0.45)
      let ink: Ink = n.head ? Theme.amber : n.armor ? Theme.ice : Theme.snow
      let label = "\(Int(n.amount.rounded()))", size: Float = n.head ? 26 : 21
      var p = at / scale + Point(20 + n.drift * 16, -16 - rise * 34)
      // Two targets close together: the later number moves up.
      let half = Point(text.width(label, size, .heavy) / 2 + 3, size * 0.44)
      while taken.contains(where: { all(p - half .< $0.1) && all(p + half .> $0.0) }) { p.y -= size * 0.5 }
      taken.append((p - half, p + half))
      put(label, p.x, p.y, size * pop, .heavy, .center, ink(fade), shadow: 1)
      if n.broke {
        let q = p + Point(half.x + 9, 0)
        icon("icons/shield", q, 17, Theme.night(0.7 * fade))
        icon("icons/shield", q, 14, Theme.ice(fade))
        l.line(q + Point(-1, -6), q + Point(-2.5, 0), width: 1.75, color: Theme.night(fade))
        l.line(q + Point(-2.5, 0), q + Point(2, 1), width: 1.75, color: Theme.night(fade))
        l.line(q + Point(2, 1), q + Point(0, 7), width: 1.75, color: Theme.night(fade))
      }
    }
  }

  func threatArcs() {
    let yaw = c.camera.yaw, o = center, r = min(150, H * 0.2)
    for t in threats {
      let d = t.from - c.camera.position
      let a = wrapAngle(atan2(d.x, -d.z) - yaw), fade = (1 - smoothstep01((t.age - 0.5) / 0.9)) * t.strength
      let kick = r + 10 * (1 - min(1, t.age / 0.14))
      l.arc(o, radius: kick, width: 15, start: a - 0.36, end: a + 0.36, color: Theme.night(0.26 * fade))
      for (half, alpha) in [(Float(0.34), Float(0.35)), (0.24, 0.45), (0.13, 0.7)] {
        l.arc(o, radius: kick, width: 9, start: a - half, end: a + half, color: Theme.redBright(alpha * fade))
      }
      let tip = o + Point(sin(a), -cos(a)) * (kick + 15)
      l.image("fx/triangle", tip - Point(8, 5), tip + Point(8, 5), rotation: a, tint: Theme.redBright(0.95 * fade))
    }
  }

  func knockoutNotice() {
    guard let n = notice, mapOpen < 0.3, boardOpen < 0.3 else { return }
    let alpha = smoothstep01(n.age / 0.12) * (1 - smoothstep01((n.age - 2.1) / 0.5))
    let y = H * 0.665 + 10 * (1 - smoothstep01(n.age / 0.18)), size: Float = 19
    let name = text.fitted(n.name, size, .heavy, 260), rest = n.text
    let w = text.width(name, size, .heavy) + 7 + text.width(rest, size, .heavy), x = W / 2 - w / 2
    band(W / 2 - w / 2 - 100, W / 2 + w / 2 + 84, y, 18, alpha)
    icon("icons/whirl", Point(x - 20, y), 24, Theme.redBright(alpha), rotation: n.age * 2.4)
    put(name, x, y, size, .heavy, .left, Theme.snow(alpha), shadow: 0.7)
    put(rest, x + w, y, size, .heavy, .right, Theme.redBright(alpha), shadow: 0.7)
  }
}

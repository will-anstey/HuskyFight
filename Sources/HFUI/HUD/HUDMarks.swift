import Foundation
import HFCore
import HFSim
import simd

/// A spot that the player has pointed out. The HUD shows it in the view, on the compass and on both maps.
public struct HUDMark: Sendable, Equatable {
  public enum Kind: Sendable, Equatable {
    case place
    /// Somebody was seen here.
    case danger
    case item(ItemStack)
  }

  public var position: SIMD3<Float>
  public var kind: Kind
  /// Seconds since it was set.
  public var age: Float = 0
  public init(position: SIMD3<Float>, kind: Kind = .place) { self.position = position; self.kind = kind }

  var ink: Ink {
    switch kind {
    case .place: Theme.snow
    case .danger: Theme.redBright
    case .item(let s): s.kind.isAmmo ? Theme.frost : s.rarity.ink
    }
  }
}

/// Keeps the player's marks. On the game thread:
///
///     if raw.pressed.contains(key for GameAction.mark) { marks.press(camera: c, hit: hit, kind: kind) }
///     marks.advance(dt, viewer: feet)
///     context.marks = marks.list
public struct MarkKeeper: Sendable {
  public private(set) var list: [HUDMark] = []
  public init() {}

  /// `hit` is the first thing along the view, nil for the sky. Pointing at a mark takes it away again.
  public mutating func press(camera: CameraState, hit: SIMD3<Float>?, kind: HUDMark.Kind = .place) {
    let view = direction(yaw: camera.yaw, pitch: camera.pitch)
    func aimedAt(_ m: HUDMark) -> Bool {
      let d = m.position - camera.position, n = simd_length(d)
      return n > 0.5 && simd_dot(d / n, view) > cos(radians(2))
    }
    if let i = list.firstIndex(where: aimedAt) { list.remove(at: i); return }
    guard let hit else { return }
    // One place, one item, and up to three sightings.
    switch kind {
    case .place: list.removeAll { $0.kind == .place }
    case .danger: if list.filter({ $0.kind == .danger }).count > 2, let i = list.firstIndex(where: { $0.kind == .danger }) { list.remove(at: i) }
    case .item: list.removeAll { if case .item = $0.kind { true } else { false } }
    }
    list.append(HUDMark(position: hit, kind: kind))
  }

  /// Sightings grow old, and a place that was reached has done its job.
  public mutating func advance(_ dt: Float, viewer: SIMD3<Float>) {
    for i in list.indices { list[i].age += dt }
    list.removeAll { m in
      switch m.kind {
      case .danger: m.age > 15
      case .place: m.age > 1 && simd_distance(m.position, viewer) < 4
      case .item: m.age > 1 && simd_distance(m.position, viewer) < 1.6
      }
    }
  }
}

extension HUDLayout {
  /// A flag on a pole that stands on `foot`.
  func flag(_ foot: Point, _ size: Float, _ ink: RGBA) {
    let top = foot - Point(0, size), w = max(1.5, size * 0.09), cloth = Point(size * 0.78, size * 0.46), dark = Theme.night(0.8 * ink.w)
    l.line(foot + Point(0, 1), top - Point(0, 1), width: w + 2.4, color: dark)
    slant(top - Point(1.4, 1.4), top + cloth + Point(1.8, 1.4), dark)
    l.line(foot, top, width: w, color: ink)
    slant(top, top + cloth, ink)
  }

  /// Marks and supply crates where they are in the world, with their distance.
  func flags(_ p: PlayerState) {
    let eye = c.camera.position
    /// Nothing in the way of the crosshair.
    func clear(_ q: Point) -> Float { (p.aiming ? 0.25 : 0.45) + (p.aiming ? 0.6 : 0.55) * smoothstep01((simd_distance(q, center) - 34) / 60) }
    func spot(_ w: SIMD3<Float>) -> (Point, String)? {
      guard let at = c.project(w) else { return nil }
      let q = at / scale
      guard q.x > 24, q.x < W - 60, q.y > 90, q.y < floor - 40 else { return nil }
      return (q, "\(Int(simd_distance(w, eye).rounded())) m")
    }
    for m in c.marks {
      guard let (q, away) = spot(m.position) else { continue }
      let a = clear(q - Point(0, 14)) * smoothstep01(m.age / 0.12), pop = 1 + 0.5 * pow(1 - min(1, m.age / 0.25), 2), ink = m.ink
      if case .item(let s) = m.kind {
        icon(s.kind.icon, q - Point(0, 26), 30 * pop, Theme.snow(a))
        l.line(q, q - Point(0, 9), width: 2, color: ink(a))
        put(away, q.x + 19, q.y - 25, 13, .bold, .left, ink(a), shadow: 1)
      } else {
        l.rect(q - 2.5, q + 2.5, radius: 2.5, color: ink(a), border: 1, borderColor: Theme.night(0.8 * a))
        flag(q, 25 * pop, ink(a))
        put(away, q.x + 25, q.y - 18.5, 13, .bold, .left, ink(a), shadow: 1)
      }
    }
    for box in c.state.containers where box.kind == ContainerState.supplyCrate && !box.opened {
      let metres = simd_distance(box.position, eye)
      guard metres > 9, metres < 260 || box.fallSpeed > 0, let (q, away) = spot(box.position + SIMD3(0, 1.6, 0)) else { continue }
      let a = clear(q - Point(0, 16)) * (metres < 14 ? (metres - 9) / 5 : 1)
      icon("icons/crate", q - Point(0, 17), 27, Theme.night(0.75 * a))
      icon("icons/crate", q - Point(0, 17), 23, Theme.amber(a))
      put(away, q.x + 16, q.y - 17, 13, .bold, .left, Theme.amber(a), shadow: 1)
    }
  }
}

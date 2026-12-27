import HFCore
import simd

extension GlassPane {
  /// What its triangles are for a query while it is whole.
  var mask: SurfaceMask { isOnSomething ? .fittings : .glass }
}

/// Glass that broke and has not been turned into an event yet.
public struct BrokenGlass: Sendable, Equatable {
  /// CollisionWorld.noPane for the glass of a door.
  public var pane: UInt32
  /// Index into CampusWorld.doors, or -1.
  public var door: Int
  /// Its middle, and the side to which the pieces fly.
  public var position, normal: SIMD3<Float>
  public var size: Float
}

// The host breaks glass, and a client breaks what its own player breaks at once, with the same functions: PlayerTick.step and
// Ballistics.trace call `breakPane` and report the events. When the host's event arrives later, `breakPane` returns false and
// there is nothing left to do. What the LAN has to carry is MatchState.brokenPanes and DoorState.broken. The list only grows: a train
// takes the numbers of its panes with it when it leaves, and the next one has others.
extension CollisionWorld {
  public static let noPane = UInt32.max

  /// How many numbers there are for panes: those of the campus, and after them those of trains and lifts.
  public var paneCount: Int { panes.count + movers.paneCount }

  /// A pane where it is now. Nil for a number that does not exist, and when its train is not on the way.
  public func pane(_ i: Int) -> GlassPane? { i < panes.count ? i >= 0 ? panes[i] : nil : movers.pane(i) }

  public func isPaneBroken(_ i: Int) -> Bool { paneBits[i >> 6] >> UInt64(i & 63) & 1 != 0 }

  /// From now on the pane stops nothing: no people, no rounds, no sight. False when it was broken already, or does not exist.
  /// The pieces fly towards `d`, or away from the thing that the glass was on.
  @discardableResult
  public func breakPane(_ i: Int, towards d: SIMD3<Float> = .zero) -> Bool {
    guard let g = pane(i), !isPaneBroken(i) else { return false }
    clear(i)
    let n = g.normal
    let away = g.isOnSomething ? g.cover < 0 && simd_dot(n, d) > 0 : simd_dot(n, d) < 0
    shattered.append(BrokenGlass(pane: UInt32(i), door: -1, position: g.center, normal: away ? -n : n, size: g.size))
    return true
  }

  /// Makes exactly these panes broken and all others whole, without any report. Costs time only for what changes hands.
  public func setBrokenPanes(_ list: [UInt32]) {
    guard list != brokenPanes else { return }
    for i in brokenPanes { restore(Int(i)) }
    brokenPanes.removeAll(keepingCapacity: true)
    for i in list where Int(i) < paneCount && !isPaneBroken(Int(i)) { clear(Int(i)) }
  }

  private func clear(_ i: Int) {
    paneBits[i >> 6] |= 1 << UInt64(i & 63)
    brokenPanes.append(UInt32(i))
    // Trains and lifts are plain boxes, so nothing changes in what stops people and rounds.
    if i >= panes.count { return }
    for k in paneStart[i]..<paneStart[i + 1] { let t = Int(paneTriangles[Int(k)]); triangles[t >> 2].bits[t & 3] = 0 }
  }

  private func restore(_ i: Int) {
    paneBits[i >> 6] &= ~(1 << UInt64(i & 63))
    if i >= panes.count { return }
    for k in paneStart[i]..<paneStart[i + 1] { let t = Int(paneTriangles[Int(k)]); triangles[t >> 2].bits[t & 3] = panes[i].mask.rawValue }
  }

  /// Breaks the glass of a door. Through a glass door the way is free then; a wooden door with a pane in it stays a door.
  @discardableResult
  public func breakDoor(_ i: Int, towards d: SIMD3<Float> = .zero) -> Bool {
    guard i >= 0, i < doors.count, doors[i].hasGlass, !doorBroken[i] else { return false }
    setDoorBroken(i, true)
    let k = doors[i], leaf = k.leaves(angle: doorAngles[i]).first, n = forward(yaw: leaf.yaw)
    shattered.append(BrokenGlass(pane: Self.noPane, door: i, position: k.kind == .double ? k.position + SIMD3(0, k.height / 2, 0) : leaf.center,
                                 normal: simd_dot(n, d) < 0 ? -n : n, size: k.isGlass ? (k.width * k.height).squareRoot() : 0.6))
    return true
  }

  /// Breaks whatever glass a query met. False for glass that cannot break and for everything else.
  @discardableResult
  public func breakGlass(_ h: RayHit, towards d: SIMD3<Float>) -> Bool {
    guard h.surface == .glass else { return false }
    return h.door >= 0 ? breakDoor(h.door, towards: d) : h.pane >= 0 && breakPane(h.pane, towards: d)
  }

  /// A round has met something solid. Is it the simple shape of something with glass, and would the round go on into a pane of it?
  /// radius: of the thing that was moved, if h comes from `sphereCast`.
  public func fitting(under h: RayHit, along d: SIMD3<Float>, radius: Float = 0) -> RayHit? {
    guard h.pane < 0, h.door < 0 else { return nil }
    guard h.chunk >= 0 else { return movers.fitting(under: h, along: d, radius: radius) }
    let back: Float = 0.02, from = h.position - d * back, reach: Float = 0.6
    guard var g = radius > 0 ? sphereCast(from: from, direction: d, radius: radius, maxDistance: reach, mask: .fittings) : raycast(from: from, direction: d, maxDistance: reach, mask: .fittings),
          g.pane >= 0 else { return nil }
    // From the side that it can be seen from, and not through a wall that happens to stand there.
    let p = panes[g.pane], n = p.normal, depth = simd_dot(h.position - g.position, n)
    guard p.cover < 0 ? abs(depth) < 0.02 - p.cover : simd_dot(n, d) < 0 && depth < p.cover + 0.02 else { return nil }
    g.distance += h.distance - back
    return g
  }

  /// Is a pane open to a blast?
  public func isExposed(_ i: Int, to c: SIMD3<Float>) -> Bool {
    guard let g = pane(i) else { return false }
    let at = g.closest(to: c), front = simd_dot(c - g.center, g.normal)
    guard g.isOnSomething else { return lineOfSight(from: c, to: at) }
    return (front > 0 || g.cover < 0) && lineOfSight(from: c, to: at + g.normal * (front > 0 ? 1 : -1) * (abs(g.cover) + 0.02))
  }

  /// Whole panes within a distance, by their number.
  public func panes(near c: SIMD3<Float>, radius: Float) -> [Int] {
    var found: Set<Int> = []
    visit(AABB(min: c - radius, max: c + radius), mask: SurfaceMask.glass.union(.fittings).rawValue) { s in
      if case .triangle(let p, let i) = s { let n = pane(of: p, i); if n >= 0 { found.insert(n) } }
      return false
    }
    return found.filter { simd_distance(panes[$0].closest(to: c), c) < radius }.sorted() + movers.panes(near: c, radius: radius)
  }

  /// Doors with whole glass within a distance, by their number.
  public func glassDoors(near c: SIMD3<Float>, radius: Float) -> [Int] {
    var found: Set<Int> = []
    visit(AABB(min: c - radius, max: c + radius), mask: SurfaceMask.glass.union(.doors).rawValue) { s in
      if case .box(let p, let i) = s, isDoorPacket(p) { found.insert(Int(p.pointee.owner[i])) }
      return false
    }
    return found.sorted()
  }

  /// Empties the list of what broke since the last call.
  public func takeShattered() -> [BrokenGlass] {
    guard !shattered.isEmpty else { return [] }
    defer { shattered.removeAll(keepingCapacity: true) }
    return shattered
  }
}

extension DoorDef {
  /// The whole leaf is glass.
  public var isGlass: Bool { surface == .glass }
  public var hasGlass: Bool { prefab.contains("glass") }
  /// The pane in a wooden door: shares of the leaf's width from the hinge, and of its height.
  static let light = (x0: Float(0.547), x1: Float(0.832), y0: Float(0.333))
}

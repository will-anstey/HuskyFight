import HFCore
import simd

/// Everything about a player that decides whether a shot hits.
public struct Pose: Sendable, Equatable {
  /// Feet.
  public var position = SIMD3<Float>(0, 0, 0)
  public var yaw: Float = 0
  public var crouch: Float = 0
  public var mode = MoveMode.aboard

  public init() {}
  public init(_ p: PlayerState) { position = p.position; yaw = p.yaw; crouch = p.crouch; mode = p.mode }

  /// Nobody can hit players in the airship or players who are out.
  public var isTarget: Bool { mode != .aboard && mode != .eliminated }

  static func blend(_ a: Pose, _ b: Pose, _ t: Float) -> Pose {
    // Not across a jump of place or a change of posture.
    if a.mode != b.mode || simd_distance_squared(a.position, b.position) > 9 { return t < 0.5 ? a : b }
    var r = a
    r.position = lerp(a.position, b.position, t)
    r.yaw = lerpAngle(a.yaw, b.yaw, t)
    r.crouch = lerp(a.crouch, b.crouch, t)
    return r
  }
}

/// Head, torso and legs as capsules, for the posture somebody is in.
public struct HitBody: Sendable {
  public enum Part: UInt8, Sendable, CaseIterable { case head = 0, torso, legs }

  public struct Hit: Sendable {
    public var distance: Float
    public var part: Part
  }

  public struct Capsule: Sendable {
    public var a: SIMD3<Float>
    public var b: SIMD3<Float>
    public var radius: Float
  }

  public let head: Capsule
  public let torso: Capsule
  public let legs: Capsule

  public init(_ p: Pose) {
    let f = forward(yaw: p.yaw), o = p.position
    func at(_ y: Float, _ ahead: Float = 0) -> SIMD3<Float> { o + SIMD3(f.x * ahead, y, f.z * ahead) }
    if p.mode == .skydiving {
      // Belly down, head first.
      head = Capsule(a: at(1.08, 0.62), b: at(1.08, 0.7), radius: 0.17)
      torso = Capsule(a: at(1, -0.12), b: at(1, 0.32), radius: 0.26)
      legs = Capsule(a: at(1, -0.3), b: at(1.05, -0.85), radius: 0.22)
      return
    }
    let c = p.crouch
    head = Capsule(a: at(lerp(1.58, 1.03, c), 0.12 * c), b: at(lerp(1.67, 1.1, c), 0.12 * c), radius: 0.165)
    torso = Capsule(a: at(lerp(0.92, 0.58, c)), b: at(lerp(1.34, 0.86, c), 0.06 * c), radius: 0.25)
    legs = Capsule(a: at(0.2), b: at(lerp(0.8, 0.42, c)), radius: lerp(0.2, 0.26, c))
  }

  public subscript(_ part: Part) -> Capsule { switch part { case .head: head; case .torso: torso; case .legs: legs } }

  /// The first part that a ray meets. `extra` thickens the ray.
  public func raycast(from o: SIMD3<Float>, direction d: SIMD3<Float>, maxDistance: Float, extra: Float = 0) -> Hit? {
    var best: Hit?
    for part in [.head, .torso, .legs] as InlineArray<3, Part> {
      if let t = Self.ray(o, d, self[part], extra), t < (best?.distance ?? maxDistance) { best = Hit(distance: t, part: part) }
    }
    return best
  }

  /// The nearest point on the skin, and how far away it is. 0 inside.
  public func closest(to q: SIMD3<Float>) -> (point: SIMD3<Float>, distance: Float) {
    var best = (point: q, distance: Float.infinity)
    for part in [.head, .torso, .legs] as InlineArray<3, Part> {
      let c = self[part], axis = c.b - c.a
      let p = c.a + axis * saturate(simd_dot(q - c.a, axis) / max(simd_length_squared(axis), 1e-9)), v = q - p, l = simd_length(v), d = max(0, l - c.radius)
      if d < best.distance { best = (l > 1e-4 ? p + v * (min(c.radius, l) / l) : p, d) }
    }
    return best
  }

  /// For CameraRig.aim: how far away the first of these players along a ray is.
  public static func nearest(among players: [PlayerState], except id: PlayerID) -> (SIMD3<Float>, SIMD3<Float>, Float) -> Float? {
    { o, d, limit in
      var best: Float?
      for p in players where p.id != id {
        let pose = Pose(p)
        guard pose.isTarget, mayHit(pose, from: o, d, best ?? limit) else { continue }
        if let h = HitBody(pose).raycast(from: o, direction: d, maxDistance: best ?? limit) { best = h.distance }
      }
      return best
    }
  }

  /// A quick test before looking at the capsules: does the ray pass near the body at all?
  @inline(__always)
  static func mayHit(_ p: Pose, from o: SIMD3<Float>, _ d: SIMD3<Float>, _ limit: Float, extra: Float = 0) -> Bool {
    let v = p.position + SIMD3(0, 0.95, 0) - o, along = min(max(simd_dot(v, d), 0), limit), r = 1.15 + extra
    return simd_length_squared(v - d * along) < r * r
  }

  private static func ray(_ o: SIMD3<Float>, _ d: SIMD3<Float>, _ c: Capsule, _ extra: Float) -> Float? {
    let r = c.radius + extra, ba = c.b - c.a, oa = o - c.a
    let baba = simd_dot(ba, ba), bard = simd_dot(ba, d), baoa = simd_dot(ba, oa)
    // Fired from within, at arm's length.
    let inside = oa - ba * saturate(baoa / baba)
    if simd_length_squared(inside) < r * r { return 0 }
    func ball(_ v: SIMD3<Float>) -> Float? {
      let b = simd_dot(d, v), h = b * b - simd_dot(v, v) + r * r
      guard h > 0 else { return nil }
      let t = -b - h.squareRoot()
      return t >= 0 ? t : nil
    }
    let a = baba - bard * bard
    if a > 1e-5 * baba {
      let b = baba * simd_dot(d, oa) - baoa * bard, k = baba * simd_dot(oa, oa) - baoa * baoa - r * r * baba, h = b * b - a * k
      guard h >= 0 else { return nil }
      let t = (-b - h.squareRoot()) / a, y = baoa + t * bard
      if y > 0, y < baba { return t >= 0 ? t : nil }
      return ball(y <= 0 ? oa : o - c.b)
    }
    // Along the axis.
    return bard > 0 ? ball(oa) : ball(o - c.b)
  }
}

/// Where everybody was during the last half second. It allows shots to be judged by what the shooter saw.
struct PoseHistory {
  static let length = 32
  private var ring: [Pose] = []
  private var count = 0
  private var newest: UInt32 = 0
  private var filled = 0

  /// Starts over, as if everybody had always been where they are now.
  mutating func reset(_ players: [PlayerState], tick: UInt32) {
    count = players.count
    newest = tick
    filled = 1
    ring = [Pose](repeating: Pose(), count: count * Self.length)
    write(players, tick)
  }

  mutating func record(_ players: [PlayerState], tick: UInt32) {
    guard players.count == count, tick == newest &+ 1 else { reset(players, tick: tick); return }
    newest = tick
    filled = min(filled + 1, Self.length)
    write(players, tick)
  }

  private mutating func write(_ players: [PlayerState], _ tick: UInt32) {
    let row = Int(tick % UInt32(Self.length)) * count
    for i in 0..<count { ring[row + i] = Pose(players[i]) }
  }

  /// ticksAgo may have a fraction, and is limited to what is remembered.
  func pose(_ player: Int, ticksAgo: Float) -> Pose {
    let back = min(max(ticksAgo.isFinite ? ticksAgo : 0, 0), Float(filled - 1)), whole = Int(back)
    let near = at(player, whole)
    let t = back - Float(whole)
    return t < 1e-3 || whole + 1 >= filled ? near : Pose.blend(near, at(player, whole + 1), t)
  }

  @inline(__always) private func at(_ player: Int, _ back: Int) -> Pose { ring[Int((newest &- UInt32(back)) % UInt32(Self.length)) * count + player] }
}

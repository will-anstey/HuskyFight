import HFCore
import simd

/// The flights of steps in the world. Bodies walk on a smooth slope through the middles of the treads, see Tools/campus/steps.py.
/// This knows the treads themselves, so that feet can be set on what one sees.
public struct Steps: Sendable {
  struct Flight: Sendable {
    /// Middle of the lowest riser, on the floor below.
    var foot: SIMD3<Float>
    /// Direction of climbing seen from above, unit length.
    var way: SIMD2<Float>
    var half, rise, tread: Float
    var count: Int
    var run: Float { Float(count - 1) * tread }
  }

  private(set) var flights: [Flight] = []
  private var cells: [UInt64: [Int32]] = [:]
  public var count: Int { flights.count }

  /// Rows of nine numbers from a chunk file. Returns how many of them made no sense.
  mutating func add(_ v: [Float]) -> Int {
    var bad = 0
    for o in stride(from: 0, to: v.count - 8, by: 9) {
      let f = Flight(foot: SIMD3(v[o], v[o + 1], v[o + 2]), way: SIMD2(v[o + 3], v[o + 4]), half: v[o + 5], rise: v[o + 6], tread: v[o + 7], count: Int(max(0, min(v[o + 8], 1000))))
      guard abs(simd_length(f.way) - 1) < 0.01, f.half > 0.05, f.rise > 0.01, f.rise < 0.5, f.tread > 0.05, f.count > 0, f.foot.x.isFinite, f.foot.y.isFinite, f.foot.z.isFinite else { bad += 1; continue }
      let a = SIMD2(f.foot.x, f.foot.z), side = SIMD2(-f.way.y, f.way.x) * (f.half + 0.05), low = a - f.way * f.tread, high = a + f.way * (f.run + 0.05)
      let ends = [low - side, low + side, high - side, high + side], lo = ends.reduce(ends[0], simd_min), hi = ends.reduce(ends[0], simd_max)
      for x in SpatialGrid.index(lo.x)...SpatialGrid.index(hi.x) {
        for z in SpatialGrid.index(lo.y)...SpatialGrid.index(hi.y) { cells[SpatialGrid.key(x, z), default: []].append(Int32(flights.count)) }
      }
      flights.append(f)
    }
    return bad
  }

  /// Height of the tread at p, or of the floor just before the lowest one, if a flight passes there within reach of the height y.
  public func height(at p: SIMD3<Float>, near y: Float) -> Float? {
    guard let here = cells[SpatialGrid.key(SpatialGrid.index(p.x), SpatialGrid.index(p.z))] else { return nil }
    var best: Float?
    for i in here {
      let f = flights[Int(i)], d = SIMD2(p.x - f.foot.x, p.z - f.foot.z), s = simd_dot(d, f.way)
      guard s > -f.tread * 0.5, s < f.run + 0.02, abs(d.x * f.way.y - d.y * f.way.x) < f.half + 0.02 else { continue }
      let h = f.foot.y + (s < 0 ? 0 : Float(min(Int(s / f.tread) + 1, f.count)) * f.rise)
      if abs(h - y) < 0.35, abs(h - y) < abs((best ?? .infinity) - y) { best = h }
    }
    return best
  }

  /// The tread below the middle of a foot, and the way along the flight that puts all of the foot on it. Where a foot is longer than the tread,
  /// it keeps clear of the riser and hangs over the edge.
  func place(ankle a: SIMD3<Float>, ball b: SIMD3<Float>, near y: Float) -> (height: Float, shift: SIMD2<Float>)? {
    guard let here = cells[SpatialGrid.key(SpatialGrid.index(a.x), SpatialGrid.index(a.z))] else { return nil }
    var best: (height: Float, shift: SIMD2<Float>)?
    for i in here {
      let f = flights[Int(i)], d = SIMD2(a.x - f.foot.x, a.z - f.foot.z), v = SIMD2(b.x - a.x, b.z - a.z)
      guard abs(d.x * f.way.y - d.y * f.way.x) < f.half + 0.02 else { continue }
      // From behind the heel to the tip of the toes.
      let s = simd_dot(d, f.way), l = simd_dot(v, f.way), low = s + min(-0.5 * l, 1.55 * l), high = s + max(-0.5 * l, 1.55 * l), middle = (low + high) / 2
      guard middle > -0.2, middle < f.run + 0.2 else { continue }
      let k = middle < 0 ? -1 : min(Int(middle / f.tread), f.count - 1), h = f.foot.y + Float(k + 1) * f.rise
      guard abs(h - y) < 0.35, abs(h - y) < abs((best?.height ?? .infinity) - y) else { continue }
      let start = k < 0 ? -.infinity : Float(k) * f.tread, end = k == f.count - 1 ? .infinity : Float(k + 1) * f.tread
      var shift = min(0, end - high)
      if low + shift < start { shift += min(start - low - shift, end - high - shift) }
      best = (h, f.way * shift)
    }
    return best
  }
}

extension CollisionWorld {
  /// Where a foot finds its hold, by the places of its ankle and its ball: on a tread, which is level, or on the ground below the ankle.
  ///
  /// In motion the ball counts as well, because people climb on the front of their feet and let the heel hang over. A foot that stands goes onto
  /// the tread below its middle, and `shift` is how far it has to move to fit on there.
  public func hold(ankle: SIMD3<Float>, ball: SIMD3<Float>, stands: Bool) -> (height: Float, level: Bool, shift: SIMD2<Float>)? {
    guard let g = groundHeight(at: ankle) else { return nil }
    if stands { return steps.place(ankle: ankle, ball: ball, near: g).map { ($0.height, true, $0.shift) } ?? (g, false, .zero) }
    let a = steps.height(at: ankle, near: g), b = steps.height(at: ball, near: g)
    return a == nil && b == nil ? (g, false, .zero) : (max(a ?? g, b ?? -.infinity), true, .zero)
  }
}

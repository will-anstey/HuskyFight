import simd

/// One piece of glass that can break. All panes of the campus are numbered through: chunk after chunk in the order of the manifest, in every
/// chunk first its own, then those of its props in the order of the instances. After them come those of trains and lifts, see Movers.
/// Collision, the picture and the network go by that number.
public struct GlassPane: Sendable {
  public var center: SIMD3<Float>
  /// Unit vectors along its width and height.
  public var u, v: SIMD3<Float>
  public var halfWidth, halfHeight: Float
  /// 0 for glass that stands by itself and is in people's way until it breaks. Glass on something solid (the windows of a car, a mirror, a bottle on
  /// a shelf) is in nobody's way. Collision knows such things as plain boxes, and those may stick out in front of the glass that is drawn: by `cover`
  /// metres at most. Below 0 the same holds for its back, so that it breaks from every side; above 0 only from the side of `normal`.
  public var cover: Float

  public init(center: SIMD3<Float>, u: SIMD3<Float>, v: SIMD3<Float>, halfWidth: Float, halfHeight: Float, cover: Float = 0) {
    self.center = center; self.u = u; self.v = v; self.halfWidth = halfWidth; self.halfHeight = halfHeight; self.cover = cover
  }

  public var normal: SIMD3<Float> { let n = simd_cross(u, v), l = simd_length(n); return l > 1e-6 ? n / l : SIMD3(0, 0, 1) }
  /// Side in metres of a square with the same area.
  public var size: Float { 2 * (halfWidth * halfHeight).squareRoot() }
  public var isOnSomething: Bool { cover != 0 }

  /// The point of the pane that is nearest to p.
  public func closest(to p: SIMD3<Float>) -> SIMD3<Float> {
    let r = p - center
    return center + u * min(max(simd_dot(r, u), -halfWidth), halfWidth) + v * min(max(simd_dot(r, v), -halfHeight), halfHeight)
  }

  /// The array "panes" of a chunk or a prop: centre, half width, u, half height, v, cover.
  public static func list(_ f: HFAFile) throws -> [GlassPane] {
    guard f.has("panes") else { return [] }
    let g = try f.array("panes", as: Float.self)
    return stride(from: 0, to: g.count - 11, by: 12).map { o in
      GlassPane(center: SIMD3(g[o], g[o + 1], g[o + 2]), u: SIMD3(g[o + 4], g[o + 5], g[o + 6]), v: SIMD3(g[o + 8], g[o + 9], g[o + 10]),
                halfWidth: g[o + 3], halfHeight: g[o + 7], cover: g[o + 11])
    }
  }

  /// The pane of a prop that stands in the world. x, y and z are its axes, t its origin.
  public func placed(_ x: SIMD3<Float>, _ y: SIMD3<Float>, _ z: SIMD3<Float>, _ t: SIMD3<Float>) -> GlassPane {
    func turned(_ d: SIMD3<Float>) -> SIMD3<Float> { x * d.x + y * d.y + z * d.z }
    let a = turned(u), b = turned(v), w = max(simd_length(a), 1e-6), h = max(simd_length(b), 1e-6), n = turned(normal)
    var g = GlassPane(center: t + turned(center), u: a / w, v: b / h, halfWidth: halfWidth * w, halfHeight: halfHeight * h, cover: cover * simd_length(n))
    // In a mirrored prop the front would be the back.
    if simd_dot(g.normal, n) < 0 { g.u = -g.u }
    return g
  }

  public func placed(_ m: simd_float4x4) -> GlassPane {
    func axis(_ c: SIMD4<Float>) -> SIMD3<Float> { SIMD3(c.x, c.y, c.z) }
    return placed(axis(m.columns.0), axis(m.columns.1), axis(m.columns.2), axis(m.columns.3))
  }
}

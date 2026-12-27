import HFCore
import simd

/// Closest points between simple shapes.
enum Closest {
  /// After Ericson, Real-Time Collision Detection, 5.1.5.
  @inline(__always)
  static func pointOnTriangle(_ p: SIMD3<Float>, _ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>) -> SIMD3<Float> {
    let ab = b - a, ac = c - a, ap = p - a
    let d1 = simd_dot(ab, ap), d2 = simd_dot(ac, ap)
    if d1 <= 0, d2 <= 0 { return a }
    let bp = p - b, d3 = simd_dot(ab, bp), d4 = simd_dot(ac, bp)
    if d3 >= 0, d4 <= d3 { return b }
    let vc = d1 * d4 - d3 * d2
    if vc <= 0, d1 >= 0, d3 <= 0 { return a + ab * (d1 / (d1 - d3)) }
    let cp = p - c, d5 = simd_dot(ab, cp), d6 = simd_dot(ac, cp)
    if d6 >= 0, d5 <= d6 { return c }
    let vb = d5 * d2 - d1 * d6
    if vb <= 0, d2 >= 0, d6 <= 0 { return a + ac * (d2 / (d2 - d6)) }
    let va = d3 * d6 - d5 * d4
    if va <= 0, d4 - d3 >= 0, d5 - d6 >= 0 { return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))) }
    let k = 1 / (va + vb + vc)
    return a + ab * (vb * k) + ac * (vc * k)
  }

  /// Distance from a point to one box of a packet, 0 inside.
  @inline(__always)
  static func boxDistance(_ b: UnsafeMutablePointer<BoxPacket>, _ i: Int, _ p: SIMD3<Float>) -> Float {
    let c = b.pointee.cs[i], s = b.pointee.sn[i], r = p - SIMD3(b.pointee.cx[i], b.pointee.cy[i], b.pointee.cz[i])
    let l = SIMD3(r.x * c + r.z * s, r.y, r.z * c - r.x * s)
    return simd_length(simd_max(simd_abs(l) - SIMD3(b.pointee.hx[i], b.pointee.hy[i], b.pointee.hz[i]), .zero))
  }

  @inline(__always)
  static func segmentSegment(_ p1: SIMD3<Float>, _ q1: SIMD3<Float>, _ p2: SIMD3<Float>, _ q2: SIMD3<Float>) -> (SIMD3<Float>, SIMD3<Float>) {
    let d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2
    let a = simd_dot(d1, d1), e = simd_dot(d2, d2), f = simd_dot(d2, r)
    var s: Float = 0, t: Float = 0
    if a <= 1e-10 {
      t = e <= 1e-10 ? 0 : saturate(f / e)
    } else {
      let c = simd_dot(d1, r)
      if e <= 1e-10 { s = saturate(-c / a) } else {
        let b = simd_dot(d1, d2), denominator = a * e - b * b
        s = denominator > 1e-10 ? saturate((b * f - c * e) / denominator) : 0
        t = (b * s + f) / e
        if t < 0 { t = 0; s = saturate(-c / a) } else if t > 1 { t = 1; s = saturate((b - c) / a) }
      }
    }
    return (p1 + d1 * s, p2 + d2 * t)
  }

  struct Pair { var distance: Float; var onSegment, onTriangle: SIMD3<Float> }

  static func segmentTriangle(_ p: SIMD3<Float>, _ q: SIMD3<Float>, _ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>) -> Pair {
    let n = simd_cross(b - a, c - a)
    let dp = simd_dot(n, p - a), dq = simd_dot(n, q - a)
    if dp * dq <= 0, dp != dq {
      let x = p + (q - p) * (dp / (dp - dq))
      if simd_dot(simd_cross(b - a, x - a), n) >= 0, simd_dot(simd_cross(c - b, x - b), n) >= 0, simd_dot(simd_cross(a - c, x - c), n) >= 0 {
        return Pair(distance: 0, onSegment: x, onTriangle: x)
      }
    }
    var best = Pair(distance: .infinity, onSegment: p, onTriangle: a)
    func take(_ s: SIMD3<Float>, _ t: SIMD3<Float>) {
      let d = simd_length_squared(s - t)
      if d < best.distance { best = Pair(distance: d, onSegment: s, onTriangle: t) }
    }
    take(p, pointOnTriangle(p, a, b, c))
    if p != q {
      take(q, pointOnTriangle(q, a, b, c))
      var e = segmentSegment(p, q, a, b)
      take(e.0, e.1)
      e = segmentSegment(p, q, b, c)
      take(e.0, e.1)
      e = segmentSegment(p, q, c, a)
      take(e.0, e.1)
    }
    best.distance = best.distance.squareRoot()
    return best
  }
}

/// Exact sweeps of round shapes against convex ones.
///
/// The distance between two convex shapes, one of them moving in a straight line, is a convex function of time.
/// Newton steps on it therefore approach the first contact from the near side and never jump over it.
enum Sweep {
  struct Hit { var t: Float; var n: SIMD3<Float> }
  static let tolerance: Float = 5e-4

  @inline(__always)
  static func advance(_ limit: Float, _ radius: Float, _ measure: (Float) -> (distance: Float, normal: SIMD3<Float>, rate: Float)) -> Hit? {
    var t: Float = 0
    for _ in 0..<20 {
      let m = measure(t), gap = m.distance - radius
      if gap <= tolerance { return m.rate < -1e-5 ? Hit(t: t, n: m.normal) : nil }
      if m.rate >= -1e-6 { return nil }
      t -= gap / m.rate
      if t >= limit { return nil }
    }
    // Grazing: it converged slowly towards a touch.
    let m = measure(t)
    return m.distance - radius < 0.01 && m.rate < -1e-5 ? Hit(t: t, n: m.normal) : nil
  }

  /// In the box's own frame, with the box at the origin.
  @inline(__always)
  static func sphereBox(_ o: SIMD3<Float>, _ d: SIMD3<Float>, _ r: Float, _ h: SIMD3<Float>, _ limit: Float) -> Hit? {
    advance(limit, r) { t in
      let q = o + d * t, e = simd_abs(q) - h, outside = simd_max(e, .zero), l = simd_length(outside)
      var n = SIMD3<Float>.zero, distance = l
      if l > 1e-6 { n = outside / l; n = SIMD3(q.x < 0 ? -n.x : n.x, q.y < 0 ? -n.y : n.y, q.z < 0 ? -n.z : n.z) } else {
        let a = e.x >= e.y && e.x >= e.z ? 0 : e.y >= e.z ? 1 : 2
        n[a] = q[a] < 0 ? -1 : 1
        distance = e[a]
      }
      return (distance, n, simd_dot(n, d))
    }
  }

  @inline(__always)
  static func sphereTriangle(_ o: SIMD3<Float>, _ d: SIMD3<Float>, _ r: Float, _ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>, _ limit: Float) -> Hit? {
    advance(limit, r) { t in
      let q = o + d * t, v = q - Closest.pointOnTriangle(q, a, b, c), l = simd_length(v)
      let n = l > 1e-6 ? v / l : faceNormal(a, b, c, against: d)
      return (l, n, simd_dot(n, d))
    }
  }

  static func capsuleTriangle(_ lo: SIMD3<Float>, _ hi: SIMD3<Float>, _ d: SIMD3<Float>, _ r: Float, _ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>, _ limit: Float) -> Hit? {
    advance(limit, r) { t in
      let x = Closest.segmentTriangle(lo + d * t, hi + d * t, a, b, c), v = x.onSegment - x.onTriangle
      let n = x.distance > 1e-6 ? v / x.distance : faceNormal(a, b, c, against: d)
      return (x.distance, n, simd_dot(n, d))
    }
  }

  @inline(__always)
  static func faceNormal(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>, against d: SIMD3<Float>) -> SIMD3<Float> {
    let n = simd_normalize(simd_cross(b - a, c - a))
    return simd_dot(n, d) > 0 ? -n : n
  }
}

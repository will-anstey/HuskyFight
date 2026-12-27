import HFCore
import simd

/// Rotation as x, y, z, w. A plain vector, so that blending poses is ordinary arithmetic.
typealias Quat = SIMD4<Float>

extension SIMD4<Float> {
  static var still: Quat { Quat(0, 0, 0, 1) }
  @inline(__always) var xyz: SIMD3<Float> { unsafeBitCast(self, to: SIMD3<Float>.self) }
  @inline(__always) var inverse: Quat { self * Quat(-1, -1, -1, 1) }
  @inline(__always) var unit: Quat { self * (1 / Swift.max(simd_length_squared(self), 1e-20).squareRoot()) }
}

/// a after b.
@inline(__always) func turn(_ a: Quat, _ b: Quat) -> Quat {
  let u = a.xyz, v = b.xyz
  return Quat(v * a.w + u * b.w + simd_cross(u, v), a.w * b.w - simd_dot(u, v))
}

@inline(__always) func turn(_ q: Quat, _ v: SIMD3<Float>) -> SIMD3<Float> {
  let u = q.xyz, t = simd_cross(u, v) * 2
  return v + t * q.w + simd_cross(u, t)
}

@inline(__always) func about(_ axis: SIMD3<Float>, _ angle: Float) -> Quat { Quat(axis * sin(angle * 0.5), cos(angle * 0.5)) }
@inline(__always) func aboutX(_ a: Float) -> Quat { Quat(sin(a * 0.5), 0, 0, cos(a * 0.5)) }
@inline(__always) func aboutY(_ a: Float) -> Quat { Quat(0, sin(a * 0.5), 0, cos(a * 0.5)) }
@inline(__always) func aboutZ(_ a: Float) -> Quat { Quat(0, 0, sin(a * 0.5), cos(a * 0.5)) }
/// Game yaw turns clockwise seen from above, which is a negative turn about +Y.
@inline(__always) func heading(_ yaw: Float) -> Quat { aboutY(-yaw) }

/// Normalised blend along the shorter way.
@inline(__always) func mix(_ a: Quat, _ b: Quat, _ t: Float) -> Quat {
  let s: Float = simd_dot(a, b) < 0 ? -t : t
  return (a * (1 - t) + b * s).unit
}

/// Part of a rotation.
@inline(__always) func share(_ q: Quat, _ t: Float) -> Quat { mix(.still, q, t) }

/// Same rotation, turning by at most `limit` radians.
@inline(__always) func limited(_ q: Quat, _ limit: Float) -> Quat {
  let w = min(abs(q.w), 1), angle = 2 * acos(w)
  return angle > limit ? share(q, limit / angle) : q
}

/// Shortest turn that takes direction a to direction b. They need not have unit length.
@inline(__always) func arc(_ a: SIMD3<Float>, _ b: SIMD3<Float>) -> Quat {
  let k = (simd_length_squared(a) * simd_length_squared(b)).squareRoot(), w = k + simd_dot(a, b)
  if w < 1e-5 * k {
    let side = abs(a.x) > abs(a.z) ? SIMD3(-a.y, a.x, 0) : SIMD3(0, -a.z, a.y)
    return Quat(simd_normalize(side), 0)
  }
  return Quat(simd_cross(a, b), w).unit
}

/// How far q turns about the Y axis, which is the long axis of every bone.
@inline(__always) func twist(_ q: Quat) -> Float {
  let a = 2 * atan2(q.y, q.w)
  return a > .pi ? a - 2 * .pi : a < -.pi ? a + 2 * .pi : a
}

@inline(__always) func matrix(_ q: Quat, _ p: SIMD3<Float>) -> simd_float4x4 {
  let x = q.x, y = q.y, z = q.z, w = q.w
  let xx = x * x * 2, yy = y * y * 2, zz = z * z * 2, xy = x * y * 2, xz = x * z * 2, yz = y * z * 2, wx = w * x * 2, wy = w * y * 2, wz = w * z * 2
  return simd_float4x4(columns: (SIMD4(1 - yy - zz, xy + wz, xz - wy, 0), SIMD4(xy - wz, 1 - xx - zz, yz + wx, 0),
                                 SIMD4(xz + wy, yz - wx, 1 - xx - yy, 0), SIMD4(p, 1)))
}

func quat(_ m: simd_float4x4) -> Quat {
  let c = m.columns
  return simd_quatf(simd_float3x3(simd_normalize(c.0.xyz), simd_normalize(c.1.xyz), simd_normalize(c.2.xyz))).vector.unit
}

/// 0 below a, 1 above b, smooth in between.
@inline(__always) func ramp(_ x: Float, _ a: Float, _ b: Float) -> Float { smoothstep01((x - a) / (b - a)) }

@inline(__always) func clamp(_ x: Float, _ limit: Float) -> Float { min(max(x, -limit), limit) }

/// Bends and swings two bones so that their end lands on a target. The plane that the pose already bends in is kept.
/// `hinge` is +1 where flexion is a positive turn about X (elbows) and -1 where it is negative (knees).
/// Afterwards q and p are right for a, b and the position of c. The caller decides how the end is turned.
@inline(__always)
func reach(_ q: UnsafeMutablePointer<Quat>, _ p: UnsafeMutablePointer<SIMD3<Float>>, _ a: Int, _ b: Int, _ c: Int, to target: SIMD3<Float>, hinge: Float) {
  let u = p[b] - p[a], v = p[c] - p[b], d = target - p[a]
  let l1 = simd_length(u), l2 = simd_length(v), full = l1 + l2
  var n = max(simd_length(d), abs(l1 - l2) + 0.01)
  // Straightens gently instead of snapping when the target is out of reach.
  let soft = full * 0.975
  if n > soft { let k = full * 0.999 - soft; n = soft + k * (1 - exp((soft - n) / k)) }
  let bend = turn(q[a], SIMD3(hinge, 0, 0))
  var axis = simd_cross(u, v)
  let bent = simd_length(axis)
  let straight = bent < 0.02 * l1 * l2
  axis = straight ? bend : axis / bent
  // Past straight counts as bending backwards.
  let sign: Float = simd_dot(axis, bend) < 0 ? -1 : 1
  let now = straight ? 0 : sign * acos(clamp(simd_dot(u, v) / (l1 * l2), 1))
  let goal = acos(clamp((n * n - l1 * l1 - l2 * l2) / (2 * l1 * l2), 1))
  let fold = about(axis * sign, goal - now)
  let end = u + turn(fold, v), swing = arc(end, d)
  q[b] = turn(swing, turn(fold, q[b]))
  q[a] = turn(swing, q[a])
  p[b] = p[a] + turn(swing, u)
  p[c] = p[a] + turn(swing, end)
}

/// A value that follows its target and overshoots a little.
struct Spring<V: SIMD> where V.Scalar == Float {
  var value = V()
  var speed = V()

  @inline(__always) mutating func step(stiffness k: Float, damping c: Float, push: V = V(), dt: Float) {
    speed += (push - value * k) * dt
    speed *= 1 / (1 + c * dt)
    value += speed * dt
  }
}

import Foundation
import simd

// World space: metres, right-handed, +X east, +Y up, +Z south (so -Z is north).
// Yaw 0 looks north (-Z); positive yaw turns clockwise seen from above (towards east).

public let worldUp = SIMD3<Float>(0, 1, 0)

@inlinable public func radians(_ degrees: Float) -> Float { degrees * .pi / 180 }
@inlinable public func degrees(_ radians: Float) -> Float { radians * 180 / .pi }
@inlinable public func lerp(_ a: Float, _ b: Float, _ t: Float) -> Float { a + (b - a) * t }
@inlinable public func lerp(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ t: Float) -> SIMD3<Float> { a + (b - a) * t }
@inlinable public func saturate(_ x: Float) -> Float { min(max(x, 0), 1) }
@inlinable public func smoothstep01(_ x: Float) -> Float { let t = saturate(x); return t * t * (3 - 2 * t) }

/// Wraps an angle to -pi...pi.
@inlinable public func wrapAngle(_ a: Float) -> Float {
  var r = a.remainder(dividingBy: 2 * .pi)
  if r < -.pi { r += 2 * .pi }
  return r
}

@inlinable public func lerpAngle(_ a: Float, _ b: Float, _ t: Float) -> Float { wrapAngle(a + wrapAngle(b - a) * t) }

/// Exponential smoothing factor that is independent of frame rate.
@inlinable public func damp(_ rate: Float, _ dt: Float) -> Float { 1 - exp(-rate * dt) }

/// Horizontal forward vector for a yaw angle.
@inlinable public func forward(yaw: Float) -> SIMD3<Float> { SIMD3(sin(yaw), 0, -cos(yaw)) }
@inlinable public func right(yaw: Float) -> SIMD3<Float> { SIMD3(cos(yaw), 0, sin(yaw)) }

/// View direction for yaw and pitch (positive pitch looks up).
@inlinable public func direction(yaw: Float, pitch: Float) -> SIMD3<Float> {
  let c = cos(pitch)
  return SIMD3(sin(yaw) * c, sin(pitch), -cos(yaw) * c)
}

@inlinable public func yawPitch(of d: SIMD3<Float>) -> (yaw: Float, pitch: Float) {
  (atan2(d.x, -d.z), atan2(d.y, simd_length(SIMD2(d.x, d.z))))
}

/// Rotation that turns a model authored facing north (-Z) to the given yaw.
@inlinable public func yawRotation(_ yaw: Float) -> simd_quatf { simd_quatf(angle: -yaw, axis: worldUp) }

extension simd_float4x4 {
  @inlinable public init(translation t: SIMD3<Float>) {
    self.init(columns: (SIMD4(1, 0, 0, 0), SIMD4(0, 1, 0, 0), SIMD4(0, 0, 1, 0), SIMD4(t, 1)))
  }

  @inlinable public init(translation t: SIMD3<Float>, rotation q: simd_quatf, scale s: SIMD3<Float> = SIMD3(repeating: 1)) {
    let m = simd_float3x3(q)
    self.init(columns: (
      SIMD4(m.columns.0 * s.x, 0), SIMD4(m.columns.1 * s.y, 0), SIMD4(m.columns.2 * s.z, 0), SIMD4(t, 1)))
  }

  @inlinable public var translation: SIMD3<Float> { SIMD3(columns.3.x, columns.3.y, columns.3.z) }

  /// Right-handed view matrix.
  public static func lookAt(eye: SIMD3<Float>, direction d: SIMD3<Float>, up: SIMD3<Float> = worldUp) -> simd_float4x4 {
    let f = simd_normalize(d), s = simd_normalize(simd_cross(f, up)), u = simd_cross(s, f)
    return simd_float4x4(rows: [
      SIMD4(s, -simd_dot(s, eye)), SIMD4(u, -simd_dot(u, eye)), SIMD4(-f, simd_dot(f, eye)), SIMD4(0, 0, 0, 1),
    ])
  }

  /// Infinite reversed-Z perspective: depth 1 at the near plane, 0 at infinity.
  public static func perspectiveReversedZ(fovY: Float, aspect: Float, near: Float) -> simd_float4x4 {
    let f = 1 / tan(fovY * 0.5)
    return simd_float4x4(columns: (
      SIMD4(f / aspect, 0, 0, 0), SIMD4(0, f, 0, 0), SIMD4(0, 0, 0, -1), SIMD4(0, 0, near, 0)))
  }

  @inlinable public func transformPoint(_ p: SIMD3<Float>) -> SIMD3<Float> {
    let r = self * SIMD4(p, 1)
    return SIMD3(r.x, r.y, r.z)
  }

  @inlinable public func transformVector(_ v: SIMD3<Float>) -> SIMD3<Float> {
    let r = self * SIMD4(v, 0)
    return SIMD3(r.x, r.y, r.z)
  }
}

public struct AABB: Codable, Sendable, Equatable {
  public var min: SIMD3<Float>
  public var max: SIMD3<Float>

  public init(min: SIMD3<Float>, max: SIMD3<Float>) { self.min = min; self.max = max }
  public static let empty = AABB(min: SIMD3(repeating: .infinity), max: SIMD3(repeating: -.infinity))

  @inlinable public var center: SIMD3<Float> { (min + max) * 0.5 }
  @inlinable public var extent: SIMD3<Float> { (max - min) * 0.5 }
  @inlinable public var isEmpty: Bool { min.x > max.x }
  @inlinable public mutating func grow(_ p: SIMD3<Float>) { min = simd_min(min, p); max = simd_max(max, p) }
  @inlinable public mutating func grow(_ b: AABB) { min = simd_min(min, b.min); max = simd_max(max, b.max) }
  @inlinable public func expanded(_ r: Float) -> AABB { AABB(min: min - r, max: max + r) }
  @inlinable public func contains(_ p: SIMD3<Float>) -> Bool { all(p .>= min) && all(p .<= max) }
  @inlinable public func overlaps(_ b: AABB) -> Bool { all(min .<= b.max) && all(b.min .<= max) }
  @inlinable public func distance(to p: SIMD3<Float>) -> Float { simd_length(simd_max(simd_max(min - p, p - max), SIMD3())) }

  public func transformed(_ m: simd_float4x4) -> AABB {
    let c = m.transformPoint(center), e = extent
    let x = simd_abs(m.transformVector(SIMD3(e.x, 0, 0)))
    let y = simd_abs(m.transformVector(SIMD3(0, e.y, 0)))
    let z = simd_abs(m.transformVector(SIMD3(0, 0, e.z)))
    return AABB(min: c - x - y - z, max: c + x + y + z)
  }
}

/// Deterministic generator used by the simulation and by procedural content.
public struct SeededRandom: RandomNumberGenerator, Sendable {
  public private(set) var state: UInt64
  public init(seed: UInt64) { state = seed &+ 0x9E37_79B9_7F4A_7C15 }

  public mutating func next() -> UInt64 {
    state &+= 0x9E37_79B9_7F4A_7C15
    var z = state
    z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
    z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
    return z ^ (z >> 31)
  }

  public mutating func float() -> Float { Float(next() >> 40) * 0x1p-24 }
  public mutating func float(_ lo: Float, _ hi: Float) -> Float { lo + (hi - lo) * float() }
  public mutating func int(_ n: Int) -> Int { n <= 1 ? 0 : Int(next() % UInt64(n)) }
  public mutating func chance(_ p: Float) -> Bool { float() < p }

  /// Picks an index with probability proportional to its weight.
  public mutating func weighted(_ weights: [Float]) -> Int {
    var r = float() * weights.reduce(0, +)
    for (i, w) in weights.enumerated() { r -= w; if r < 0 { return i } }
    return Swift.max(0, weights.count - 1)
  }
}

/// Maps WGS84 coordinates to campus metres. Tools/campus/geo.py must match.
public enum CampusGeo {
  public static let originLatitude = 42.3390
  public static let originLongitude = -71.0885
  public static let metresPerDegreeLatitude = 111_079.84
  public static let metresPerDegreeLongitude = 82_409.53

  public static func world(latitude: Double, longitude: Double) -> SIMD2<Float> {
    SIMD2(Float((longitude - originLongitude) * metresPerDegreeLongitude),
          Float(-(latitude - originLatitude) * metresPerDegreeLatitude))
  }
}

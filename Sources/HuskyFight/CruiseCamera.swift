import Foundation
import HFCore
import simd

extension SIMD4<Float> { var xyz: SIMD3<Float> { SIMD3(x, y, z) } }

/// Watches the airship for as long as the viewed player is aboard. The wheel goes from the deck out to a view of the whole ship,
/// and after the jump the camera flies back to the shoulder.
struct CruiseCamera {
  /// Metres. The ship is 62 m long.
  private static let nearest: Float = 5, farthest: Float = 130, usual: Float = 64
  /// How high the camera may be above what it looks at, in degrees, by distance. The deck hangs below the envelope. So on its way in, the
  /// camera goes round the tail and below it, however steeply the player looks down, and never through the envelope: with these angles it
  /// stays outside from every side.
  private static let ceiling: [(distance: Float, angle: Float)] = [(5, 3), (9, 0), (16, -6), (30, -10), (38, -9), (50, 25), (62, 90)]
  private var wanted = CruiseCamera.usual
  private var distance = CruiseCamera.usual
  private var weight: Float = 0
  private var ship = matrix_identity_float4x4

  /// Positive scrolls in. One notch of a wheel is 1.
  mutating func zoom(_ scroll: Float) { wanted = min(max(wanted * exp(-scroll * 0.13), Self.nearest), Self.farthest) }

  /// ship is nil unless the player is aboard.
  mutating func update(aboard s: simd_float4x4?, dt: Float) {
    if let s { (ship, weight) = (s, 1) } else { weight = max(0, weight - dt / 1.1) }
    distance += (wanted - distance) * damp(9, dt)
  }

  /// head is that of the viewed player, c the camera behind their shoulder.
  func apply(to c: inout CameraState, head: SIMD3<Float>) {
    guard weight > 0 else { return }
    // Close up the camera turns around the passenger, further out around the whole ship.
    let pivot = lerp(head, (ship * SIMD4(0, 8, 2, 1)).xyz, smoothstep01((distance - 9) / 26))
    let pitch = max(c.pitch, -highest()), share = smoothstep01(weight)
    c.position = lerp(c.position, pivot - direction(yaw: c.yaw, pitch: pitch) * distance, share)
    c.pitch = lerp(c.pitch, pitch, share)
  }

  /// In radians, at the present distance.
  private func highest() -> Float {
    let c = Self.ceiling
    guard let i = c.firstIndex(where: { $0.distance > distance }) else { return .pi / 2 }
    guard i > 0 else { return radians(c[0].angle) }
    return radians(lerp(c[i - 1].angle, c[i].angle, (distance - c[i - 1].distance) / (c[i].distance - c[i - 1].distance)))
  }
}

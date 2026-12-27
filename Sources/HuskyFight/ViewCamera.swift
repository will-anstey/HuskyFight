import Foundation
import HFCore
import HFSim
import simd

/// Adds the feel to the view: aim zoom, sprint widening, recoil kick, landing dip and hit shake.
/// Aiming itself comes from CameraRig in the simulation, so nothing here changes where a shot goes.
struct ViewCamera {
  private var fov: Float = radians(60)
  private var dip: Float = 0
  private var dipVelocity: Float = 0
  private var shake: Float = 0
  private var time: Float = 0

  /// Vertical field of view for a horizontal setting given at 16:10.
  static func vertical(_ setting: Float) -> Float { 2 * atan(tan(radians(setting) * 0.5) * 0.8) }

  var zoom: Float { fov / max(baseFOV, 0.01) }
  private var baseFOV: Float = radians(60)

  mutating func note(_ e: GameEvent, viewed: PlayerID) {
    switch e {
    case .landed(let id, let speed, _) where id == viewed: dipVelocity -= min(speed, 14) * 0.09
    case .damage(let id, _, let amount, _, _, _) where id == viewed: shake = min(1, shake + amount / 60)
    case .explosion: shake = min(1, shake + 0.12)
    case .shot(let id, let kind, _, _) where id == viewed: shake = min(1, shake + (kind == .snowblower || kind == .teeCannon ? 0.16 : 0.03))
    default: break
    }
  }

  mutating func update(_ p: PlayerState, settings: Float, aimZoom: Float, dt: Float) {
    time += dt
    baseFOV = Self.vertical(settings)
    var target = baseFOV
    if p.aiming { target /= aimZoom } else if p.sprinting { target *= 1.05 } else if p.mode == .skydiving { target *= 1.14 }
    fov += (target - fov) * damp(p.aiming ? 18 : 10, dt)
    // Critically damped spring back to zero, solved exactly: stepping it blows up in long frames and throws the camera out of the world.
    let w: Float = 15, k = dipVelocity + w * dip, e = exp(-w * dt)
    (dip, dipVelocity) = ((dip + k * dt) * e, (dipVelocity - w * k * dt) * e)
    dip = min(max(dip, -0.4), 0.4)
    shake = max(0, shake - dt * 2.6)
  }

  func apply(to c: inout CameraState) {
    c.fovY = fov
    c.position.y += dip
    let s = shake * shake * 0.02
    c.yaw += s * sin(time * 61)
    c.pitch += s * sin(time * 47 + 1)
    c.roll = s * 0.7 * sin(time * 53 + 2)
  }
}

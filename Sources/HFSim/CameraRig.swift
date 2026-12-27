import HFCore
import HFWorld
import simd

/// Where the camera of a player is and what it looks at.
public struct CameraPose: Sendable, Equatable {
  public var position: SIMD3<Float>
  /// Including recoil.
  public var yaw: Float
  public var pitch: Float
  /// Point beside the head that the camera looks past. The line of sight always runs through it, however far back the camera is.
  public var pivot: SIMD3<Float>
  /// Metres from the pivot back to the camera. Below about 0.7 the player's own body should be faded out.
  public var boom: Float
  public var direction: SIMD3<Float> { HFCore.direction(yaw: yaw, pitch: pitch) }
}

/// What a shot fired right now would do.
public struct AimSolution: Sendable, Equatable {
  /// What the crosshair is on.
  public var target: SIMD3<Float>
  /// Start of the shot, and the direction from there to the target.
  public var muzzle: SIMD3<Float>
  public var direction: SIMD3<Float>
  /// Something close to the muzzle that the camera sees past will stop the shot, at `obstacle`.
  public var blocked: Bool
  public var obstacle: SIMD3<Float>
}

/// Third person over the shoulder. The same function serves the view and the aim, so what the crosshair shows is what gets hit.
///
/// The camera hangs on a line through a pivot beside the head. Obstacles only move it along that line, which cannot change
/// what it points at. How far the pivot sits to the side, and how long the line may be, are eased in PlayerState.motor,
/// so that door frames and corridors do not make the view jump.
public enum CameraRig {
  static let side: Float = 0.52
  static let rise: Float = 0.12
  /// Keeps the near plane out of walls.
  static let radius: Float = 0.17

  /// feet is where the player is drawn. shoulder is the side asked for (1 right, -1 left); the state eases over to it.
  public static func thirdPerson(feet: SIMD3<Float>, state p: PlayerState, yaw: Float, pitch: Float, shoulder: Float = 1, world: CollisionWorld) -> CameraPose {
    let y = wrapAngle(yaw + p.recoil.x), up = min(max(pitch + p.recoil.y, -radians(88)), radians(88))
    let pivot = pivot(feet: feet, p, yaw: y, offset: p.motor.shoulder * side, world)
    let d = direction(yaw: y, pitch: up), boom = clearance(pivot, -d, p.motor.boom, world)
    return CameraPose(position: pivot - d * boom, yaw: y, pitch: up, pivot: pivot, boom: boom)
  }

  /// mask is what stops the look: most rounds go through glass, so the target is behind it.
  /// nearest returns how far away the first player along a ray is, if closer than the given limit.
  public static func aim(_ p: PlayerState, world: CollisionWorld, range: Float = 400, mask: SurfaceMask = .all,
                         nearest: (SIMD3<Float>, SIMD3<Float>, Float) -> Float? = { _, _, _ in nil }) -> AimSolution {
    let feet = p.visualPosition, yaw = p.aimYaw, d = direction(yaw: yaw, pitch: p.aimPitch)
    let eye = pivot(feet: feet, p, yaw: yaw, offset: p.motor.shoulder * side, world)
    var distance = world.raycast(from: eye, direction: d, maxDistance: range, mask: mask)?.distance ?? range
    if let n = nearest(eye, d, distance) { distance = n }
    let target = eye + d * distance

    // The weapon swings around the shoulder with the view. Inside a wall it is pulled back to the body.
    let chest = feet + SIMD3(0, p.eyeHeight - 0.2, 0)
    let hand = chest + right(yaw: yaw) * (0.14 * (p.motor.shoulder < 0 ? -1 : 1))
    var muzzle = hand + d * 0.6
    if let h = world.raycast(from: hand, direction: d, maxDistance: 0.65) { muzzle = hand + d * max(0, h.distance - 0.08) }
    let v = target - muzzle, l = simd_length(v)
    // Very close targets may lie beside or behind the muzzle.
    guard l > 0.35, simd_dot(v, d) > 0.3 * l else { return AimSolution(target: target, muzzle: hand, direction: d, blocked: false, obstacle: target) }
    let line = v / l
    if let h = world.raycast(from: muzzle, direction: line, maxDistance: l - 0.2, mask: mask) {
      return AimSolution(target: target, muzzle: muzzle, direction: line, blocked: true, obstacle: h.position)
    }
    return AimSolution(target: target, muzzle: muzzle, direction: line, blocked: false, obstacle: target)
  }

  /// One tick of easing. PlayerMotor calls it.
  static func settle(_ p: inout PlayerState, left: Bool, world: CollisionWorld, dt: Float) {
    let (boom, share): (Float, Float) = switch p.mode {
    case .aboard: (14, 0)
    case .skydiving: (4.6, 0)
    case .gliding: (5.6, 0)
    default: p.aiming ? (p.activeItem.kind == .icicle ? 0.8 : 1.3, 0.88) : (p.sprinting ? 2.8 : 2.5, 1)
    }
    if p.mode == .aboard { p.motor.boom = boom; p.motor.shoulder = 0; return }
    let sign: Float = left ? -1 : 1
    let feet = p.visualPosition, yaw = p.aimYaw, back = -direction(yaw: yaw, pitch: p.aimPitch)

    // The widest shoulder offset leaves a corridor or doorway with the camera behind the frame. Give some of it up
    // when that lets the camera stay back.
    var best: (score: Float, share: Float, boom: Float) = (-1, 0, 0)
    for k in [1, 0.6, 0.25] as InlineArray<3, Float> {
      let q = pivot(feet: feet, p, yaw: yaw, offset: sign * share * k * side, world)
      let room = clearance(q, back, boom, world)
      let score = min(room / boom, 1) + 0.35 * k
      if score > best.score { best = (score, k, room) }
      if room >= boom - 0.01 || share == 0 { break }
    }
    let wanted = sign * share * best.share
    let closer = abs(wanted) < abs(p.motor.shoulder)
    p.motor.shoulder += (wanted - p.motor.shoulder) * damp(closer ? 16 : 9, dt)
    p.motor.boom += (best.boom - p.motor.boom) * damp(best.boom < p.motor.boom ? 22 : p.aiming ? 14 : 6, dt)
  }

  private static func pivot(feet: SIMD3<Float>, _ p: PlayerState, yaw: Float, offset: Float, _ world: CollisionWorld) -> SIMD3<Float> {
    let lift: Float = p.mode == .skydiving ? 1.2 : p.mode == .gliding ? 1.9 : p.eyeHeight + rise
    // In low spaces the head room decides how high the camera may go.
    let neck = feet + SIMD3(0, min(p.eyeHeight - 0.2, lift), 0)
    let up = clearance(neck, worldUp, lift - (neck.y - feet.y), world)
    let head = neck + SIMD3(0, up, 0), r = right(yaw: yaw) * (offset < 0 ? -1 : 1)
    return head + r * clearance(head, r, abs(offset), world)
  }

  @inline(__always)
  private static func clearance(_ from: SIMD3<Float>, _ d: SIMD3<Float>, _ length: Float, _ world: CollisionWorld) -> Float {
    guard length > 1e-3 else { return max(length, 0) }
    return world.sphereCast(from: from, direction: d, radius: radius, maxDistance: length)?.distance ?? length
  }
}

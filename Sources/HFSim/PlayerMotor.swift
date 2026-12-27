import HFCore
import HFWorld
import simd

/// Moves one player by one tick. A pure function of state, input and world: the host runs it, and clients replay it.
///
/// Order within a tick, on both sides: PlayerMotor.step, then WeaponMotor.step.
public enum PlayerMotor {
  // Speeds in metres per second.
  public static let runSpeed: Float = 5.2
  public static let sprintSpeed: Float = 7.4
  public static let crouchSpeed: Float = 2.6
  public static let aimSpeed: Float = 3.1
  static let useSpeed: Float = 2.9
  public static let boostFactor: Float = 1.25
  public static let slowFactor: Float = 0.6

  /// Metres per second squared on ice without skates, while running and while standing. Firm ground has 58 and 46.
  static let iceRate: Float = 9, slideRate: Float = 2.6

  static let gravity: Float = 22
  /// Falling is a little heavier than rising, which makes jumps feel less floaty.
  static let fallGravity: Float = 26
  /// Reaches 1.1 m.
  static let jumpSpeed: Float = 6.95
  static let terminalFall: Float = 55
  static let coyoteTime: Float = 0.1
  static let jumpMemory: Float = 0.13

  /// Highest ledge that can be climbed from where somebody stands.
  public static let mantleReach: Float = 1.32

  public static let diveSpeed: Float = 62
  public static let skydiveSpeed: Float = 38
  static let gliderHeight: Float = 7

  public static func step(_ p: inout PlayerState, input: PlayerInput, world: CollisionWorld, dt: Float = tickDuration) {
    let pressed = input.buttons.subtracting(p.motor.held)
    p.motor.held = input.buttons
    p.motor.events = []
    guard p.mode != .eliminated else { return }
    p.yaw = input.yaw.isFinite ? wrapAngle(input.yaw) : p.yaw
    p.pitch = input.pitch.isFinite ? min(max(input.pitch, -radians(85)), radians(85)) : p.pitch
    p.lastInputTick = input.tick

    p.motor.jumpBuffer = pressed.contains(.jump) ? jumpMemory : max(0, p.motor.jumpBuffer - dt)
    p.motor.boost = max(0, p.motor.boost - dt)
    p.motor.slow = max(0, p.motor.slow - dt)
    p.motor.landing = max(0, p.motor.landing - dt)
    p.motor.tumble = max(0, p.motor.tumble - dt)
    p.motor.stepOffset -= p.motor.stepOffset * damp(15, dt)
    if abs(p.motor.stepOffset) < 0.002 { p.motor.stepOffset = 0 }

    var move = SIMD2(input.move.x.isFinite ? input.move.x : 0, input.move.y.isFinite ? input.move.y : 0)
    let l = simd_length(move)
    if l > 1 { move /= l }

    if p.motor.mantle > 0 {
      climb(&p, move, dt)
    } else {
      switch p.mode {
      case .aboard: aboard(&p, world, dt)
      case .skydiving: skydive(&p, move, pressed, world, dt)
      case .gliding: glide(&p, move, pressed, world, dt)
      case .grounded, .airborne: walk(&p, input.buttons, move, pressed, world, dt)
      case .eliminated: break
      }
    }
    let b = world.playBounds
    p.position.x = min(max(p.position.x, b.min.x), b.max.x)
    p.position.z = min(max(p.position.z, b.min.z), b.max.z)
    CameraRig.settle(&p, left: input.buttons.contains(.leftShoulder), world: world, dt: dt)
  }

  // MARK: On foot

  private static func walk(_ p: inout PlayerState, _ held: Buttons, _ move: SIMD2<Float>, _ pressed: Buttons, _ world: CollisionWorld, _ dt: Float) {
    let wasGrounded = p.mode == .grounded
    stance(&p, crouch: held.contains(.crouch), world, dt)

    let item = p.activeItem.kind
    p.aiming = held.contains(.aim) && (item.isThrowable || (item.isWeapon && item != .hockeyStick)) && p.action != .using && p.action != .melee
    let busy = p.aiming || p.action == .using || p.action == .throwing || p.action == .melee || (held.contains(.fire) && !item.isHealing)
    p.sprinting = held.contains(.sprint) && move.y > 0.5 && p.crouch < 0.3 && !busy && p.motor.slow == 0

    // Where the player wants to go, and how fast.
    var speed = p.sprinting ? sprintSpeed : runSpeed
    if p.aiming { speed = aimSpeed }
    if p.action == .using { speed = min(speed, useSpeed) }
    speed = min(speed, lerp(speed, crouchSpeed, p.crouch))
    speed *= Arsenal.pace(of: item)
    if p.motor.boost > 0 { speed *= boostFactor }
    if p.motor.slow > 0 { speed *= slowFactor }
    if p.motor.landing > 0 { speed *= 0.55 }
    if move.y < 0 { speed *= lerp(1, 0.8, -move.y) }
    if p.ground == .water, wasGrounded { speed *= 0.65 }
    let r = right(yaw: p.yaw), f = forward(yaw: p.yaw)
    var wish = SIMD2(r.x * move.x + f.x * move.y, r.z * move.x + f.z * move.y)
    if wasGrounded {
      // Uphill the same effort covers less ground.
      let n = p.motor.groundNormal, climb = -(n.x * wish.x + n.z * wish.y) / max(n.y, 0.5)
      if climb > 0 { speed /= (1 + climb * climb).squareRoot() }
    }
    wish *= speed

    // Accelerate towards it.
    var v = SIMD2(p.velocity.x, p.velocity.z)
    let change = wish - v, distance = simd_length(change), now = simd_length(v), target = simd_length(wish)
    var rate: Float
    if wasGrounded, p.ground == .ice, !p.skates {
      // Shoes hardly grip: as fast as anywhere in the end, but slow to start, to turn and above all to stop.
      rate = target < 0.1 ? slideRate : iceRate
    } else if p.motor.tumble > 0 { rate = 7 } else if wasGrounded {
      rate = target < 0.1 ? 46 : target > runSpeed && now > runSpeed * 0.95 && simd_dot(v, wish) > 0.9 * now * target ? 15 : 58
    } else {
      // Enough to steer a jump, not enough to turn it around.
      rate = target < 0.1 ? 2 : 17
      if now > max(target, runSpeed), simd_dot(v, wish) > 0 { rate = 9 }
    }
    if distance > 1e-5 { v += change * min(1, rate * dt / distance) }
    p.velocity.x = v.x
    p.velocity.z = v.y

    // Jump, or climb what is in the way.
    var grounded = wasGrounded
    let mayJump = wasGrounded || (p.motor.airTime < coyoteTime && !p.motor.jumping)
    let facing = simd_length_squared(wish) > 0.1 ? simd_normalize(SIMD3(wish.x, 0, wish.y)) : f
    if p.motor.jumpBuffer > 0, mayJump {
      if startMantle(&p, towards: facing, from: p.position.y, world) { return }
      if p.crouch < 0.05 || !world.overlapsCapsule(feet: p.position, height: 1.8, radius: PlayerState.radius - 0.03, ignoringBelow: 0.5) {
        p.motor.jumpBuffer = 0
        p.motor.jumping = true
        p.motor.events.insert(.jumped)
        p.velocity.y = jumpSpeed
        grounded = false
      }
    } else if !wasGrounded {
      if move.y > 0.3, p.velocity.y < 3.5, p.motor.airTime > 0.08, simd_dot(facing, f) > 0.5 {
        // Catches the edge of something jumped at. Never higher than what could be climbed from the ground left behind.
        if startMantle(&p, towards: facing, from: p.motor.groundHeight + 0.12, world) { return }
      }
      if pressed.contains(.jump), p.velocity.y < 0, heightAboveGround(p.position, world, limit: gliderHeight + 1) > gliderHeight {
        openGlider(&p)
        return
      }
    }

    let before = p.velocity.y
    if !grounded { p.velocity.y = max(before - (before > 0 ? gravity : fallGravity) * dt, -terminalFall) }
    var d = p.velocity * dt
    if !grounded { d.y = (before + p.velocity.y) * 0.5 * dt }
    apply(&p, d, grounded: grounded, world, dt)
    // Nobody makes steps while sliding.
    if p.mode == .grounded { if p.ground == .ice, target < 0.1 { p.motor.stride = 0 } else { stride(&p, dt) } }
  }

  /// Crouches at once, and stands up as far as there is room.
  private static func stance(_ p: inout PlayerState, crouch: Bool, _ world: CollisionWorld, _ dt: Float) {
    if crouch { p.crouch = min(1, p.crouch + dt / 0.15); return }
    guard p.crouch > 0 else { return }
    let next = max(0, p.crouch - dt / 0.17)
    if !world.overlapsCapsule(feet: p.position, height: lerp(1.80, 1.25, next) + 0.01, radius: PlayerState.radius - 0.03, ignoringBelow: 0.5) { p.crouch = next }
  }

  /// Runs the collision and deals with taking off and touching down.
  private static func apply(_ p: inout PlayerState, _ d: SIMD3<Float>, grounded: Bool, _ world: CollisionWorld, _ dt: Float) {
    let wasInAir = p.mode != .grounded, falling = -p.velocity.y
    crash(p, d, world)
    var m = CapsuleMove(position: p.position, velocity: p.velocity, displacement: d, grounded: grounded)
    m.radius = PlayerState.radius
    m.height = p.height
    m.groundNormal = p.motor.groundNormal
    let r = world.moveCapsule(m)
    p.position = r.position
    p.velocity = r.velocity
    if r.stepped != 0 { p.motor.stepOffset = min(max(p.motor.stepOffset - r.stepped, -0.6), 0.6) }
    if r.grounded {
      p.velocity.y = 0
      p.ground = r.ground
      p.motor.groundNormal = r.groundNormal
      p.motor.groundHeight = r.position.y
      p.motor.airTime = 0
      p.motor.jumping = false
      if wasInAir {
        if p.mode == .gliding { p.motor.events.insert(.gliderClosed) }
        p.motor.events.insert(.landed)
        p.motor.landingSpeed = max(falling, 0)
        p.motor.landing = falling > 9 ? min(0.12 + (falling - 9) * 0.02, 0.4) : 0
        p.motor.stride = 0
      }
      p.motor.peakHeight = r.position.y
      p.mode = .grounded
    } else {
      if p.mode == .grounded { p.mode = .airborne; p.motor.airTime = 0 }
      p.motor.airTime += dt
      p.motor.peakHeight = max(p.motor.peakHeight, p.position.y)
      p.motor.groundNormal = worldUp
    }
  }

  /// Whoever runs or falls into glass fast enough goes through it, without losing speed. A client predicts that like the rest.
  public static let crashSpeed: Float = 6.3
  static let crashInto: Float = 4

  private static func crash(_ p: PlayerState, _ d: SIMD3<Float>, _ world: CollisionWorld) {
    guard simd_length_squared(p.velocity) > crashSpeed * crashSpeed else { return }
    let ahead = d + simd_normalize(p.velocity) * 0.06
    for _ in 0..<4 {
      guard let h = world.sweepCapsule(feet: p.position + SIMD3(0, 0.05, 0), height: p.height - 0.05, radius: PlayerState.radius, by: ahead, mask: SurfaceMask.glass.union(.doors)),
            simd_dot(p.velocity, h.normal) < -crashInto, world.breakGlass(h, towards: p.velocity) else { return }
    }
  }

  private static func stride(_ p: inout PlayerState, _ dt: Float) {
    let speed = simd_length(SIMD2(p.velocity.x, p.velocity.z))
    guard speed > 0.6 else { p.motor.stride = 0; return }
    p.motor.stride += speed * dt
    if p.motor.stride >= 0.9 + speed * 0.155 { p.motor.stride = 0; p.motor.events.insert(.footstep) }
  }

  // MARK: Mantling

  private static func startMantle(_ p: inout PlayerState, towards d: SIMD3<Float>, from base: Float, _ world: CollisionWorld) -> Bool {
    let reach = min(mantleReach, base + mantleReach - p.position.y)
    guard reach > 0.3, let l = world.ledge(feet: p.position, direction: d, height: 1.8, radius: PlayerState.radius, minRise: p.mode == .grounded ? 0.5 : 0.2, maxRise: reach) else { return false }
    let rise = l.feet.y - p.position.y
    p.motor.mantleFrom = p.position
    p.motor.mantleTo = l.feet
    p.motor.mantleDuration = 0.26 + 0.17 * rise
    p.motor.mantle = p.motor.mantleDuration
    p.motor.jumpBuffer = 0
    p.motor.jumping = true
    p.motor.events.insert(.mantled)
    p.mode = .airborne
    p.sprinting = false
    if l.low { p.crouch = 1 }
    p.velocity = (l.feet - p.position) / p.motor.mantleDuration
    return true
  }

  /// Up first, then forward, on a fixed path that was checked before it began.
  private static func climb(_ p: inout PlayerState, _ move: SIMD2<Float>, _ dt: Float) {
    let m = p.motor
    p.motor.mantle = max(0, m.mantle - dt)
    let t = 1 - p.motor.mantle / max(m.mantleDuration, 1e-3)
    let up = smoothstep01(t / 0.7), along = smoothstep01((t - 0.35) / 0.65)
    p.position = SIMD3(lerp(m.mantleFrom.x, m.mantleTo.x, along), lerp(m.mantleFrom.y, m.mantleTo.y, up), lerp(m.mantleFrom.z, m.mantleTo.z, along))
    p.sprinting = false
    p.aiming = false
    guard p.motor.mantle == 0 else { return }
    p.position = m.mantleTo
    p.mode = .grounded
    p.motor.airTime = 0
    p.motor.jumping = false
    p.motor.groundHeight = m.mantleTo.y
    p.motor.peakHeight = m.mantleTo.y
    p.motor.groundNormal = worldUp
    let d = m.mantleTo - m.mantleFrom, l = max(simd_length(SIMD2(d.x, d.z)), 1e-3)
    p.velocity = move.y > 0.3 ? SIMD3(d.x / l, 0, d.z / l) * 3.5 : .zero
  }

  // MARK: In the sky

  /// The simulation carries the player along. Jump leaves, once the ship is over the campus.
  private static func aboard(_ p: inout PlayerState, _ world: CollisionWorld, _ dt: Float) {
    let b = world.playBounds
    guard p.motor.jumpBuffer > 0, p.position.x > b.min.x, p.position.x < b.max.x, p.position.z > b.min.z, p.position.z < b.max.z else { return }
    leaveAirship(&p)
  }

  /// Also called by the simulation at the end of the route.
  static func leaveAirship(_ p: inout PlayerState) {
    p.mode = .skydiving
    p.position.y -= 6
    p.velocity = p.velocity * 0.6 + SIMD3(0, -8, 0)
    p.motor.jumpBuffer = 0
    p.motor.airTime = 0
    p.motor.jumping = true
    p.motor.events.insert(.leftAirship)
  }

  private static func skydive(_ p: inout PlayerState, _ move: SIMD2<Float>, _ pressed: Buttons, _ world: CollisionWorld, _ dt: Float) {
    let dive = smoothstep01((-p.pitch - radians(20)) / radians(50))
    fly(&p, move, forward: lerp(19, 10, dive), side: lerp(15, 9, dive), sink: lerp(skydiveSpeed, diveSpeed, dive), turn: 2.4, brake: 1.3, dt)
    let height = heightAboveGround(p.position, world, limit: 90)
    if height < 34 - p.velocity.y * 0.4 || (pressed.contains(.jump) && p.motor.airTime > 0.4) { openGlider(&p) }
    apply(&p, p.velocity * dt, grounded: false, world, dt)
  }

  private static func glide(_ p: inout PlayerState, _ move: SIMD2<Float>, _ pressed: Buttons, _ world: CollisionWorld, _ dt: Float) {
    let dive = smoothstep01((-p.pitch - radians(20)) / radians(45))
    let height = heightAboveGround(p.position, world, limit: 90)
    if pressed.contains(.jump), height > 60 {
      p.mode = .skydiving
      p.motor.airTime = 0
      p.motor.events.insert(.gliderClosed)
      return
    }
    // Always moves forward a little. Looking down trades height for speed, and the last metres are flared.
    let sink = height < 4 ? 3.6 : lerp(5.2, 13, dive)
    fly(&p, SIMD2(move.x, 0.55 + 0.45 * move.y), forward: lerp(14.5, 20, dive), side: 9, sink: sink, turn: 2.6, brake: 3.2, dt)
    apply(&p, p.velocity * dt, grounded: false, world, dt)
  }

  private static func fly(_ p: inout PlayerState, _ move: SIMD2<Float>, forward f: Float, side: Float, sink: Float, turn: Float, brake: Float, _ dt: Float) {
    p.sprinting = false
    p.aiming = false
    p.crouch = max(0, p.crouch - dt / 0.17)
    let wish = HFCore.forward(yaw: p.yaw) * (move.y * f) + right(yaw: p.yaw) * (move.x * side)
    let k = damp(turn, dt)
    p.velocity.x += (wish.x - p.velocity.x) * k
    p.velocity.z += (wish.z - p.velocity.z) * k
    p.velocity.y += (-sink - p.velocity.y) * damp(brake, dt)
  }

  private static func openGlider(_ p: inout PlayerState) {
    p.mode = .gliding
    p.motor.airTime = 0
    p.motor.jumping = true
    p.motor.jumpBuffer = 0
    p.motor.events.insert(.gliderOpened)
  }

  private static func heightAboveGround(_ q: SIMD3<Float>, _ world: CollisionWorld, limit: Float) -> Float {
    world.raycast(from: q + SIMD3(0, 0.1, 0), direction: SIMD3(0, -1, 0), maxDistance: limit)?.distance ?? (q.y < world.bounds.min.y + limit ? limit * 0.5 : limit)
  }
}

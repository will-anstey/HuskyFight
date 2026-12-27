import HFCore
import HFWorld
import simd

extension AirshipState {
  /// Metres per second.
  public static let speed: Float = 32
  public var velocity: SIMD3<Float> { active ? simd_normalize(end - start) * Self.speed : .zero }
  /// Where somebody stands in the cabin.
  public func seat(_ id: PlayerID) -> SIMD3<Float> {
    let d = simd_normalize(end - start), n = Int(id.rawValue)
    return position + d * (Float(n % 10) * 0.9 - 4) + SIMD3(-d.z, 0, d.x) * (Float(n / 10 % 4) * 0.8 - 1.2)
  }
}

/// A player's own part of a tick: everything that depends on nobody else. The host runs it, and clients replay it for prediction.
/// Pickups, damage, knockback and the storm come on top, on the host alone.
public enum PlayerTick {
  /// airship is its state after it has moved on this tick, and `world.movers.pose(tick:)` has been called for this tick, with
  /// `world.movers.elevatorStates` as they were decided for it.
  public static func step(_ p: inout PlayerState, input: PlayerInput, airship: AirshipState, seed: UInt64, world: CollisionWorld, events: inout [GameEvent]) -> FiredShot? {
    guard p.isAlive else { return nil }
    if p.mode == .aboard, airship.active {
      p.position = airship.seat(p.id)
      p.velocity = airship.velocity
    }
    // Whoever stands on something that moves is taken along, and keeps its velocity after jumping off.
    let stood = p.mode == .grounded, ride = stood ? world.movers.carry(&p.position) : nil
    if p.mode == .grounded || p.mode == .airborne {
      let rise = world.movers.hoist(&p.position, radius: PlayerState.radius)
      if rise != 0 {
        p.motor.groundHeight += rise
        p.motor.peakHeight += rise
      }
    }
    PlayerMotor.step(&p, input: input, world: world)
    if let ride, p.mode == .airborne { p.velocity += ride } else if !stood, p.mode == .grounded, let v = world.movers.below(p.position) { p.velocity -= SIMD3(v.x, 0, v.z) }
    reportGlass(world, &events)
    let out = WeaponMotor.step(&p, input: input, seed: seed)

    let m = p.motor.events
    if !m.isEmpty {
      if m.contains(.leftAirship) { events.append(.leftAirship(player: p.id)) }
      if m.contains(.jumped) { events.append(.jumped(player: p.id)) }
      if m.contains(.mantled) { events.append(.mantled(player: p.id)) }
      if m.contains(.gliderOpened) { events.append(.gliderOpened(player: p.id)) }
      if m.contains(.gliderClosed) { events.append(.gliderClosed(player: p.id)) }
      if m.contains(.landed) { events.append(.landed(player: p.id, speed: p.motor.landingSpeed, surface: p.ground)) }
      // Whoever sneaks makes no noise.
      if m.contains(.footstep), p.crouch < 0.5 { events.append(.footstep(player: p.id, position: p.position, surface: p.ground, loud: p.sprinting)) }
    }
    let w = out.events
    if !w.isEmpty {
      if w.contains(.equipped) { events.append(.equipped(player: p.id, kind: out.kind)) }
      if w.contains(.reload) { events.append(.reload(player: p.id, kind: out.kind)) }
      if w.contains(.reloadStep) { events.append(.reloadStep(player: p.id, kind: out.kind)) }
      if w.contains(.dryFire) { events.append(.dryFire(player: p.id)) }
      if w.contains(.useStarted) { events.append(.useStarted(player: p.id, kind: out.kind)) }
      if w.contains(.useCancelled) { events.append(.useCancelled(player: p.id, kind: out.kind)) }
      if w.contains(.used) { events.append(.used(player: p.id, kind: out.kind)) }
      if w.contains(.emote) { events.append(.emote(player: p.id, emote: p.emote)) }
    }
    return out.shot
  }
}

/// Adds an event for all glass that broke since the last call.
func reportGlass(_ world: CollisionWorld, _ events: inout [GameEvent]) {
  for g in world.takeShattered() { events.append(.glassBroken(pane: g.pane, position: g.position, normal: g.normal, size: g.size)) }
}

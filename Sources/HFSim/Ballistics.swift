import HFCore
import HFWorld
import simd

/// Where rounds go. The host and the clients share it: the host adds what happens to the people in the way,
/// a client draws its own shots at once.
public enum Ballistics {
  /// The way of one round that hits at once, up to the first wall.
  public struct Way: Sendable {
    public var from: SIMD3<Float>
    public var direction: SIMD3<Float>
    public var length: Float
    /// Distances of the whole panes of glass on the way.
    var panes = SIMD4<Float>(repeating: .infinity)

    /// Share of the damage left at a distance, after the panes before it.
    func glass(before t: Float) -> Float {
      var f: Float = 1
      for i in 0..<4 where panes[i] < t { f *= Ballistics.paneFactor }
      return f
    }
  }

  /// Breaking a pane costs a round a little.
  static let paneFactor: Float = 0.8
  /// Everything that is shot or thrown goes through glass, so the crosshair looks through it as well.
  static let aimMask = SurfaceMask.sight

  // MARK: Rounds that hit at once

  /// Adds the shot, tracer and impact events of a shot.
  /// `nearest` is for the crosshair, see CameraRig.aim. `person` returns how far along the way somebody is hit, and deals with it.
  static func trace(_ shot: FiredShot, shooter: PlayerState, world: CollisionWorld, events: inout [GameEvent],
                    nearest: (SIMD3<Float>, SIMD3<Float>, Float) -> Float?, person: (Way) -> Float?) {
    let w = Arsenal.weapon(shot.kind, shot.rarity), p = shot.aiming(shooter)
    let aim = CameraRig.aim(p, world: world, range: w.range, mask: aimMask, nearest: nearest)
    events.append(.shot(player: p.id, kind: shot.kind, origin: aim.muzzle, direction: aim.direction))
    for i in 0..<shot.pellets {
      let d = shot.direction(i, around: aim.direction)
      var way = Way(from: aim.muzzle, direction: d, length: w.range), stop: RayHit?, start: Float = 0
      var glass: (RayHit?, RayHit?, RayHit?, RayHit?)
      for pane in 0...4 {
        guard var h = world.raycast(from: aim.muzzle + d * start, direction: d, maxDistance: w.range - start, mask: .rounds) else { break }
        h.distance += start
        guard h.breaks(in: world), pane < 4 else { stop = h; way.length = h.distance; break }
        way.panes[pane] = h.distance
        switch pane { case 0: glass.0 = h; case 1: glass.1 = h; case 2: glass.2 = h; default: glass.3 = h }
        start = h.distance + 0.004
        if start >= w.range { break }
      }
      let hit = person(way), end = hit ?? way.length
      // Panes behind whoever was hit stay whole.
      for h in [glass.0, glass.1, glass.2, glass.3] as InlineArray<4, RayHit?> {
        guard let h, h.distance < end else { break }
        events.append(.impact(position: h.position, normal: h.normal, surface: .glass, kind: shot.kind))
        world.breakGlass(h, towards: d)
      }
      if hit == nil, let h = stop, let g = world.fitting(under: h, along: d) {
        events.append(.impact(position: g.position, normal: g.normal, surface: .glass, kind: shot.kind))
        world.breakGlass(g, towards: d)
      }
      reportGlass(world, &events)
      if let t = hit {
        events.append(.tracer(player: p.id, kind: shot.kind, from: aim.muzzle, end: aim.muzzle + d * t))
      } else {
        if let h = stop { events.append(.impact(position: h.position, normal: h.normal, surface: h.surface, kind: shot.kind)) }
        events.append(.tracer(player: p.id, kind: shot.kind, from: aim.muzzle, end: aim.muzzle + d * way.length))
      }
    }
  }

  /// For clients: what a shot of one's own looks like. Empty for weapons whose rounds fly, see `launch`, and for swings.
  /// others are the players as the shooter sees them.
  public static func trace(_ shot: FiredShot, shooter p: PlayerState, world: CollisionWorld, others: [PlayerState] = []) -> [GameEvent] {
    let w = Arsenal.weapon(shot.kind, shot.rarity)
    guard shot.kind.isWeapon, w.flight == nil, w.trigger != .swing else { return [] }
    var events: [GameEvent] = []
    let nearest = HitBody.nearest(among: others, except: p.id)
    trace(shot, shooter: p, world: world, events: &events, nearest: nearest) { nearest($0.from, $0.direction, $0.length) }
    return events
  }

  // MARK: Rounds and throwables that fly

  /// Does this shot put something into MatchState.projectiles?
  public static func flies(_ k: ItemKind) -> Bool { k.isThrowable || Arsenal.weapon(k).flight != nil }

  /// What a shot sends flying. The id is up to the caller.
  public static func launch(_ shot: FiredShot, shooter: PlayerState, world: CollisionWorld,
                            nearest: (SIMD3<Float>, SIMD3<Float>, Float) -> Float? = { _, _, _ in nil }) -> Projectile {
    let k = shot.kind, w = Arsenal.weapon(k, shot.rarity), p = shot.aiming(shooter)
    let aim = CameraRig.aim(p, world: world, range: k.isThrowable ? 60 : w.range, mask: aimMask, nearest: nearest)
    var q = Projectile(id: 0, kind: k, owner: p.id, position: aim.muzzle, velocity: .zero)
    q.rarity = shot.rarity
    if let f = w.flight {
      q.velocity = shot.direction(0, around: aim.direction) * f.speed
      q.fuse = f.life
    } else {
      // Towards the crosshair but a little higher, and carried along by the thrower.
      let s = Arsenal.throwable(k), yaw = simd_distance(aim.target, aim.muzzle) > 2 ? yawPitch(of: aim.direction).yaw : p.aimYaw
      q.velocity = direction(yaw: yaw, pitch: min(p.aimPitch + radians(9), radians(86))) * s.speed + SIMD3(p.velocity.x, max(p.velocity.y, 0) * 0.5, p.velocity.z) * 0.6
      q.fuse = s.fuse
    }
    return q
  }

  public enum Fate: Sendable { case flying, gone, burst }

  /// One tick of something in flight, or lying about. Adds the impact, explosion and noise events.
  /// `person` returns how far along the given stretch somebody is hit, and deals with it. A burst's effect on people is up to the caller.
  public static func fly(_ q: inout Projectile, world: CollisionWorld, dt: Float = tickDuration, events: inout [GameEvent],
                         person: (inout Projectile, _ from: SIMD3<Float>, _ direction: SIMD3<Float>, _ length: Float) -> Float? = { _, _, _, _ in nil }) -> Fate {
    let before = q.age
    q.age += dt
    q.fuse -= dt
    q.rewind = max(0, q.rewind - 0.25)
    if q.resting {
      if q.kind == .squeakyToy, Int(before / 0.9) != Int(q.age / 0.9) { events.append(.noise(position: q.position, kind: q.kind)) }
      return q.fuse > 0 ? .flying : .gone
    }
    let w = Arsenal.weapon(q.kind, q.rarity), s = Arsenal.throwable(q.kind), thrown = q.kind.isThrowable
    let blast = thrown ? s.blast : w.blast, radius = thrown ? s.radius : w.flight?.radius ?? 0.05, gravity = thrown ? s.gravity : w.flight?.gravity ?? 9

    func burst(_ q: Projectile) -> Fate {
      events.append(.explosion(position: q.position, kind: q.kind, radius: blast?.radius ?? 0))
      return .burst
    }
    func rest(_ q: inout Projectile) -> Fate {
      q.resting = true
      q.velocity = .zero
      q.age = 0
      q.fuse = s.rest
      if q.kind == .steamCan { events.append(.explosion(position: q.position, kind: q.kind, radius: Projectile.steamRadius)) }
      return .flying
    }
    if q.fuse <= 0 { return blast != nil ? burst(q) : .gone }
    if q.position.y < world.bounds.min.y - 20 { return .gone }

    var step = q.velocity * dt - SIMD3(0, gravity * dt * dt / 2, 0)
    q.velocity.y -= gravity * dt
    for _ in 0..<6 {
      let length = simd_length(step)
      guard length > 1e-5 else { break }
      let d = step / length
      let wall = world.sphereCast(from: q.position, direction: d, radius: radius, maxDistance: length, mask: .rounds)
      if let t = person(&q, q.position, d, wall?.distance ?? length) {
        q.position += d * t
        if blast != nil { return burst(q) }
        if thrown { q.velocity = SIMD3(-q.velocity.x, q.velocity.y, -q.velocity.z) * 0.15; break }
        guard w.flight?.pierces == true else { return .gone }
        step = d * (length - t)
        continue
      }
      guard let h = wall else { q.position += step; break }
      if h.breaks(in: world), world.breakGlass(h, towards: d) {
        // Straight on through the hole. Things that are thrown are slowed down by it.
        events.append(.impact(position: h.position - h.normal * radius, normal: h.normal, surface: .glass, kind: q.kind))
        reportGlass(world, &events)
        if thrown { q.velocity *= 0.8 }
        q.position = h.position
        step = d * max(0, length - h.distance)
        continue
      }
      if let g = world.fitting(under: h, along: d, radius: radius), world.breakGlass(g, towards: d) {
        events.append(.impact(position: g.position - g.normal * radius, normal: g.normal, surface: .glass, kind: q.kind))
        reportGlass(world, &events)
      }
      q.position = h.position + h.normal * 0.002
      if blast != nil { return burst(q) }
      let into = simd_dot(q.velocity, h.normal)
      if thrown {
        // Bounces lose speed until it lies still on something flat enough.
        if h.normal.y > 0.7, abs(into) < 1.6, simd_length(q.velocity) < 3.5 { return rest(&q) }
        q.velocity = (q.velocity - h.normal * into) * 0.72 - h.normal * (into * s.bounce)
      } else {
        events.append(.impact(position: h.position - h.normal * radius, normal: h.normal, surface: h.surface, kind: q.kind))
        guard q.bounces < w.flight?.bounces ?? 0 else { return .gone }
        q.velocity = (q.velocity - 2 * into * h.normal) * 0.8
      }
      q.bounces += 1
      step = q.velocity * (dt * max(0, 1 - h.distance / length))
    }
    return .flying
  }

  /// Points along the way of something that would be thrown right now, up to where it first touches something. For the view.
  public static func arc(_ k: ItemKind, by p: PlayerState, world: CollisionWorld, points: Int = 40) -> [SIMD3<Float>] {
    let s = Arsenal.throwable(k), q = launch(FiredShot(player: p.id, kind: k, rarity: .freshman, seed: 0, recoil: p.recoil), shooter: p, world: world)
    var at = q.position, v = q.velocity, out = [at]
    let dt = tickDuration * 2
    while out.count < points {
      let step = v * dt - SIMD3(0, s.gravity * dt * dt / 2, 0)
      if let h = world.sphereCast(from: at, direction: step, radius: s.radius, maxDistance: simd_length(step), mask: .sight) { out.append(h.position); break }
      at += step
      v.y -= s.gravity * dt
      out.append(at)
    }
    return out
  }
}

extension FiredShot {
  /// The shooter as they were when the shot left, before its own kick.
  func aiming(_ p: PlayerState) -> PlayerState {
    var q = p
    q.recoil = recoil
    return q
  }
}

extension RayHit {
  /// Glass that is going to give way.
  func breaks(in world: CollisionWorld) -> Bool { surface == .glass && (pane >= 0 || (door >= 0 && world.doors[door].hasGlass)) }
}

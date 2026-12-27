import HFCore
import HFWorld
import simd

/// Damage of the running tick. All of it is applied together at the end.
struct Wound {
  var target: Int
  var amount: Float
  /// none for the storm and for falls.
  var source: PlayerID
  var kind: ItemKind
  var cause: EliminationCause
  var head: Bool
  var position: SIMD3<Float>
}

extension Simulation {
  /// Seconds for which the storm or a fall still counts as the work of whoever hurt somebody last.
  static let creditTime: Float = 12
  /// Share of the damage of an own blast.
  static let ownBlast: Float = 0.45

  func hurt(_ i: Int, _ amount: Float, by source: PlayerID, kind: ItemKind, cause: EliminationCause = .player, head: Bool = false, at p: SIMD3<Float>) {
    guard isLive, amount > 0 else { return }
    wounds.append(Wound(target: i, amount: amount, source: source, kind: kind, cause: cause, head: head, position: p))
  }

  /// Throws somebody. A strong push takes away control for a moment.
  func push(_ i: Int, _ v: SIMD3<Float>) {
    guard isLive, state.players[i].isAlive, state.players[i].mode != .aboard, state.players[i].motor.mantle == 0 else { return }
    state.players[i].velocity += v
    if v.y > 1, state.players[i].mode == .grounded {
      state.players[i].mode = .airborne
      state.players[i].motor.airTime = 0
      state.players[i].motor.jumping = true
    }
    state.players[i].motor.tumble = max(state.players[i].motor.tumble, min(0.5, simd_length(v) * 0.05))
  }

  /// The first person along a ray, where they were `delay` ticks ago.
  func person(from o: SIMD3<Float>, _ d: SIMD3<Float>, within limit: Float, except own: Int?, _ other: PlayerID = .none, delay: Float, extra: Float = 0) -> (index: Int, hit: HitBody.Hit)? {
    var best: (index: Int, hit: HitBody.Hit)?
    for i in state.players.indices where i != own && state.players[i].isAlive && state.players[i].id != other {
      let pose = pastPose(i, delay), l = best?.hit.distance ?? limit
      guard pose.isTarget, HitBody.mayHit(pose, from: o, d, l, extra: extra) else { continue }
      if let h = HitBody(pose).raycast(from: o, direction: d, maxDistance: l, extra: extra) { best = (i, h) }
    }
    return best
  }

  // MARK: Shots

  func fireShots() {
    guard !shots.isEmpty else { return }
    for (i, shot) in shots {
      let shooter = state.players[i], w = Arsenal.weapon(shot.kind, shot.rarity), delay = inputs[i].viewDelay
      let nearest = { [self] (o: SIMD3<Float>, d: SIMD3<Float>, limit: Float) in person(from: o, d, within: limit, except: i, delay: delay)?.hit.distance }
      if Ballistics.flies(shot.kind) {
        var q = Ballistics.launch(shot, shooter: shooter, world: collision, nearest: nearest)
        q.id = takeID()
        q.rewind = min(delay, Float(PoseHistory.length - 1))
        if shot.kind.isThrowable {
          events.append(.thrown(player: shooter.id, kind: shot.kind, position: q.position))
        } else {
          events.append(.shot(player: shooter.id, kind: shot.kind, origin: q.position, direction: simd_normalize(q.velocity)))
        }
        state.projectiles.append(q)
      } else if w.trigger == .swing {
        swing(i, w, delay)
      } else {
        // The pellets of one shot count as one wound per person.
        let first = wounds.count
        Ballistics.trace(shot, shooter: shooter, world: collision, events: &events, nearest: nearest) { way in
          guard let (k, h) = person(from: way.from, way.direction, within: way.length, except: i, delay: delay) else { return nil }
          let amount = w.damage * w.share(at: h.distance) * w.factor(h.part) * way.glass(before: h.distance)
          if let old = wounds[first...].firstIndex(where: { $0.target == k }) {
            wounds[old].amount += amount
            wounds[old].head = wounds[old].head || h.part == .head
          } else {
            hurt(k, amount, by: shooter.id, kind: shot.kind, head: h.part == .head, at: way.from + way.direction * h.distance)
          }
          if w.knockback > 0 { push(k, way.direction * SIMD3(w.knockback, 0, w.knockback)) }
          return h.distance
        }
      }
    }
    shots.removeAll(keepingCapacity: true)
  }

  private func swing(_ i: Int, _ w: WeaponSpec, _ delay: Float) {
    let p = state.players[i], from = p.position + SIMD3(0, p.eyeHeight - 0.25, 0), look = direction(yaw: p.aimYaw, pitch: p.aimPitch), flat = forward(yaw: p.aimYaw)
    // The arm goes to what the crosshair is on if that is in reach, and straight ahead otherwise.
    let fist: Float = 0.13, reach = w.range + 0.25
    let to = CameraRig.aim(p, world: collision, range: reach + 1, mask: .rounds).target - from, l = simd_length(to)
    let arm = l < reach && l > 0.2 && simd_dot(to, look) > 0.4 * l ? to / l : look
    // Glass goes first, and the swing carries on through it. A fist is wide enough to find a pane beside its frame.
    if let h = collision.sphereCast(from: from, direction: arm, radius: fist, maxDistance: reach, mask: .rounds),
       let g = h.breaks(in: collision) ? h : collision.fitting(under: h, along: arm, radius: fist) {
      collision.breakGlass(g, towards: arm)
      reportGlass(collision, &events)
    }
    var found: [(distance: Float, index: Int, point: SIMD3<Float>)] = []
    for k in state.players.indices where k != i && state.players[k].isAlive {
      let pose = pastPose(k, delay)
      guard pose.isTarget, simd_distance_squared(pose.position, p.position) < 16 else { continue }
      let c = HitBody(pose).closest(to: from)
      guard c.distance <= w.range else { continue }
      let to = SIMD3(pose.position.x - p.position.x, 0, pose.position.z - p.position.z), l = simd_length(to)
      guard l < 0.4 || simd_dot(to, flat) > cos(w.arc) * l, collision.lineOfSight(from: from, to: c.point, mask: .all) else { continue }
      found.append((c.distance, k, c.point))
    }
    found.sort { ($0.distance, $0.index) < ($1.distance, $1.index) }
    events.append(.melee(player: p.id, hit: !found.isEmpty))
    for f in found.prefix(w.targets) {
      hurt(f.index, w.damage, by: p.id, kind: w.kind, at: f.point)
      push(f.index, flat * w.knockback + SIMD3(0, w.knockback * 0.25, 0))
    }
    if found.isEmpty, let h = collision.raycast(from: from, direction: arm, maxDistance: w.range + 0.4) {
      events.append(.impact(position: h.position, normal: h.normal, surface: h.surface, kind: w.kind))
    }
  }

  // MARK: Things in flight

  func moveProjectiles(_ dt: Float) {
    var k = 0
    while k < state.projectiles.count {
      var q = state.projectiles[k]
      let owner = index(of: q.owner), w = Arsenal.weapon(q.kind, q.rarity), radius = q.kind.isThrowable ? Arsenal.throwable(q.kind).radius : w.flight?.radius ?? 0.05
      let fate = Ballistics.fly(&q, world: collision, dt: dt, events: &events) { q, from, d, length in
        guard let (t, h) = person(from: from, d, within: length, except: owner, q.lastHit, delay: q.rewind, extra: radius) else { return nil }
        if q.kind.isWeapon {
          var amount = w.damage * w.share(at: q.age * (w.flight?.speed ?? 1)) * w.factor(h.part)
          if q.bounces > 0 { amount *= 0.7 }
          if q.lastHit != .none { amount *= 0.75 }
          hurt(t, amount, by: q.owner, kind: q.kind, head: h.part == .head, at: from + d * h.distance)
          push(t, SIMD3(d.x, 0, d.z) * w.knockback)
        }
        q.lastHit = state.players[t].id
        return h.distance
      }
      if fate == .burst { burst(q) }
      if fate == .flying {
        state.projectiles[k] = q
        k += 1
      } else { state.projectiles.remove(at: k) }
    }
  }

  private func burst(_ q: Projectile) {
    guard let b = q.kind.isThrowable ? Arsenal.throwable(q.kind).blast : Arsenal.weapon(q.kind, q.rarity).blast else { return }
    // Glass does not protect anybody, so it goes first. Walls protect both.
    for k in collision.panes(near: q.position, radius: b.radius) {
      if collision.isExposed(k, to: q.position), let g = collision.pane(k) { collision.breakPane(k, towards: g.center - q.position) }
    }
    for k in collision.glassDoors(near: q.position, radius: b.radius * 0.8) {
      let at = world.doors[k].position + SIMD3(0, world.doors[k].height * 0.6, 0)
      if collision.lineOfSight(from: q.position, to: at, mask: .sight.subtracting(.doors)) { collision.breakDoor(k, towards: at - q.position) }
    }
    reportGlass(collision, &events)
    for i in state.players.indices where state.players[i].isAlive {
      let pose = pastPose(i, q.rewind)
      guard pose.isTarget, simd_distance_squared(pose.position, q.position) < (b.radius + 2) * (b.radius + 2) else { continue }
      let body = HitBody(pose), n = body.closest(to: q.position)
      guard n.distance < b.radius else { continue }
      // Walls protect. It is enough for the head or the chest to stick out.
      let chest = (body.torso.a + body.torso.b) / 2
      guard collision.lineOfSight(from: q.position, to: chest, mask: .all) || collision.lineOfSight(from: q.position, to: body.head.b, mask: .all) else { continue }
      let t = n.distance / b.radius, own = state.players[i].id == q.owner
      hurt(i, lerp(b.damage, b.edgeDamage, t) * (own ? Self.ownBlast : 1), by: q.owner, kind: q.kind, at: n.point)
      if b.slow > 0 { state.players[i].motor.slow = max(state.players[i].motor.slow, b.slow) }
      var away = chest - q.position
      away.y = max(away.y, 0.4 * simd_length(away))
      let l = simd_length(away)
      push(i, (l > 0.05 ? away / l : worldUp) * (b.knockback * (1 - 0.7 * t)))
    }
  }

  /// Can somebody at a see a point at b? Walls and clouds of steam are in the way, glass is not.
  public func canSee(from a: SIMD3<Float>, to b: SIMD3<Float>) -> Bool {
    for q in state.projectiles where q.kind == .steamCan && q.resting {
      let r = q.steamRadius * 0.85, v = b - a, c = q.position + SIMD3(0, 1, 0) - a
      let t = saturate(simd_dot(c, v) / max(simd_length_squared(v), 1e-6))
      if simd_length_squared(c - v * t) < r * r, simd_length_squared(v) > 2.25 { return false }
    }
    return collision.lineOfSight(from: a, to: b)
  }

  // MARK: Damage and knock-outs

  func settleDamage() {
    guard !wounds.isEmpty else { return }
    var out: [Wound] = []
    for w in wounds where state.players[w.target].isAlive {
      let i = w.target, id = state.players[i].id
      var rest = w.amount
      var armored = false
      if w.cause == .player, state.players[i].armor > 0 {
        // Armour takes it all until it is used up. It does not keep the cold out.
        let a = min(state.players[i].armor, rest)
        state.players[i].armor -= a
        rest -= a
        armored = true
        if state.players[i].armor <= 0 { events.append(.armorBroken(player: id)) }
      }
      let before = state.players[i].health
      state.players[i].health -= rest
      if w.source != .none, w.source != id, let s = index(of: w.source) {
        state.players[s].damageDealt += w.amount - rest + min(rest, max(before, 0))
        state.players[i].lastAttacker = w.source
        state.players[i].lastAttackAge = 0
      }
      events.append(.damage(target: id, source: w.source, amount: w.amount, armorHit: armored, headshot: w.head, position: w.position))
      if before > 0, state.players[i].health <= 0 { out.append(w) }
    }
    wounds.removeAll(keepingCapacity: true)
    guard !out.isEmpty else { return }

    // Several at once: the one who was hurt more goes first, then fewer eliminations, less damage dealt, and the later id.
    func rank(_ w: Wound) -> (Float, Int, Float, Int) {
      let p = state.players[w.target]
      return (p.health, p.eliminations, p.damageDealt, -Int(p.id.rawValue))
    }
    out.sort { rank($0) < rank($1) }
    var place = state.aliveCount
    // Somebody has to win. When the last ones fall together, the best of them holds on.
    if out.count == place, place > 1, let last = out.popLast() { state.players[last.target].health = 1 }
    for w in out {
      eliminate(w.target, by: w.source, cause: w.cause, kind: w.kind, placement: place)
      place -= 1
    }
    checkForVictory()
  }

  func eliminate(_ i: Int, by source: PlayerID, cause: EliminationCause, kind: ItemKind, placement: Int) {
    let id = state.players[i].id, victim = state.players[i]
    var by = source
    if by == .none || by == id, victim.lastAttacker != .none, victim.lastAttackAge < Self.creditTime { by = victim.lastAttacker }
    if isLive { dropEverything(i) }
    state.players[i].mode = .eliminated
    state.players[i].health = 0
    state.players[i].velocity = .zero
    state.players[i].placement = placement
    state.players[i].eliminatedBy = by
    state.players[i].cause = cause
    state.players[i].action = .ready
    state.players[i].actionRemaining = 0
    state.players[i].aiming = false
    state.players[i].sprinting = false
    state.players[i].emote = 0
    if by != .none, by != id, let k = index(of: by) { state.players[k].eliminations += 1 }
    events.append(.eliminated(player: id, by: by, kind: kind, placement: placement))
    // Everybody who was watching moves on to whoever is still there.
    let next = successor(of: i)
    for k in state.players.indices where k == i || state.players[k].spectating == id { state.players[k].spectating = next }
  }

  /// Whom to watch after somebody is out: who knocked them out, or else whoever is nearest.
  private func successor(of i: Int) -> PlayerID {
    var k = i
    for _ in 0..<8 {
      guard let n = index(of: state.players[k].eliminatedBy), n != k else { break }
      if state.players[n].isAlive { return state.players[n].id }
      k = n
    }
    let p = state.players[i].position
    return state.players.filter(\.isAlive).min { simd_distance_squared($0.position, p) < simd_distance_squared($1.position, p) }?.id ?? .none
  }
}

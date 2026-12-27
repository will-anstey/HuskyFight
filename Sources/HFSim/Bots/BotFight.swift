import HFCore
import HFWorld
import simd

/// Weapons, aiming and moving in a fight.
extension BotBrain {
  // MARK: Weapons

  /// Damage per second to expect at a distance, with this hand on the trigger.
  func power(_ w: ItemStack, _ d: Float, reserve: Int, skill: Float) -> Float {
    let k = w.kind
    guard k.isWeapon else { return d < 2 ? 38 : 0.5 }
    if k == .hockeyStick { return d < 3 ? 64 : d < 6 ? 24 : 1 }
    guard w.loaded + reserve > 0 else { return 0 }
    let a = Arsenal.weapon(k, w.rarity)
    var p: Float
    if let b = a.blast { p = d < 7 ? 0 : b.damage / a.interval * min(1, 16 / d) } else {
      let stray = lerp(0.024, 0.008, skill) + a.aimed + a.bloom * 1.5
      p = a.damage * Float(a.pellets) / a.interval * a.share(at: d) * min(1, 0.32 / max(d, 1) / stray)
      if let f = a.flight { p /= 1 + d / f.speed * (2.6 - 1.6 * skill) }
      if k == .icicle, d < 14 { p *= 0.4 }
    }
    return w.loaded == 0 ? p * 0.5 : p
  }

  func power(_ i: Int, _ p: PlayerState, _ d: Float) -> Float {
    let w = p.slots[i], ammo = Arsenal.weapon(w.kind).ammo
    return power(w, d, reserve: ammo == .none ? 0 : p.reserve[Int(ammo.rawValue) - 50], skill: skill)
  }

  func chooseWeapon(_ p: PlayerState, distance d: Float) {
    if healing || throwing != 0 || p.action == .using { return }
    if case .item = goal, target < 0 { return }
    if p.action == .reloading, target < 0 || !contacts[target].visible { return }
    var best: UInt8 = 5, highest = power(.empty, d, reserve: 0, skill: skill)
    for i in p.slots.indices where p.slots[i].kind.isWeapon {
      let x = power(i, p, d) * (UInt8(i) == p.activeSlot ? 1.35 : 1)
      if x > highest { highest = x; best = UInt8(i) }
    }
    slot = best
  }

  private func ideal(_ k: ItemKind) -> Float {
    let d: Float = switch k {
    case .hockeyStick: 1.3
    case .frostbite: 15
    case .flurry: 9
    case .blizzard: 24
    case .snowblower: 5
    case .slapshot: 26
    case .icicle: 70
    case .teeCannon: 20
    default: 0.9
    }
    return d * (temper == .sniper && d > 10 ? 1.4 : temper == .rusher ? 0.75 : 1)
  }

  // MARK: Fight or not

  /// Something that shoots, and something to shoot with.
  func hasGun(_ p: PlayerState) -> Bool {
    p.slots.contains { $0.kind.isWeapon && $0.kind != .hockeyStick && $0.loaded + p.reserve[Int(Arsenal.weapon($0.kind).ammo.rawValue) - 50] > 0 }
  }

  /// Decides what to do about `target`. True when that decides where to go.
  func engage(_ i: Int, _ me: BotBody, _ p: PlayerState, _ state: MatchState, _ s: BotScene) -> Bool {
    let c = contacts[target], o = s.bodies[target], d = simd_distance(c.position, me.position)
    let active = Int(slot) < p.slots.count ? power(Int(slot), p, d) : power(.empty, d, reserve: 0, skill: skill)
    let armed = hasGun(p), strength = (p.health + p.armor) / 100
    let hunted = c.hurtMe != 0 && s.tick &- c.hurtMe < 240
    if c.visible {
      let theirGun = o.item.isWeapon && o.item != .hockeyStick
      if d < (theirGun ? 60 : 9) || hunted || o.shooting { lastDanger = s.tick }
      if !armed {
        // Bare hands or a stick. Finding something better is worth more than a brawl, unless there is no way around it.
        let reach: Float = aggression > 0.7 || p.activeItem.kind == .hockeyStick ? 5 : 2.6
        if d < reach, abs(c.position.y - me.position.y) < 1.2, hunted || theirGun || aggression > 0.62 { stance = .fight; return true }
        if theirGun, d < 40, o.shooting || hunted {
          // On to a weapon that lies right there?
          if case .item = goal, simd_distance_squared(goalPlace, me.position) < 36 { return false }
          return flee(me, c, s, seconds: 5)
        }
        return false
      }
      let theirs = power(ItemStack(o.item, loaded: 9), d, reserve: 9, skill: 0.5)
      let odds = (active * strength + 1) * (0.55 + aggression) / (theirs * 0.85 + 2)
      if odds < 0.4, d > 5, hunted || p.health < 60 { return flee(me, c, s, seconds: 6) }
      if goal == .travel || goal == .cover { return goal == .cover }
      // Too far for what is in the hand, or for the nerves: on with what there is to do.
      if !hunted, active < 5 && d > 20 || d > hands.interest * (temper == .sniper ? 1.4 : 1) * (o.shooting ? 1.5 : 1) { stance = .ignore; return false }
      // Nothing comes of it from here: closer, or somewhere else.
      if simd_distance_squared(me.position, stand) > 6 || s.tick &- fought > 120 { stand = me.position; standSince = s.tick }
      fought = s.tick
      if s.tick &- standSince > 420 + UInt32(300 * patience) {
        standSince = s.tick
        if g.chance(0.2 + 0.6 * aggression) || !flee(me, c, s, seconds: 5) { pushUntil = s.tick + 150 }
      }
      stance = .fight
      return true
    }

    let age = s.tick &- c.last
    // Hurt: get well first.
    if hunted || p.health < 60, remedy(p, urgent: false) != nil, age < 400 {
      if goal == .cover { return true }
      return flee(me, c, s, seconds: 8)
    }
    guard armed else { return false }
    // Behind something: drive them out.
    if throwing == 0, age > 30, age < 260, d > 8, d < 27, abs(c.position.y - me.position.y) < 3, g.chance(0.1 + 0.15 * skill), let k = p.slots.firstIndex(where: { $0.kind == .slushBomb }) {
      throwing = s.tick + 130
      throwAt = c.position
      slot = UInt8(k)
      return true
    }
    if goal == .travel, !legs.arrived { return false }
    // After them, or wait for them to come out.
    if goal == .search(target) { return !legs.arrived && s.tick < goalUntil }
    if age > 60 + UInt32(180 * (1 - aggression)), age < 420, active * strength > 14, s.tick >= c.barred, g.chance((0.08 + 0.4 * aggression) * min(0.4 + skill, 1)) {
      setGoal(.search(target), c.position, seconds: 12, s)
      return true
    }
    if age < UInt32(120 + 240 * patience) {
      if goal != .hold { setGoal(.hold, me.position, seconds: 1.5 + 3 * patience, s) }
      return true
    }
    return false
  }

  /// Gets out of sight of somebody.
  private func flee(_ me: BotBody, _ c: Contact, _ s: BotScene, seconds: Float) -> Bool {
    if goal == .cover, s.tick < goalUntil { return true }
    guard let nav = s.nav else { return false }
    let threat = c.position + SIMD3(0, 1.5, 0), v = SIMD2(me.position.x - c.position.x, me.position.z - c.position.z), away = atan2(v.x, v.y)
    var best: SIMD3<Float>?, lowest = Float.infinity
    for n in 0..<14 {
      let a = away + (n < 9 ? g.float(-1.5, 1.5) : g.float(-.pi, .pi)), r = g.float(3, 9 + Float(n))
      guard let q = nav.walkTowards(me.position + SIMD3(sin(a) * r, 0, cos(a) * r), from: me.position) else { continue }
      let l = simd_distance(q, me.position)
      guard l > 1.5, !s.canSee(threat, q + SIMD3(0, 1.1, 0)) else { continue }
      let cost = l + (simd_distance(q, c.position) < 6 ? 8 : 0)
      if cost < lowest { lowest = cost; best = q }
    }
    // Around the next corner, or just far away.
    if best == nil {
      for _ in 0..<4 {
        let a = away + g.float(-1.1, 1.1), r = g.float(18, 40)
        if let q = nav.randomPoint(near: me.position + SIMD3(sin(a) * r, 0, cos(a) * r), radius: 6, using: &g) { best = q; break }
      }
    }
    guard let q = best else { return false }
    setGoal(.cover, q, seconds: seconds, s)
    return true
  }

  // MARK: Footwork

  /// Moves while there is somebody in sight: to the distance that suits the weapon, and never in a straight line.
  func duel(_ me: BotBody, _ p: PlayerState, _ s: BotScene) -> BotStep {
    var step = BotStep()
    step.sprint = false
    let c = contacts[target], v = SIMD2(c.position.x - me.position.x, c.position.z - me.position.z), d = max(simd_length(v), 0.01), f = v / d
    let k = p.activeItem.kind, best = ideal(k), swings = !k.isWeapon || k == .hockeyStick
    if s.tick > strafeUntil {
      strafeUntil = s.tick + 22 + UInt32(g.int(Int(lerp(110, 55, skill))))
      if g.chance(0.65) { strafe = -strafe }
      if skill > 0.35, d > 14, !swings, g.chance(0.22) { crouchUntil = s.tick + 40 + UInt32(g.int(50)) }
      if aggression > 0.6, d < 12, g.chance(0.1 + 0.15 * skill) { step.jump = true }
    }
    let side = s.tick < rooted ? .zero : SIMD2(-f.y, f.x) * strafe
    var go: SIMD2<Float>
    // A fight on the rails moves somewhere else.
    if s.hasTrains, s.onTrack(me.position + SIMD3(side.x, 0, side.y)) || s.onTrack(me.position + SIMD3(f.x, 0, f.y)), !s.onTrack(me.position) { step.direction = s.room(me.position, -f, 1.2) > 0.9 ? -f * 0.8 : .zero; return step }
    if swings { go = f * (d > 1 ? 1 : 0.2) + side * (d < 3 ? 0.35 : 0); step.sprint = d > 4 } else {
      // Far away and not under fire: stand still and shoot well.
      let calm = d > 45 && s.tick &- lastHurt > 150
      go = side * (calm ? 0 : lerp(0.55, 0.95, skill))
      if s.tick < pushUntil, d > 5 { go += f } else if d > best * 1.3 { go += f * (calm && patience > 0.4 ? 0 : 0.85) } else if d < best * 0.5 { go -= f * 0.8 }
    }
    let l = simd_length(go)
    guard l > 0.05 else { return step }
    go /= max(l, 1)
    // Never over an edge.
    if (s.tick &+ phase) % 4 == 0 || footing == nil { footing = s.room(me.position, simd_normalize(go), 1.4) }
    if s.tick < rooted { step.direction = footing! < 0.9 ? .zero : go; return step }
    if let free = footing, free < 0.9 {
      // No room on either side, as in a doorway: better to stand and duck than to hop to and fro.
      if s.tick &- turned < 50 {
        rooted = s.tick + 60 + UInt32(g.int(80))
        if g.chance(0.6) { crouchUntil = rooted }
      }
      turned = s.tick
      strafe = -strafe
      footing = nil
      let other = SIMD2(-f.y, f.x) * strafe
      go = s.room(me.position, other, 1.2) > 0.8 ? other * 0.8 : s.room(me.position, -f, 1.2) > 0.8 && d < best ? -f * 0.7 : .zero
    }
    step.direction = go
    return step
  }
  private var lastHurt: UInt32 { lastDanger }

  // MARK: Aiming

  /// Follows the target and pulls the trigger. Returns where to look, nil when there is nothing to aim at.
  func aim(_ i: Int, _ me: BotBody, _ p: PlayerState, _ s: BotScene, _ out: inout PlayerInput) -> SIMD3<Float>? {
    let c = contacts[target], age = s.tick &- c.seen
    guard c.seen != 0, c.visible || age < 100, !healing || c.visible && simd_distance(c.position, me.position) < 22 else { return nil }
    if healing { healing = false; chooseWeapon(p, distance: simd_distance(c.position, me.position)) }
    let item = p.activeItem, k = item.kind, w = Arsenal.weapon(k, item.rarity), swings = w.trigger == .swing
    guard k == .none || k.isWeapon else { return c.position + SIMD3(0, 1.1, 0) }
    let body = s.bodies[target], tall = lerp(Float(1.8), 1.25, c.visible ? body.crouch : 0)
    var at = c.position + SIMD3(0, tall * (skill > 0.62 && w.headFactor > 1.5 && burst % 3 == 2 ? 0.88 : 0.64), 0)
    let d = max(simd_distance(at, me.eye), 0.3)
    if let f = w.flight {
      // Ahead of them, and higher the longer it falls. Beginners forget part of that.
      let t = d / f.speed
      at += SIMD3(c.velocity.x, 0, c.velocity.z) * (t * lerp(0.55, 1, skill))
      at.y += 0.5 * f.gravity * t * t
      if w.blast != nil { at.y -= 0.7 }
    }

    // The hand is never still.
    let v = c.velocity - me.velocity, along = (at - me.eye) / d, across = simd_length(v - along * simd_dot(v, along)) / d
    let sigma = hands.tremor * (0.6 + 1.7 * surprise) * (1 + 0.45 * min(simd_length(me.velocity) / 5, 1.4) + min(across * 1.1, 1.6)) * (p.aiming ? 0.8 : 1) * (1 + hands.haste * exp(Float(s.tick &- c.since) * -0.011))
    let tau: Float = 0.3, n = SIMD2(gauss(), gauss())
    wobble += wobble * (-tickDuration / tau) + n * (sigma * (2 * tickDuration / tau).squareRoot())
    steady = p.recoil * lerp(0.3, 0.92, skill)

    // Swings along with whoever runs across the view, beginners not quite fast enough.
    let r = at - me.eye, flat = max(r.x * r.x + r.z * r.z, 1)
    pursuit = c.visible ? SIMD2((r.x * v.z - r.z * v.x) / flat, v.y / flat.squareRoot()) * lerp(0.6, 1, skill) : .zero

    let want = angles(at - pivot(me, p)), off = SIMD2(wrapAngle(p.aimYaw - want.x) * cos(want.y), p.aimPitch - want.y), e = simd_length(off)
    if !swings, k != .snowblower, d > 8 { out.buttons.insert(.aim) }
    guard c.visible, surprise < 0.45 else { return at }

    // The trigger
    if swings {
      if d < (k == .hockeyStick ? 2.6 : 2.0), e < 0.5, p.action == .ready { press(.fire, &out) }
      return at
    }
    if item.loaded == 0 { return at }
    let size = 0.34 / d, loose = size * lerp(2.3, 1.25, skill) + (w.pellets > 1 ? w.aimed * 0.6 : 0.004)
    guard d < w.range, e < loose, s.tick >= pauseUntil else { if w.trigger == .automatic, burst > 0, e < loose * 2.2, s.tick >= pauseUntil { out.buttons.insert(.fire) }; return at }
    if let b = w.blast, d < b.radius + 2 { return at }
    if w.trigger == .automatic {
      if burst <= 0 { burst = d < 11 ? 14 + g.int(14) : d < 28 ? 6 + g.int(6) : 3 + g.int(4); lastLoaded = item.loaded }
      out.buttons.insert(.fire)
      if item.loaded < lastLoaded { burst -= lastLoaded - item.loaded; lastLoaded = item.loaded }
      if burst <= 0 { pauseUntil = s.tick + UInt32(lerp(24, 11, skill) * (d > 25 ? 1.5 : 1) * g.float(0.7, 1.4)) }
    } else if p.weapon.cooldown <= 0, !held.contains(.fire) {
      out.buttons.insert(.fire)
      burst += 1
      pauseUntil = s.tick + UInt32(w.interval * 60 + lerp(16, 3, skill) * g.float(0.3, 1.5) + (d > 30 ? lerp(14, 6, skill) : 0))
    }
    return at
  }

  private func gauss() -> Float { (g.float() + g.float() + g.float() - 1.5) * 2 }

  /// Fills up when nobody is looking.
  func reload(_ p: PlayerState, _ s: BotScene, _ out: inout PlayerInput) {
    let w = p.activeItem
    guard w.kind.isWeapon, w.kind != .hockeyStick, p.action == .ready, s.tick &- lastDanger > 75 else { return }
    let a = Arsenal.weapon(w.kind, w.rarity)
    if w.loaded < a.magazine * 7 / 10, p.reserve[Int(a.ammo.rawValue) - 50] > 0 { press(.reload, &out) }
  }

  // MARK: Throwing

  /// Winds up, aims the arc and lets go. Returns where to look.
  func lob(_ i: Int, _ me: BotBody, _ p: PlayerState, _ state: MatchState, _ s: BotScene, _ out: inout PlayerInput) -> SIMD3<Float>? {
    guard let k = p.slots.firstIndex(where: { $0.kind.isThrowable }) else { throwing = 0; return nil }
    slot = UInt8(k)
    let spec = Arsenal.throwable(p.slots[k].kind), from = pivot(me, p)
    let v = throwAt - from, x = max(simd_length(SIMD2(v.x, v.z)), 1), a = spec.speed * spec.speed, root = a * a - spec.gravity * (spec.gravity * x * x + 2 * v.y * a)
    // The flat one of the two arcs that lead there. The hand adds 9 degrees by itself.
    let pitch = (root > 0 ? atan((a - root.squareRoot()) / (spec.gravity * x)) : 0.7) - radians(9), yaw = atan2(v.x, -v.z)
    if p.activeSlot == slot {
      let e = abs(wrapAngle(out.yaw - yaw)) + abs(out.pitch - pitch)
      let last = throwing &- s.tick < 12
      if p.action == .ready, !last { if !held.contains(.fire) { out.buttons.insert(.fire) } } else if p.action == .throwing {
        // Held back until the arc is right.
        if p.actionRemaining > 0 || e > 0.07, !last { out.buttons.insert(.fire) } else { throwing = 0; lastDanger = s.tick }
      }
    }
    return from + direction(yaw: yaw, pitch: pitch) * 12
  }
}

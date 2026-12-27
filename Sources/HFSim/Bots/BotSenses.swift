import HFCore
import HFWorld
import simd

extension BotBrain {
  /// Looks at one other player per tick: whoever is fought with every third time, the others in turn.
  func watch(_ i: Int, _ me: BotBody, _ state: MatchState, _ s: BotScene) {
    if target >= 0, !s.bodies[target].isTarget { target = -1 }
    if target >= 0, (s.tick &+ phase) % 3 == 0 { look(at: target, me, s) } else {
      let n = s.bodies.count
      for _ in 0..<n {
        cursor = (cursor + 1) % n
        if cursor == i || cursor == target { continue }
        guard s.bodies[cursor].isTarget else { contacts[cursor].visible = false; continue }
        if contacts[cursor].visible || isInView(cursor, me, s) { look(at: cursor, me, s); break }
      }
    }
    // Eyes stay on whoever is in sight.
    for k in contacts.indices where contacts[k].visible {
      contacts[k].position = s.bodies[k].position
      contacts[k].velocity += (s.bodies[k].velocity - contacts[k].velocity) * damp(lerp(4, 10, skill), tickDuration)
      contacts[k].seen = s.tick
    }
    // Whoever is hit knows roughly from where.
    let p = state.players[i]
    if p.lastAttacker != .none, p.lastAttackAge < tickDuration * 1.5, let k = state.players.firstIndex(where: { $0.id == p.lastAttacker }), k != i {
      lastDanger = s.tick
      contacts[k].hurtMe = s.tick
      if !contacts[k].visible {
        let d = simd_distance(s.bodies[k].position, me.position)
        hear(k, s.bodies[k].position, error: d * 0.16, s)
        contacts[k].notice = max(contacts[k].notice, 0.7)
        glance = contacts[k].position + SIMD3(0, 1.2, 0)
        glanceUntil = s.tick + 50
      }
    }
  }

  private func isInView(_ k: Int, _ me: BotBody, _ s: BotScene) -> Bool {
    let v = s.bodies[k].chest - me.eye, d = simd_length_squared(v)
    guard d < 230 * 230 else { return false }
    let f = forward(yaw: me.yaw), l = max(simd_length(SIMD2(v.x, v.z)), 1e-3), c = (v.x * f.x + v.z * f.z) / l
    return c > 0.45 || (d < 12 && c > -0.3)
  }

  private func look(at k: Int, _ me: BotBody, _ s: BotScene) {
    let o = s.bodies[k], v = o.chest - me.eye, d = simd_length(v), ticks = min(s.tick &- contacts[k].checked, 40)
    contacts[k].checked = s.tick
    let inView = isInView(k, me, s)
    if inView, s.canSee(me.eye, contacts[k].misses % 2 == 0 ? o.eye : o.chest) {
      contacts[k].misses = 0
      let f = forward(yaw: me.yaw), c = (v.x * f.x + v.z * f.z) / max(d, 1e-3)
      var rate = hands.alertness / (1 + (d / 48) * (d / 48))
      if c < 0.77 { rate *= 0.4 }
      if o.crouch > 0.5 { rate *= 0.6 }
      if o.shooting { rate *= 3 }
      if simd_length_squared(o.velocity) > 9 { rate *= 1.3 }
      if s.tick &- lastDanger < 300 || contacts[k].heard != 0 && s.tick &- contacts[k].heard < 180 { rate *= 1.6 }
      contacts[k].notice = min(1, contacts[k].notice + rate * Float(ticks) * tickDuration)
      guard contacts[k].notice >= 1, !contacts[k].visible else { return }
      contacts[k].visible = true
      if contacts[k].seen == 0 || s.tick &- contacts[k].seen > 90 {
        contacts[k].since = s.tick
        contacts[k].velocity = .zero
        if target < 0 || target == k { surprise = 1 }
      }
    } else {
      contacts[k].misses &+= 1
      if !inView || contacts[k].misses >= 2 { contacts[k].visible = false }
      contacts[k].notice = max(0, contacts[k].notice - Float(ticks) * tickDuration * 0.3)
    }
  }

  private func hear(_ k: Int, _ p: SIMD3<Float>, error: Float, _ s: BotScene) {
    let a = g.float(0, 2 * .pi), r = error * g.float()
    contacts[k].position = p + SIMD3(sin(a) * r, 0, cos(a) * r)
    contacts[k].velocity = .zero
    contacts[k].heard = s.tick
    contacts[k].error = error
  }

  func listen(_ i: Int, _ me: BotBody, _ s: BotScene) {
    for n in s.noises where n.source != i {
      let d = simd_distance(n.position, me.eye)
      // Another floor muffles.
      guard d < n.reach * (abs(n.position.y - me.position.y) > 3 ? 0.6 : 1) else { continue }
      if n.source >= 0 {
        if contacts[n.source].visible { continue }
        hear(n.source, n.position, error: d * lerp(0.3, 0.15, skill), s)
      }
      let near = n.kind == .step || n.kind == .door ? d < 13 : d < 45
      if glanceUntil &+ 40 < s.tick, target < 0 || !contacts[target].visible, g.chance(near ? 0.6 : 0.12) {
        glance = n.position + SIMD3(0, n.kind == .step ? 1.3 : 0.5, 0)
        glanceUntil = s.tick + 35 + UInt32(g.int(40))
      }
    }
  }

  func chooseTarget(_ i: Int, _ me: BotBody, _ p: PlayerState, _ s: BotScene) {
    var best = -1, highest: Float = 0.3
    for k in contacts.indices where k != i && s.bodies[k].isTarget && contacts[k].last != 0 {
      let c = contacts[k], d = simd_distance(c.position, me.position)
      let seen = c.seen != 0 && s.tick &- c.seen < 420, heard = c.heard != 0 && s.tick &- c.heard < 150 && d < 14
      guard c.visible || seen || heard else { continue }
      var score = 100 / (d + 6) * (c.visible ? 1 : 0.35)
      if c.hurtMe != 0, s.tick &- c.hurtMe < 300 { score *= 1.8 }
      if k == target { score *= 1.4 }
      if score > highest { highest = score; best = k }
    }
    if best != target {
      if best >= 0 { surprise = max(surprise, 0.6) }
      burst = 0
      target = best
    }
  }

  /// Whoever was heard or seen last, not too far away.
  func loudest(_ me: BotBody, _ s: BotScene, within limit: Float) -> Int? {
    var best: Int?, latest: UInt32 = 0
    for k in contacts.indices where s.bodies[k].isTarget && contacts[k].last > latest && s.tick >= contacts[k].barred && s.tick &- contacts[k].last < 900 {
      let d = simd_distance(contacts[k].position, me.position)
      if d > 6, d < limit { latest = contacts[k].last; best = k }
    }
    return best
  }
}

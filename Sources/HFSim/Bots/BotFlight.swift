import HFCore
import HFWorld
import simd

/// From the airship to the ground.
extension BotBrain {
  func fly(_ i: Int, _ me: BotBody, _ state: MatchState, _ s: BotScene, _ out: inout PlayerInput) {
    guard state.airship.active || me.mode != .aboard else { return }
    if landing == nil { if landed != 0 { chooseGround(me, s) } else { chooseLanding(state, s) } }
    guard let l = landing else { if me.mode == .aboard, state.phaseTime > 6 + Float(phase) * 0.2 { press(.jump, &out) }; return }
    let to = l.place, v = SIMD2(to.x - me.position.x, to.z - me.position.z), d = simd_length(v)
    var yaw = d > 1.5 ? atan2(v.x, -v.y) : out.yaw

    switch me.mode {
    case .aboard:
      turn(to: SIMD2(yaw, -0.35), stiffness: 2.5, &out)
      if state.airship.progress > l.leave { press(.jump, &out) }
    case .skydiving:
      let h = me.position.y - to.y, air = state.players[i].motor.airTime
      var pitch: Float = 0
      out.move.y = 1
      if d < 14 { out.move.y = d / 14 * 0.6; pitch = -1.45 } else if d < (h - 49) * 0.22 { pitch = -0.9 }
      // Too far for falling: open the glider while there is height to trade for distance.
      if air > 0.7, d > (h - 49) * 0.5 + 95, h > 55 { press(.jump, &out) }
      // About to run into a tower, or onto a roof that the glider would notice too late.
      let v = me.velocity, speed = simd_length(v)
      if air > 0.7, speed > 5, (s.tick &+ phase) % 3 == 0, s.world.collision.raycast(from: me.position, direction: v / speed, maxDistance: speed * 1.7) != nil { press(.jump, &out) }
      turn(to: SIMD2(yaw, pitch), stiffness: 5, &out)
    case .gliding:
      let h = max(me.position.y - to.y, 0.5), steep = h * 1.6 > d, sink: Float = steep ? 13 : 5.2
      let speed = d / (h / sink), top: Float = steep ? 20 : 14.5
      out.move.y = d < 2.5 ? -1 : min(max((speed / top - 0.55) / 0.45, -1), 1)
      // Something in the way? Around it, on the side where there is more room.
      if (s.tick &+ phase) % 6 == 0 { detour = d > 5 ? around(me, to + SIMD3(0, 1.8, 0), yaw, s) : 0 }
      yaw += detour
      if detour != 0 { out.move.y = 1 }
      if d > 12, out.move.y > 0.3, simd_length(SIMD2(me.velocity.x, me.velocity.z)) < 3 { flightTrouble = s.tick + 70 }
      if flightTrouble > s.tick { yaw += strafe * 1.3; out.move.y = 1 }
      turn(to: SIMD2(yaw, steep && detour == 0 ? -1.2 : -0.1), stiffness: 4, &out)
    default: break
    }
  }

  /// How far to turn away from the straight line to where it wants to land.
  private func around(_ me: BotBody, _ to: SIMD3<Float>, _ yaw: Float, _ s: BotScene) -> Float {
    let c = s.world.collision, from = me.position + SIMD3(0, 0.9, 0)
    if c.lineOfSight(from: from, to: to, mask: .all) { return 0 }
    var best: Float = 0, highest = -Float.infinity
    for a in [Float(0), 0.35, -0.35, 0.7, -0.7, 1.1, -1.1, 1.6, -1.6] as InlineArray<9, Float> {
      let free = c.raycast(from: from, direction: direction(yaw: yaw + a, pitch: -0.3), maxDistance: 50)?.distance ?? 50
      let score = min(free, 50) - abs(a) * 13 + (a * detour > 0 ? 6 : 0)
      if score > highest { highest = score; best = a }
    }
    return best
  }

  /// Down from a roof: open ground in front of the building from where one can walk on, rather in the direction of the goal.
  private func chooseGround(_ me: BotBody, _ s: BotScene) {
    guard let nav = s.nav else { return }
    let v = SIMD2(me.velocity.x, me.velocity.z), ahead = simd_length(v) > 1 ? atan2(v.x, v.y) : g.float(0, 2 * .pi)
    var best: SIMD3<Float>?, lowest = Float.infinity
    for n in 0..<14 {
      let a = ahead + Float((n + 1) / 2) * (n % 2 == 0 ? 0.42 : -0.42), r = g.float(8, 14) + Float(n % 3) * 9, q = me.position + SIMD3(sin(a) * r, 0, cos(a) * r)
      guard let ground = s.world.collision.skyGround(x: q.x, z: q.z)?.position, ground.y < me.position.y - 5,
            s.world.collision.lineOfSight(from: me.position + SIMD3(0, 1, 0), to: ground + SIMD3(0, 1.2, 0), mask: .all),
            let to = nav.nearest(ground, reach: 2), let c = nav.place(at: to), c.connected, c.open, !c.track, !c.water else { continue }
      let cost = r * 0.4 + (legs.isGoing ? simd_distance(to, legs.goal) : 0)
      if cost < lowest { lowest = cost; best = to }
    }
    if let q = best { landing = (-1, q, 0) }
  }

  /// Weighs what there is to find against the way there and against how many others want to go there too.
  private func chooseLanding(_ state: MatchState, _ s: BotScene) {
    guard let map = s.map, state.airship.active else { return }
    let a = state.airship.start, length = simd_distance(a, state.airship.end), dir = (state.airship.end - a) / max(length, 1)
    let done = state.airship.progress * length
    var best = -1, highest: Float = 0, at: Float = 0
    for (k, site) in map.sites.enumerated() where !site.landings.isEmpty {
      let v = site.center - a, t = v.x * dir.x + v.z * dir.z, side = abs(v.x * dir.z - v.z * dir.x)
      guard t > done + 25, t < length + 60 else { continue }
      var score = powf(site.value, lerp(0.35, 0.7, crowds)) * (side < 170 ? 1 : max(0.05, 1 - (side - 170) / 330))
      // Others who want to go there, or next to it. There is room for one to three; some like company.
      var others: Float = 0
      for (n, count) in s.claims.enumerated() where count > 0 {
        let d = n == k ? 0 : simd_distance(SIMD2(map.sites[n].center.x, map.sites[n].center.z), SIMD2(site.center.x, site.center.z))
        if d < 90 { others += Float(count) * (n == k ? 1 : 0.45 * (1 - d / 90)) }
      }
      score /= powf(1 + 1.6 * others / min(max(site.value / 40, 1), 3), lerp(1.7, 0.7, crowds))
      // Taste
      score *= powf(2, 2.2 * (g.float() + g.float() - 1))
      if score > highest { highest = score; best = k; at = t - min(side * 0.3, 60) }
    }
    guard best >= 0 else { return }
    s.claims[best] += 1
    site = map.sites[best].name
    let place = map.sites[best].landings[g.int(map.sites[best].landings.count)]
    let v = place - a, t = v.x * dir.x + v.z * dir.z
    at = min(at, t) - 12 + g.float(-22, 14)
    landing = (best, place, min(max(at, 30), length - 5) / length)
  }
}

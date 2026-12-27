import HFCore
import HFWorld
import simd

/// What to pick up, where to look for it, and how to use it.
extension BotBrain {
  // MARK: Memory

  func isVisited(_ k: Int) -> Bool { k >> 6 < visited.count && visited[k >> 6] >> UInt64(k & 63) & 1 != 0 }
  func visit(_ k: Int) { if k >> 6 < visited.count { visited[k >> 6] |= 1 << UInt64(k & 63) } }
  func refuse(_ id: UInt32, _ s: BotScene) {
    if refused.count > 12 { refused.removeFirst() }
    refused.append((id, s.tick + 3600))
  }
  private func isRefused(_ id: UInt32, _ s: BotScene) -> Bool { refused.contains { $0.id == id && $0.until > s.tick } }

  /// Ticks off the places that were passed, and those in view with nothing lying there.
  func markVisited(_ me: BotBody, _ s: BotScene) {
    guard let map = s.map else { return }
    if visited.isEmpty { visited = [UInt64](repeating: 0, count: map.spots.count / 64 + 1) }
    var looks = 0
    map.grid.visit(near: me.position, radius: 9) { k in
      guard !isVisited(k) else { return }
      let spot = map.spots[k], v = spot.stand - me.position
      guard abs(v.y) < 1.4 else { return }
      let d = simd_length(v)
      if d < 1.5 || (d < 2.6 && spot.kind == 0) { visit(k); return }
      guard looks < 2, spot.kind == 0, d < 9 else { return }
      let f = forward(yaw: me.yaw)
      guard (v.x * f.x + v.z * f.z) / d > 0.5 else { return }
      looks += 1
      if s.world.collision.lineOfSight(from: me.eye, to: spot.position + SIMD3(0, 0.25, 0), mask: .all) { visit(k) }
    }
  }

  // MARK: Worth

  /// What a weapon is worth in general, 0 to about 1.3.
  func quality(_ w: ItemStack) -> Float {
    let base: Float = switch w.kind {
    case .hockeyStick: 0.3
    case .frostbite: 0.45
    case .flurry: 0.68
    case .blizzard: 0.85
    case .snowblower: temper == .rusher ? 0.75 : 0.6
    case .slapshot: 0.62
    case .icicle: temper == .sniper ? 0.95 : 0.55
    case .teeCannon: 0.45
    default: 0
    }
    return base * (0.88 + 0.09 * Float(w.rarity.rawValue))
  }

  /// How much somebody wants a thing. 0 leaves it where it is. The slot is the one to hold when taking it, if that matters.
  func worth(_ w: ItemStack, _ p: PlayerState) -> (value: Float, slot: UInt8?) {
    let k = w.kind, free = p.slots.contains { $0.isEmpty }
    if k.isAmmo {
      let a = Int(k.rawValue) - 50
      guard p.reserve[a] < Arsenal.ammoLimit[a] else { return (0, nil) }
      let mine = p.slots.contains { $0.kind.isWeapon && Arsenal.weapon($0.kind).ammo == k }
      let packs = Float(p.reserve[a]) / Float(Arsenal.ammoPack[a])
      return (mine ? (packs < 2 ? 0.6 : packs < 4 ? 0.3 : 0.08) : packs < 1 ? 0.12 : 0, nil)
    }
    if k.isArmor {
      let now = p.armorKind == .none ? 0 : p.armor, new = Float(w.loaded)
      let better = k.rawValue > p.armorKind.rawValue || p.armorKind == .none ? new > now - 10 : k == p.armorKind && new > p.armor + 15
      return better ? (0.35 + max(new - now, 0) / 110, nil) : (0, nil)
    }
    if k.isWeapon {
      if let have = p.slots.firstIndex(where: { $0.kind == k }) {
        return w.rarity > p.slots[have].rarity ? (0.2 + 0.15 * Float(w.rarity.rawValue - p.slots[have].rarity.rawValue), UInt8(have)) : (0, nil)
      }
      let q = quality(w), mine = p.slots.indices.filter { p.slots[$0].kind.isWeapon }
      if free, mine.count < 3 { return (mine.isEmpty ? 1.6 : q * (mine.count == 1 ? 1 : 0.5), nil) }
      guard let worst = mine.min(by: { quality(p.slots[$0]) < quality(p.slots[$1]) }) else { return (1.2, 0) }
      let gain = q - quality(p.slots[worst])
      return gain > 0.12 ? (gain + 0.2, UInt8(worst)) : (0, nil)
    }
    let limit = Arsenal.stackLimit(k)
    if p.slots.contains(where: { $0.kind == k && $0.count < limit }) { return (k.isHealing ? 0.4 : 0.25, nil) }
    guard free else { return (0, nil) }
    let kinds = p.slots.reduce(0) { $0 + ($1.kind.isHealing == k.isHealing && !$1.isEmpty && !$1.kind.isWeapon ? 1 : 0) }
    // One slot stays free for a weapon until there are two of them.
    let guns = p.slots.reduce(0) { $0 + ($1.kind.isWeapon ? 1 : 0) }, empty = p.slots.reduce(0) { $0 + ($1.isEmpty ? 1 : 0) }
    if empty <= 2 - min(guns, 2) { return (0, nil) }
    if k.isHealing { return (kinds == 0 ? 0.7 : kinds == 1 ? 0.45 : 0.1, nil) }
    return (kinds == 0 ? 0.35 : 0.1, nil)
  }

  /// How well somebody is equipped, 0 to about 1.
  func kit(_ p: PlayerState) -> Float {
    var best: Float = 0, second: Float = 0, rounds: Float = 0
    for w in p.slots where w.kind.isWeapon {
      let q = quality(w)
      if q > best { second = best; best = q } else { second = max(second, q) }
      let a = Arsenal.weapon(w.kind, w.rarity)
      if a.magazine > 0 { rounds = max(rounds, Float(w.loaded + p.reserve[Int(a.ammo.rawValue) - 50]) / Float(a.magazine)) }
    }
    let heals = p.slots.reduce(0) { $0 + ($1.kind.isHealing ? min($1.count, 2) : 0) }
    return 0.42 * min(best, 1) + 0.13 * min(second / 0.6, 1) + 0.15 * min(rounds / 3, 1) + 0.18 * min(p.armor / 65, 1) + 0.12 * min(Float(heals) / 2, 1)
  }

  // MARK: Looking for things

  /// Chooses the next thing to pick up or place to look. False when there is nothing worth the while.
  func loot(_ me: BotBody, _ p: PlayerState, _ state: MatchState, _ s: BotScene) -> Bool {
    switch goal {
    case .item(let id):
      if state.items.index(ofID: id) != nil, s.tick < goalUntil, !(legs.there != 0 && s.tick &- legs.there > 90) { return true }
      if state.items.index(ofID: id) != nil { refuse(id, s) }
      goal = .none
    case .container(let id):
      let vain = legs.there != 0 && s.tick &- legs.there > 150
      if let k = state.containers.index(ofID: id), !state.containers[k].opened {
        if s.tick < goalUntil, !vain { return true }
        refuse(id, s)
      }
      goal = .none
      // What falls out needs a moment.
      nextLoot = s.tick + 45
      glance = nil
    case .spot(let k):
      if !isVisited(k), !legs.arrived, s.tick < goalUntil {
        if s.tick &- goalSince < 40 || (s.tick &+ phase) % 24 > 12 { return true }
      } else { visit(k); goal = .none }
    default: break
    }

    // Things in sight.
    var near: (Float, Int, SIMD3<Float>)?, second: (Float, Int, SIMD3<Float>)?
    s.itemGrid.visit(near: me.position, radius: 15) { k in
      guard k < state.items.count else { return }
      let q = state.items[k].position, v = q - me.position
      guard abs(v.y) < 1.7, v.x * v.x + v.z * v.z < 225 else { return }
      let w = worth(state.items[k].stack, p).value
      guard w > 0.1, !isRefused(state.items[k].id, s), !s.onTrack(q) else { return }
      let score = w / (3 + simd_length(v))
      if score > near?.0 ?? 0 { second = near; near = (score, k, q) } else if score > second?.0 ?? 0 { second = (score, k, q) }
    }
    for c in [near, second] {
      guard let c else { continue }
      let at = c.2 + SIMD3(0, 0.2, 0)
      guard simd_distance_squared(c.2, me.position) < 5 || s.world.collision.lineOfSight(from: me.eye, to: at, mask: .all) else { continue }
      let stand = s.nav?.nearest(c.2, reach: 1.6) ?? (s.nav == nil ? c.2 : nil)
      guard let stand else { refuse(state.items[c.1].id, s); continue }
      setGoal(.item(state.items[c.1].id), stand, seconds: 14, s)
      return true
    }
    if s.tick < nextLoot { return true }
    if case .spot = goal { return true }

    // Boxes that are still shut, and then the next place where something may lie.
    let have = kit(p), enough = (0.42 + 0.42 * greed) * (state.storm.stage >= 4 ? 0.7 : 1)
    guard have < enough, let map = s.map else { return crate(me, p, state, s) }
    let c = state.storm.nextCenter, r = state.storm.nextRadius
    for radius in [Float(34), 110] {
      var list = InlineArray<5, (score: Float, spot: Int)>(repeating: (0, -1))
      map.grid.visit(near: me.position, radius: radius) { k in
        guard !isVisited(k), map.spots[k].valid else { return }
        let q = map.spots[k].stand, v = q - me.position, flat = simd_length(SIMD2(v.x, v.z))
        guard flat < radius, simd_distance_squared(SIMD2(q.x, q.z), c) < r * r else { return }
        let score = (map.spots[k].kind == 0 ? 0.8 : 1.15) * (0.7 + 0.3 * map.spots[k].tier) / (5 + flat + 4.5 * abs(v.y))
        var n = 4
        guard score > list[n].score else { return }
        while n > 0, list[n - 1].score < score { list[n] = list[n - 1]; n -= 1 }
        list[n] = (score, k)
      }
      var best = -1, highest: Float = 0
      for n in 0..<5 where list[n].spot >= 0 {
        let k = list[n].spot, q = map.spots[k].stand
        guard let d = s.nav?.distance(from: me.position, to: q) else { visit(k); continue }
        let score = (map.spots[k].kind == 0 ? 0.8 : 1.15) * g.float(0.75, 1.25) / (4 + d)
        if score > highest { highest = score; best = k }
      }
      guard best >= 0 else { continue }
      // The box at this place, if there is one.
      if map.spots[best].kind != 0, let k = s.container(at: map.spots[best].position, state) {
        visit(best)
        if !state.containers[k].opened, !isRefused(state.containers[k].id, s) { setGoal(.container(state.containers[k].id), map.spots[best].stand, seconds: 40, s); return true }
        return true
      }
      setGoal(.spot(best), map.spots[best].stand, seconds: 40, s)
      return true
    }
    return crate(me, p, state, s)
  }

  /// A supply crate is worth a walk for those who like it.
  private func crate(_ me: BotBody, _ p: PlayerState, _ state: MatchState, _ s: BotScene) -> Bool {
    guard !s.crates.isEmpty, greed + aggression > 0.8 else { return false }
    for c in s.crates.reversed() {
      guard let k = state.containers.index(ofID: c.id), !state.containers[k].opened, !isRefused(c.id, s), !s.onTrack(c.position), simd_distance(c.position, me.position) < 90 + 160 * greed,
            simd_distance(SIMD2(c.position.x, c.position.z), state.storm.nextCenter) < state.storm.nextRadius else { continue }
      guard let q = s.nav?.nearest(c.position + SIMD3(1.1, 0, 0), reach: 2.5) else { continue }
      setGoal(.container(c.id), q, seconds: 60, s)
      return true
    }
    return false
  }

  /// Looks at what it wants and takes it. Returns where to look.
  func use(_ i: Int, _ me: BotBody, _ p: PlayerState, _ state: MatchState, _ s: BotScene, _ out: inout PlayerInput) -> SIMD3<Float>? {
    let at: SIMD3<Float>, reach: Float
    switch goal {
    case .item(let id):
      guard let k = state.items.index(ofID: id) else { return nil }
      at = state.items[k].position + SIMD3(0, 0.15, 0)
      reach = 2.05
      if let w = worth(state.items[k].stack, p).slot, !healing { slot = w }
    case .container(let id):
      guard let k = state.containers.index(ofID: id) else { return nil }
      at = state.containers[k].position + SIMD3(0, 0.8, 0)
      reach = 2.35
    default: return nil
    }
    let v = at - (me.eye - SIMD3(0, 0.4, 0))
    guard simd_length_squared(v) < reach * reach else { return nil }
    let look = simd_normalize(at - me.eye)
    if simd_dot(look, direction(yaw: me.yaw, pitch: me.pitch)) > 0.93, s.tick > pressAt {
      pressAt = s.tick + 8
      switch (Interactions.target(for: p, in: state, world: s.world), goal) {
      case (.item(let a, _, _)?, .item(let b)) where a == b: press(.interact, &out)
      case (.container(let a, _)?, .container(let b)) where a == b: press(.interact, &out)
      // Something else in front of it that is of use as well?
      case (.item(_, let w, _)?, _) where worth(w, p).value > 0.1: press(.interact, &out)
      default: break
      }
    }
    return at
  }

  // MARK: Healing

  /// The slot with what helps best, if anything would.
  func remedy(_ p: PlayerState, urgent: Bool) -> UInt8? {
    var best: UInt8?, highest: Float = 0
    let cap = Arsenal.armorCapacity(p.armorKind), hurt = 100 - p.health, bare = cap - p.armor
    for i in p.slots.indices where p.slots[i].kind.isHealing {
      let h = Arsenal.healing(p.slots[i].kind)
      // Not for a scratch.
      var gain = min(h.health, hurt) - max(h.health - hurt, 0) * 0.35
      if h.armor > 0 { gain += min(h.armor, bare) - max(h.armor - bare, 0) * 0.35 }
      gain -= h.duration * (urgent ? 5 : 1.5)
      if gain > max(highest, 5) { highest = gain; best = UInt8(i) }
    }
    return best
  }

  func heal(_ p: PlayerState, _ s: BotScene, _ out: inout PlayerInput) {
    if p.action == .using { return }
    guard let k = remedy(p, urgent: false) else { healing = false; return }
    slot = k
    if p.activeSlot == k, p.action == .ready { press(.fire, &out) }
  }
}
